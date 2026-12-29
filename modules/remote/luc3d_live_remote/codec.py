"""
How frames travel:
- raw: the ring's bytes, for a link fast enough;
- JPEG: each camera's frame on its own, so a set can be dropped without
  breaking the next. It goes through OpenCV, which ships libjpeg-turbo; cv2
  releases the GIL, so the cameras of a set encode (and decode) in parallel
  threads;
- HEVC or H.264: each camera one low-latency video stream (stream.py), ~35x
  fewer bytes than JPEG, for camera units on a shared network. Its encoders
  start with each connection (its first frame a keyframe).
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from luc3d_live_remote import stream, wire

DEFAULT_QUALITY = {"raw": 0, "jpeg": 90, "hevc": 26, "h264": 23}


class Codec:
	def __init__(self, name="jpeg", quality=None, threads=8, stream_options=None, say=print, awake_ended=lambda why: None):
		if name not in wire.CODECS:
			raise ValueError("codec {!r}: one of {}".format(name, ", ".join(wire.CODECS)))
		self.name, self.code = name, wire.CODECS[name]
		self.quality = int(DEFAULT_QUALITY[name] if quality is None else quality)
		self.pool = ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
		self.say = say
		self.opts = dict(stream_options or {})
		self.encoders = None # stream codecs: one process a camera, for the current connection
		self.awake = None # a Jetson's: the blank stream that keeps its encoder's clock up (option gst_awake)
		self.awakeEnded = awake_ended
		if self.code == wire.JPEG:
			import cv2
			self.cv2 = cv2

	def Stream(self):
		return self.code in wire.STREAMS

	def Describe(self):
		"""What the HELO says of the encoding."""
		d = {"codec": self.name, "quality": self.quality}
		if self.Stream():
			d["encoder"] = self.opts.get("encoder", "ffmpeg")
			d["gpu_make"] = self.opts.get("gpu_make", "") or "cpu"
			if d["encoder"] == "gst":
				d["gst_path"] = self.opts.get("gst_path", "nv12")
				d["gst_awake"] = self.opts.get("gst_awake", 0)
		return d

	# Streams: started for each connection, so each begins with a keyframe
	def Start(self, shapes, fps, names):
		self._CloseEncoders()
		o = self.opts
		if o.get("gst_awake", 0) and (self.awake is None or not self.awake.Running()):
			self.awake = stream.Awake(stream.AwakeCommand(o["gst_awake"], o.get("gst_python", "")), self.awakeEnded)
		encs = []
		cmd = []
		for shape, name in zip(shapes, names):
			if o.get("encoder", "ffmpeg") == "gst":
				cmd, env = stream.GstCommand(shape, fps, self.name, self.quality, o.get("gst_encoder", ""),
					o.get("keyint", 3600), o.get("gst_python", ""), o.get("gst_path", "nv12"))
			else:
				cmd, env = stream.EncoderCommand(stream.Ffmpeg(o.get("ffmpeg", "")), shape, fps, self.name, self.quality,
					o.get("gpu_make", ""), o.get("gpu_id", 0), o.get("vaapi_device", "/dev/dri/renderD128"),
					o.get("keyint", 3600))
			encs.append(stream.Encoder(cmd, env, name=name, say=self.say))
		self.encoders = encs
		return " ".join(cmd)

	def _CloseEncoders(self):
		encs, self.encoders = self.encoders, None
		for e in encs or ():
			e.Close()

	def Reset(self):
		self._CloseEncoders()
		awake, self.awake = self.awake, None
		if awake is not None:
			awake.Close()

	def _Encode(self, img):
		if self.code == wire.RAW:
			return memoryview(np.ascontiguousarray(img)).cast("B")
		if img.ndim == 3 and img.shape[2] == 1:
			img = img[:, :, 0]
		ok, buf = self.cv2.imencode(".jpg", img, [self.cv2.IMWRITE_JPEG_QUALITY, self.quality])
		if not ok:
			raise RuntimeError("JPEG encoding failed")
		return buf.data

	def Put(self, imgs, frames=None):
		"""A set's frames into the stream encoders, without waiting for their packets: Take gives them, set by set in
		the order put, so the next sets can go in while this one encodes."""
		if self.encoders is None:
			raise RuntimeError("no encoders: Start() them for the connection first")
		for i, (e, img) in enumerate(zip(self.encoders, imgs)):
			e.Put(img, None if frames is None else frames[i])

	def Ready(self):
		"""Whether every stream encoder has the oldest set's packet out (or has ended: Take then says why)."""
		return self.encoders is not None and all(e.Ready() for e in self.encoders)

	def Take(self, frames=None, timeout=5.0):
		"""The oldest set put's packets, a camera each, checked against its frame numbers (one packet a frame, in
		order)."""
		if self.encoders is None:
			raise RuntimeError("no encoders: Start() them for the connection first")
		out = []
		for i, e in enumerate(self.encoders):
			item = e.Get(timeout)
			if item is None:
				raise RuntimeError("{}'s encoder gave no packet in {} s: {}".format(e.name, timeout, e.Why()))
			meta, packet, _ = item
			if frames is not None and meta != frames[i]:
				raise RuntimeError("{}'s encoder gave frame {}'s packet for frame {}".format(e.name, meta, frames[i]))
			out.append(packet)
		return out

	def Encode(self, imgs, frames=None, timeout=5.0):
		"""Each camera's payload for one set. frames: each camera's frame number; a stream's packets are checked
		against them (one packet a frame, in order)."""
		if self.Stream():
			self.Put(imgs, frames)
			return self.Take(frames, timeout)
		if self.pool is None or len(imgs) == 1:
			return [self._Encode(img) for img in imgs]
		return list(self.pool.map(self._Encode, imgs))


class Decoder:
	"""Decodes a set's payloads into the rings' frame shapes. Streams keep one decoder a camera for the
	connection (Reset() for the next)."""

	def __init__(self, threads=8, stream_threads=0):
		self.pool = ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
		self.cv2 = None
		self.streams = {}
		self.streamThreads = stream_threads

	def Reset(self):
		self.streams = {}

	def _Decode(self, item):
		codec, payload, shape, dtype, cam = item
		if codec == wire.RAW:
			return np.frombuffer(payload, dtype).reshape(shape)
		if codec == wire.JPEG:
			if self.cv2 is None:
				import cv2
				self.cv2 = cv2
			flag = self.cv2.IMREAD_GRAYSCALE if shape[2] == 1 else self.cv2.IMREAD_COLOR
			img = self.cv2.imdecode(np.frombuffer(payload, np.uint8), flag)
			if img is None:
				raise ValueError("a JPEG that does not decode")
			return img.reshape(shape)
		if codec in wire.STREAMS:
			d = self.streams.get(cam)
			if d is None:
				d = self.streams[cam] = stream.Decoder(codec, shape, self.streamThreads)
			img = d.Decode(payload)
			return None if img is None else img.copy()
		raise ValueError("codec {}".format(codec))

	def Decode(self, items):
		"""items: (codec, payload, shape, dtype, camera); a stream's frame can be None (no picture yet)."""
		if self.pool is None or len(items) == 1:
			return [self._Decode(i) for i in items]
		return list(self.pool.map(self._Decode, items))
