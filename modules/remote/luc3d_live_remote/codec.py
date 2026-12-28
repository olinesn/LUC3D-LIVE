"""
How frames travel: raw (the ring's bytes, for a link fast enough) or JPEG
(each camera's frame on its own, so a set can be dropped without breaking the
next, unlike a video stream). JPEG goes through OpenCV, which ships
libjpeg-turbo; cv2 releases the GIL, so the cameras of a set encode (and
decode) in parallel threads.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from luc3d_live_remote import wire


class Codec:
	def __init__(self, name="jpeg", quality=90, threads=8):
		if name not in wire.CODECS:
			raise ValueError("codec {!r}: one of {}".format(name, ", ".join(wire.CODECS)))
		self.name, self.code, self.quality = name, wire.CODECS[name], int(quality)
		self.pool = ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
		if self.code == wire.JPEG:
			import cv2
			self.cv2 = cv2

	def _Encode(self, img):
		if self.code == wire.RAW:
			return memoryview(np.ascontiguousarray(img)).cast("B")
		if img.ndim == 3 and img.shape[2] == 1:
			img = img[:, :, 0]
		ok, buf = self.cv2.imencode(".jpg", img, [self.cv2.IMWRITE_JPEG_QUALITY, self.quality])
		if not ok:
			raise RuntimeError("JPEG encoding failed")
		return buf.data

	def Encode(self, imgs):
		if self.pool is None or len(imgs) == 1:
			return [self._Encode(img) for img in imgs]
		return list(self.pool.map(self._Encode, imgs))


class Decoder:
	"""Decodes a set's payloads into the rings' frame shapes."""

	def __init__(self, threads=8):
		self.pool = ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
		self.cv2 = None

	def _Decode(self, item):
		codec, payload, shape, dtype = item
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
		raise ValueError("codec {}".format(codec))

	def Decode(self, items):
		if self.pool is None or len(items) == 1:
			return [self._Decode(i) for i in items]
		return list(self.pool.map(self._Decode, items))
