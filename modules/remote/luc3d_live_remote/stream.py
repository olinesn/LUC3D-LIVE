"""
Video streams for camera units: each camera's frames go out as one
low-latency HEVC (or H.264) stream instead of a JPEG per frame, ~35x fewer
bytes. No B-frames and no lookahead, so the encoder gives back each frame's
packet as soon as it has the frame, and the decoder shows each frame as soon
as it has its packet. The connection is TCP (or ssh over TCP), which loses
nothing, so the stream never breaks: a frame the unit skips (never queue) is
simply not in it. Each new connection starts new encoders, whose first frame
is a keyframe, and new decoders on the GPU side.

The encoder is a separate process with one contract, whatever runs inside:
raw frames in on stdin; the encoded stream out on stdout; and for each
packet, a line "LIVEPKT <n> <bytes>" on stderr (other lines there are its
messages), best before the packet's bytes (Encoder reads the stream as it
comes either way, so a packet bigger than a pipe's buffer can't block). The
sizes cut the stream into frames exactly, with no wait for the next frame's
start code.

- ffmpeg (EncoderCommand): campy's own encoder settings (campy.writer
  EncoderArgs, as a recording uses: libx265/libx264 on the CPU, hevc_vaapi
  on AMD and Intel graphics and the Q8B's VA-API driver, NVENC), made
  low-latency, with -stats_mux_pre writing the sizes (ffmpeg 6.1 or newer).
- GStreamer (gst_encode.py), where ffmpeg has no hardware encoder that
  works: the Jetson's nvv4l2h265enc. By default each gray frame goes in as
  NV12 (its gray levels as Y, chroma 128) straight into the encoder's
  memory (path "nv12"), at the quantizer campy's chain sets: the same
  stream, ~6 ms sooner (a Jetson AGX Orin's 2 cameras at 60 fps, a set in to
  its packets out: 14.3 ms median, against 20.2 ms through campy's own chain
  for it, path "campy": campy.writer JetsonEncoderArgs, gpuMake "jetson", as
  a recording encodes, made low-latency). AwakeCommand (gst_awake.py) keeps
  that encoder's clock up beside them: 8.2 ms.

Frames are full range (0-255, colorRange "full"): the decoder's Y plane is
the camera's own gray levels again.
"""

import collections, functools, os, platform, queue, re, shutil, subprocess, sys, threading, time

import numpy as np

from luc3d_live_remote import wire

TAG = b"LIVEPKT "
MIN_FFMPEG = (6, 1) # -stats_mux_pre


def Ffmpeg(path=""):
	"""The ffmpeg to run: path, else the system's (where its hardware encoders are), else imageio-ffmpeg's."""
	if path:
		return path
	found = shutil.which("ffmpeg")
	if found:
		return found
	try:
		import imageio_ffmpeg
		return imageio_ffmpeg.get_ffmpeg_exe()
	except Exception:
		raise SystemExit("no ffmpeg: install it, or imageio-ffmpeg, or give --ffmpeg")


def FfmpegVersion(exe):
	try:
		out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=30).stdout
	except Exception:
		return None
	m = re.match(r"ffmpeg version n?(\d+)\.(\d+)", out)
	return (int(m.group(1)), int(m.group(2))) if m else None


@functools.lru_cache(maxsize=None)
def X265Version(exe):
	"""The libx265 inside this ffmpeg, as (major, minor), from one tiny frame's encode; None without one."""
	try:
		err = subprocess.run([exe, "-hide_banner", "-f", "lavfi", "-i", "color=s=64x64", "-frames:v", "1",
			"-c:v", "libx265", "-f", "null", "-"], capture_output=True, text=True, timeout=60).stderr
	except Exception:
		return None
	m = re.search(r"HEVC encoder version (\d+)\.(\d+)", err)
	return (int(m.group(1)), int(m.group(2))) if m else None


def X265PlainC(machine, version):
	"""Whether x265 must run without its assembly here. x265 4.x's ARM assembly gives wrong frames: an 8 x 8 block
	that goes from white to black stays white (seen with 4.3 on a Jetson AGX Orin, NEON and its dot product, and on
	an Arm cloud runner with SVE2; 3.5 is right, and so is 4.3 in plain C). Plain C is several times slower: an ARM
	unit should encode on its hardware (a Jetson: --encoder gst)."""
	return machine.lower() in ("aarch64", "arm64", "armv8l") and version is not None and version >= (4, 0)


def EncoderCommand(ffmpeg, shape, fps, codec="hevc", quality=26, gpu_make="", gpu_id=0,
		vaapi_device="/dev/dri/renderD128", keyint=3600):
	"""(ffmpeg command, environment) encoding gray frames of shape (h, w, 1) from stdin to stdout as codec ("hevc"
	or "h264"), with campy's settings for gpu_make ("" for the CPU, "vaapi", "nvidia", "intel", "amd") at quality
	(CRF on the CPU, QP on the GPUs), made low-latency."""
	os.environ.setdefault("IMAGEIO_FFMPEG_EXE", ffmpeg) # campy picks its NV12 workaround by this ffmpeg's version
	from campy import writer
	h, w = int(shape[0]), int(shape[1])
	cam = {"pixelFormatInput": "gray", "pixelFormatOutput": "yuv420p", "codec": "h265" if codec == "hevc" else "h264",
		"quality": int(quality), "preset": "None", "gpuID": int(gpu_id) if gpu_make else -1,
		"gpuMake": gpu_make or "none", "vaapiDevice": vaapi_device, "frameRate": float(fps), "frameWidth": w,
		"frameHeight": h, "keyframeInterval": "None", "colorRange": "full", "denoise": "None", "videoFilename": ""}
	e = writer.EncoderArgs(cam)
	out = list(e["output_params"])
	if not gpu_make:
		# The recording's CPU settings hold frames back (B-frames, lookahead): none here. x265 before 4.0 (Ubuntu
		# 24.04's 3.5) keeps several frame threads under zerolatency, each a frame held back: one
		out += ["-preset", "ultrafast", "-tune", "zerolatency", "-bf:v", "0"]
		if e["codec"] == "libx265":
			params = "open-gop=0:frame-threads=1:log-level=error"
			if X265PlainC(platform.machine(), X265Version(ffmpeg)):
				params += ":asm=0" # its ARM assembly gives wrong frames (X265PlainC)
			out += ["-x265-params", params]
	elif gpu_make == "vaapi":
		out += ["-async_depth", "1"] # one frame in the encoder at a time: its packet comes back before the next
	if keyint:
		out += ["-g", str(int(keyint))]
	cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats",
		"-f", "rawvideo", "-pix_fmt", "gray", "-s", "{}x{}".format(w, h), "-framerate", str(fps)] + \
		list(e["input_params"]) + ["-i", "pipe:0", "-c:v", e["codec"]]
	if e["pix_fmt_out"] != "vaapi":
		cmd += ["-pix_fmt", e["pix_fmt_out"]]
	cmd += out + ["-fps_mode", "passthrough", "-flush_packets", "1",
		"-stats_mux_pre", "pipe:2", "-stats_mux_pre_fmt", TAG.decode() + "{n} {size}",
		"-f", "hevc" if codec == "hevc" else "h264", "pipe:1"]
	env = dict(os.environ)
	env.update(e.get("env") or {})
	return cmd, env


def JetsonChain(shape, fps, codec="hevc", quality=26, keyint=3600):
	"""campy's own GStreamer chain for a Jetson camera (campy.writer JetsonEncoderArgs, as a recording encodes), from
	its frame parser to its stream parser, made low-latency (no B-frames, the encoder's clocks up, a keyframe every
	keyint frames); None with a campy that has none."""
	try:
		from campy import writer
	except ImportError:
		return None
	if not hasattr(writer, "JetsonEncoderArgs"):
		return None
	h, w = int(shape[0]), int(shape[1])
	cam = {"pixelFormatInput": "gray", "pixelFormatOutput": "yuv420p", "codec": "h265" if codec == "hevc" else "h264",
		"quality": int(quality), "preset": "None", "gpuID": 0, "gpuMake": "jetson", "frameRate": float(fps),
		"frameWidth": w, "frameHeight": h, "keyframeInterval": "None", "colorRange": "full", "denoise": "None",
		"videoFilename": ""}
	e = writer.JetsonEncoderArgs(cam)
	chain = list(e["gst"])
	chain = chain[chain.index("rawvideoparse"):] # campy's source reads a file descriptor; gst_encode.py's, the frames
	while chain and chain[-1] == "!":
		chain.pop()
	k = chain.index(e["codec"]) + 1
	while k < len(chain) and chain[k] != "!":
		k += 1
	extra = ["maxperf-enable=1", "num-B-Frames=0"]
	if keyint:
		extra += ["iframeinterval={}".format(int(keyint)), "idrinterval={}".format(int(keyint))]
	return chain[:k] + extra + chain[k:]


GST_PATHS = ("nv12", "campy")


def GstCommand(shape, fps, codec="hevc", quality=26, encoder="", keyint=3600, python="", path="nv12"):
	"""The GStreamer helper (gst_encode.py), run by a Python that has GStreamer's bindings (gi): the system's.
	path "nv12": each gray frame as NV12 into the encoder (encoder, default nvv4l2h265enc), the faster; "campy":
	campy's own Jetson chain (JetsonChain), as a recording encodes."""
	if path not in GST_PATHS:
		raise ValueError("gst path {!r}: one of {}".format(path, ", ".join(GST_PATHS)))
	h, w = int(shape[0]), int(shape[1])
	py = python or "/usr/bin/python3"
	helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_encode.py")
	cmd = [py, helper, "--width", str(w), "--height", str(h), "--fps", str(fps), "--codec", codec,
		"--quality", str(quality), "--keyint", str(int(keyint))]
	chain = JetsonChain(shape, fps, codec, quality, keyint) if path == "campy" else None
	if path == "campy" and not chain:
		raise SystemExit("--gst-path campy: this campy has no Jetson chain (campy.writer.JetsonEncoderArgs)")
	if chain:
		cmd += ["--chain", " ".join(chain)]
	elif encoder:
		cmd += ["--encoder", encoder]
	return cmd, dict(os.environ)


AWAKE_SIDES = (256, 4096) # the smallest measured (the encoder takes none under 145 wide), its largest


def AwakeSide(encoder, gst_encoder="", asked=None):
	"""The awake stream's size for these encoder settings: asked (0: none), or, when nothing is asked, 256 beside a
	Jetson's own encoder and none elsewhere."""
	if asked is not None:
		return asked
	return AWAKE_SIDES[0] if encoder == "gst" and (not gst_encoder or gst_encoder.startswith("nvv4l2")) else 0


def AwakeCommand(side, python=""):
	"""The blank stream that keeps a Jetson's encoder awake (gst_awake.py), its pictures side x side."""
	if not AWAKE_SIDES[0] <= side <= AWAKE_SIDES[1] or side % 2:
		raise ValueError("an awake stream of {0} x {0}: an even number from {1} to {2}".format(side, *AWAKE_SIDES))
	helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_awake.py")
	return [python or "/usr/bin/python3", helper, "--side", str(int(side))]


class Awake:
	"""The awake stream's process, until Close. The cameras' streams don't need it: if it ends by itself they are
	slower again, and ended(why) is called."""

	def __init__(self, cmd, ended=lambda why: None):
		self.ended, self.closing = ended, False
		# The Jetson's encoder library writes to stdout
		self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
		self.watcher = threading.Thread(target=self._Watch, daemon=True)
		self.watcher.start()

	def _Watch(self):
		last = collections.deque((x.decode("utf-8", "replace").strip()[:300] for x in self.proc.stderr), maxlen=5)
		code = self.proc.wait()
		if not self.closing:
			self.ended(" | ".join(x for x in last if x) or "exit code {}".format(code))

	def Running(self):
		return self.proc.poll() is None

	def Close(self):
		self.closing = True
		try:
			self.proc.stdin.close()
		except OSError:
			pass
		try:
			self.proc.wait(2)
		except subprocess.TimeoutExpired:
			self.proc.kill()
			self.proc.wait(5)


class Encoder:
	"""One camera's encoder process. Put(frame, meta) sends a frame; Get() gives (meta, packet bytes, done ns) for
	the frames in the order put (one packet a frame: no B-frames, passthrough), or None if it ended."""

	def __init__(self, cmd, env=None, name="", say=print, now=time.monotonic_ns):
		self.name, self.say, self.now = name, say, now
		self.cmd = cmd
		self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
			env=env, bufsize=0)
		self.pending = collections.deque() # meta of frames put, in order
		self.out = queue.Queue()
		self.errors = collections.deque(maxlen=20)
		self.sizes = queue.Queue()
		self.lock = threading.Lock()
		self.ended = False
		self.data = bytearray() # the stream read so far and not yet given out
		self.eof = False
		self.cond = threading.Condition()
		threading.Thread(target=self._Err, daemon=True).start()
		threading.Thread(target=self._Read, daemon=True).start()
		threading.Thread(target=self._Out, daemon=True).start()

	def _Err(self):
		# The sizes, and anything else the encoder says
		f = self.proc.stderr
		buf = b""
		while True:
			try:
				chunk = f.read(65536)
			except (OSError, ValueError):
				chunk = b""
			if not chunk:
				self.sizes.put(None)
				return
			buf += chunk
			while b"\n" in buf:
				line, buf = buf.split(b"\n", 1)
				if line.startswith(TAG):
					parts = line[len(TAG):].split()
					self.sizes.put(int(parts[1]))
				elif line.strip():
					self.errors.append(line.decode("utf-8", "replace")[:300])

	def _Read(self):
		# The stream, read as it comes: a packet bigger than the pipe's buffer must not wait for its size's line (an
		# encoder that writes the line after the packet would block on it for good)
		f = self.proc.stdout
		while True:
			try:
				chunk = f.read(1 << 20)
			except (OSError, ValueError):
				chunk = b""
			with self.cond:
				if chunk:
					self.data += chunk
				else:
					self.eof = True
				self.cond.notify_all()
			if not chunk:
				return

	def _Out(self):
		# Each packet: its size from its line, its bytes from the stream read so far
		while True:
			n = self.sizes.get()
			if n is None:
				break
			with self.cond:
				while len(self.data) < n and not self.eof:
					self.cond.wait()
				if len(self.data) < n:
					break
				packet = bytes(self.data[:n])
				del self.data[:n]
			with self.lock:
				meta = self.pending.popleft() if self.pending else None
			self.out.put((meta, packet, self.now()))
		self.ended = True
		self.out.put(None)

	def Put(self, frame, meta):
		with self.lock:
			self.pending.append(meta)
		try:
			self.proc.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
		except (BrokenPipeError, OSError, ValueError):
			self.ended = True
			raise RuntimeError("{}'s encoder ended: {}".format(self.name, self.Why()))

	def Ready(self):
		# A packet is out (or the encoder ended): Get won't wait
		return not self.out.empty()

	def Get(self, timeout=None):
		try:
			item = self.out.get(timeout=timeout)
		except queue.Empty:
			return None
		if item is None:
			self.out.put(None)
		return item

	def Why(self):
		return " | ".join(self.errors) if self.errors else "exit code {}".format(self.proc.poll())

	def Close(self):
		try:
			self.proc.stdin.close()
		except OSError:
			pass
		try:
			self.proc.wait(2)
		except subprocess.TimeoutExpired:
			self.proc.kill()
			self.proc.wait(5)


class Decoder:
	"""One camera's decoder (PyAV, software). Decode(packet) gives the frame's gray levels as (h, w, 1) uint8, or
	None while it waits for a keyframe (a stream joined midway: never, as each connection starts with one)."""

	def __init__(self, codec_code, shape, threads=0):
		import av
		self.av = av
		self.shape = tuple(shape)
		name = "hevc" if codec_code == wire.HEVC else "h264"
		self.ctx = av.CodecContext.create(name, "r")
		# Slice (WPP) threads only: frame threads would hold frames back
		self.ctx.thread_type = "SLICE"
		self.ctx.thread_count = int(threads)
		try:
			self.ctx.flags |= av.codec.context.Flags.low_delay
		except Exception:
			pass
		self.buf = np.empty(self.shape, np.uint8)

	def Decode(self, packet):
		frames = self.ctx.decode(self.av.Packet(bytes(packet)))
		if not frames:
			return None
		f = frames[-1]
		y = f.planes[0]
		h, w = self.shape[0], self.shape[1]
		a = np.frombuffer(y, np.uint8).reshape(-1, y.line_size)[:h, :w]
		self.buf[:, :, 0] = a
		return self.buf


def Stamp(img, number):
	"""Writes number (32 bits) into the frame's top-left corner as 32 blocks of 8 x 8 pixels, white for 1, so the
	GPU side can read back which frame it decoded (ReadStamp), through any lossy codec at the qualities used."""
	for b in range(32):
		img[0:8, b * 8:(b + 1) * 8] = 255 if (int(number) >> b) & 1 else 0


def ReadStamp(img):
	v = 0
	for b in range(32):
		if img[2:6, b * 8 + 2:b * 8 + 6].mean() > 127:
			v |= 1 << b
	return v
