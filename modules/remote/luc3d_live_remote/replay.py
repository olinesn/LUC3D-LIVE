"""
Plays recorded videos into campy-style camera rings at the recording's frame
rate, as campy-acquire would with liveFeed on: a test feed for the rig side
(and for campy-live itself) before any live animal session.

Each camera's first --load-seconds are decoded into memory first (OpenCV's
FFmpeg reads HEVC, H.264, AV1; a unit's raw stream, .hevc / .h264 as
tests/remote/encode_replay.py writes it, goes through PyAV, its Y plane
kept, so the gray levels are the camera's own; a .npy is frames already
decoded), optionally kept as .npy beside --cache, and
then played on a loop for --seconds: frame k of every camera is written at
start + k / fps (+ c * --spread-ms / (cameras - 1) for camera c: 8 real FLIR
cameras on one USB controller arrive spread over about 5 ms), stamped with
campy's host clock as it is written. Frame numbers count from 1 and never
repeat, so a loop is just more frames to the readers.

For camera units, each computer replays its own cameras, and frame k should
play at the same moment on each, as a shared trigger would make it. One
replay leads (--lead host:port: it answers there with its clock) and the
others follow it (--follow host:port): they start with it, and ask for its
time all along, so they stay together however long they play. --start-at (a
time on the computers' own clocks) only starts them together, and only as
well as NTP or PTP keeps those clocks: two units on internet time servers
were 18 ms apart, more than a frame, and two replays started that way
drifted 5 ms in 25 minutes. --stamp writes each frame's number into its corner (stream.Stamp), so
the GPU side can check every frame it decodes is the one it says
(gpu.py --check-stamps).
"""

import argparse, os, socket, struct, threading, time

import numpy as np

from luc3d_feeds import clock, livefeed, strictjson
from luc3d_live_remote import stream


STREAMS = (".hevc", ".h265", ".h264")


def Decode(path, n, cache=""):
	if path.endswith(".npy"):
		# Frames already decoded (another computer's --cache): frames x height x width [x 1]
		# Into memory, as a copy: a mapped file's frames are read-only, and --stamp writes into them
		frames = np.load(path, mmap_mode="r")[:n]
		return np.array(frames).reshape(frames.shape[:3] + (1,))
	if cache:
		npy = os.path.join(cache, os.path.basename(os.path.dirname(path)) + "_" + os.path.basename(path) +
			".{}.npy".format(n))
		if os.path.exists(npy):
			return np.load(npy) # into memory: mapped from a network disk, playing reads it at the feed's rate
	frames = None
	k = 0
	if path.endswith(STREAMS):
		# A camera unit's stream as encoded (encode_replay.py): each frame's Y plane, the camera's own gray levels
		import av
		with av.open(path) as c:
			for f in c.decode(c.streams.video[0]):
				y = f.planes[0]
				if frames is None:
					frames = np.empty((n, f.height, f.width, 1), np.uint8)
				frames[k, :, :, 0] = np.frombuffer(y, np.uint8).reshape(-1, y.line_size)[:f.height, :f.width]
				k += 1
				if k >= n:
					break
	else:
		import cv2
		cap = cv2.VideoCapture(path)
		if not cap.isOpened():
			raise SystemExit("can't open {}".format(path))
		while k < n:
			ok, img = cap.read()
			if not ok:
				break
			g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
			if frames is None:
				frames = np.empty((n,) + g.shape + (1,), np.uint8)
			frames[k, :, :, 0] = g
			k += 1
		cap.release()
	if not k:
		raise SystemExit("no frames in {}".format(path))
	frames = frames[:k]
	if cache:
		os.makedirs(cache, exist_ok=True)
		np.save(npy, frames)
	return frames


def SleepUntil(t_ns):
	while True:
		left = t_ns - clock.HostNs()
		if left <= 0:
			return
		if left > 2_000_000:
			time.sleep((left - 1_500_000) / 1e9)


ASK = struct.Struct("<q") # the follower's clock as it asks
ANSWER = struct.Struct("<qqq") # that, echoed; the leader's clock; frame 1's time on it (0: not set yet)


class Lead:
	"""The replay the others follow: answers each message with this computer's clock and frame 1's time on it."""

	def __init__(self, now=clock.HostNs):
		self.now = now
		self.start = 0
		self.asked = threading.Event()

	def Answer(self, ask):
		self.asked.set()
		return ANSWER.pack(ASK.unpack(ask)[0], self.now(), self.start)

	def Serve(self, sock):
		while True:
			try:
				data, who = sock.recvfrom(64)
			except ConnectionResetError: # Windows: an answer to a follower that has ended
				continue
			except OSError: # closed
				return
			if len(data) == ASK.size:
				sock.sendto(self.Answer(data), who)


class Follow:
	"""A replay that follows another's clock (Lead): the offset is learnt as the GPU side learns a unit's."""

	def __init__(self, now=clock.HostNs):
		from luc3d_live_remote.gpu import Clock
		self.now = now
		self.clock = Clock()
		self.start = 0 # frame 1's time, on the leader's clock
		self.ready = threading.Event()

	def Ask(self):
		return ASK.pack(self.now())

	def Got(self, answer):
		back = self.now()
		sent, theirs, start = ANSWER.unpack(answer)
		self.clock.Pong(sent, theirs, back)
		self.start = start
		if start and len(self.clock.samples) >= 10:
			self.ready.set()

	def Here(self, theirs):
		"""A time on the leader's clock, on this computer's."""
		return theirs - self.clock.offset

	def Serve(self, sock, stop, every=0.1):
		while not stop.is_set():
			try:
				sock.send(self.Ask())
				self.Got(sock.recv(64))
			except OSError: # no answer (yet): the leader isn't there, or has ended; the last offset stands
				pass
			stop.wait(every)


def Main(argv=None):
	p = argparse.ArgumentParser(prog="luc3d-live-remote replay", description=__doc__.strip().split("\n\n")[0])
	p.add_argument("--videos", required=True, help="One video per camera, comma-separated, in camera order")
	p.add_argument("--names", default="", help="The cameras' names, comma-separated (default: each video's folder)")
	p.add_argument("--feed", default=livefeed.DEFAULT_NAME)
	p.add_argument("--fps", type=float, default=60)
	p.add_argument("--load-seconds", type=float, default=10, help="How much of each video to hold in memory")
	p.add_argument("--seconds", type=float, default=60, help="How long to play (looping)")
	p.add_argument("--spread-ms", type=float, default=5.0, help="First to last camera's frame of a set")
	p.add_argument("--cache", default="", help="Keep the decoded frames here as .npy (and use them next time)")
	p.add_argument("--start-delay", type=float, default=2.0, help="Seconds between making the rings and frame 1")
	p.add_argument("--start-at", type=float, default=0, help="Frame 1 at this time (seconds since 1970, on this "
		"computer's clock): replays on several computers start together")
	p.add_argument("--lead", default="", help="host:port here where other computers' replays follow this one (UDP); "
		"frame 1 is --start-delay after the first of them asks")
	p.add_argument("--follow", default="", help="host:port of the replay to start and keep time with")
	p.add_argument("--wait-sec", type=float, default=120, help="Give up when the other replay isn't there by then")
	p.add_argument("--stamp", action="store_true", help="Write each frame's number into its top-left corner")
	a = p.parse_args(argv)
	if bool(a.lead) + bool(a.follow) + bool(a.start_at) > 1:
		p.error("--lead, --follow and --start-at each set the start: give one")
	paths = a.videos.split(",")
	names = a.names.split(",") if a.names else [os.path.basename(os.path.dirname(x)) for x in paths]
	n = int(round(a.load_seconds * a.fps))
	t0 = time.monotonic()
	clips = [Decode(x, n, a.cache) for x in paths]
	n = min(len(c) for c in clips)
	print("decoded {} frames x {} cameras in {:.1f} s".format(n, len(clips), time.monotonic() - t0), flush=True)
	writers = []
	for i, (c, name) in enumerate(zip(clips, names)):
		desc = strictjson.dumps({"kind": livefeed.CAMERA_KIND, "replay": paths[i], "pid": os.getpid()},
			separators=(",", ":"))
		writers.append(livefeed.RingWriter(livefeed.RingName(a.feed, i), c.shape[1:], np.uint8, frameRate=a.fps,
			camera=i, cameraName=name, description=desc))
	period = 1e9 / a.fps
	spread = a.spread_ms * 1e6 / max(1, len(clips) - 1)
	total = int(round(a.seconds * a.fps))
	late = 0
	follow = sock = None
	stop = threading.Event()
	if a.lead or a.follow:
		host, port = (a.lead or a.follow).rsplit(":", 1)
		sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
		other = Lead() if a.lead else Follow()
		if a.lead:
			sock.bind((host, int(port)))
			threading.Thread(target=other.Serve, args=(sock,), daemon=True).start()
		else:
			sock.settimeout(0.5)
			sock.connect((host, int(port)))
			follow = other
			threading.Thread(target=other.Serve, args=(sock, stop), daemon=True).start()
		if not (other.asked if a.lead else other.ready).wait(a.wait_sec):
			for w in writers:
				w.Close()
			raise SystemExit("no replay {} within {:g} s".format("followed" if a.lead else "at " + a.follow, a.wait_sec))
		if a.lead:
			other.start = clock.HostNs() + int(a.start_delay * 1e9)
		start = other.start
	elif a.start_at:
		start = clock.HostNs() + int((a.start_at - time.time()) * 1e9)
		if start < clock.HostNs():
			raise SystemExit("--start-at is {:.1f} s ago".format((clock.HostNs() - start) / 1e9))
	else:
		start = clock.HostNs() + int(a.start_delay * 1e9)
	try:
		for k in range(total):
			base = start + int(k * period)
			if follow:
				base = follow.Here(base)
			for i, w in enumerate(writers):
				img = clips[i][k % n]
				if a.stamp:
					stream.Stamp(img[:, :, 0], k + 1)
				SleepUntil(base + int(i * spread))
				w.Write(img, k + 1, clock.HostNs(), k / a.fps)
			if (clock.HostNs() - base) / 1e6 > period / 1e6 + a.spread_ms:
				late += 1
	finally:
		stop.set()
		for w in writers:
			w.Close()
		if sock:
			sock.close()
	if follow:
		offsets = [o for _, o, _ in follow.clock.history]
		print("followed {}: its clock moved {:.3f} ms against this one's (round trip {:.3f} ms)".format(a.follow,
			(offsets[-1] - offsets[0]) / 1e6, follow.clock.rtt / 1e6), flush=True)
	print("played {} sets at {} fps ({} late)".format(total, a.fps, late), flush=True)
