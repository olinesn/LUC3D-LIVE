"""
The messages between the rig side (rig.py) and the GPU side (gpu.py), over one
connection: an ssh session through the relay (tunnel.py), or TCP straight
across a LAN.

Every message is an 8-byte head, then its body:

  4 bytes   kind (ASCII)
  uint32    body bytes (little-endian)

Kinds:

  HELO  rig -> GPU   JSON: the feed (camera rings' names, frame shapes, frame
                     rate, camera names), the codec, the rig's host name and
                     clock name, the contract version
  DESC  GPU -> rig   JSON: the results ring's description, as campy-live made
                     it on the GPU (luc3d_feeds.liveresults), once it is there
  SET   rig -> GPU   one set of frames: SET_HEAD, then per camera CAM_HEAD,
                     then every camera's payload in camera order
  ACK   GPU -> rig   ACK: a set arrived whole (the GPU clock's receive time)
  ROW   GPU -> rig   ROW_HEAD, then one results row's bytes (DESC's dtype)
  PING  either way   PING: the sender's clock, 0; answered by PONG: the
  PONG               sender's clock echoed, the answering side's clock
  BYE   either way   JSON: why the connection ends ("recording ended", ...)

The rig's clock (luc3d_feeds.clock.HostNs) stamps the frames. With one rig,
the GPU side passes those stamps through untouched into its rings, so
campy-live's rows on the GPU carry the rig's frame times (host_ns) and the rig
can time each row on its own clock.

With several camera units (gpu.py --unit), each has its own clock, and
campy-live pairs the cameras' frames by host time (luc3d_live_pose.live
Cameras.Repair), so they must be on one clock: the GPU side's. The GPU side
learns each unit's offset (unit clock - GPU clock) from PING/PONG, the
answer with the shortest round trip of the last few seconds, and writes each
frame's host time less it. ROW_HEAD's last field gives that unit its offset,
so it can put the row's host times back on its own clock.
"""

import json, socket, struct

HEAD = struct.Struct("<4sI")
# set number (the frame number all cameras share), rig clock when the send began, cameras
SET_HEAD = struct.Struct("<qqI")
# frame number, host time (rig clock), camera timestamp (s), codec, payload bytes
CAM_HEAD = struct.Struct("<qqdBI")
# set number, GPU clock when the set had arrived whole, GPU clock when its frames were in the rings
ACK = struct.Struct("<qqq")
# row count on the GPU, the row's set number (a unit's own: its first camera's frame in the row, cam_frame), GPU
# clock: set received, frames in the rings, row seen; this unit's clock less the GPU side's (the row's host times
# are on the GPU side's clock plus it; 0 with one rig)
ROW_HEAD = struct.Struct("<qqqqqq")
PING = struct.Struct("<qq")

RAW, JPEG, HEVC, H264 = 0, 1, 2, 3
CODECS = {"raw": RAW, "jpeg": JPEG, "hevc": HEVC, "h264": H264}
STREAMS = (HEVC, H264) # each camera one video stream (stream.py), not a picture a frame
MAX_BODY = 1 << 30


class Closed(Exception):
	"""The other side closed the connection."""


def Send(sock, kind, body=b""):
	if isinstance(body, (list, tuple)):
		n = sum(len(b) for b in body)
		sock.sendall(HEAD.pack(kind, n) + b"".join(bytes(b) for b in body))
	else:
		sock.sendall(HEAD.pack(kind, len(body)) + bytes(body))


def SendJson(sock, kind, obj):
	Send(sock, kind, json.dumps(obj, separators=(",", ":")).encode("utf-8"))


def RecvExactly(sock, n, into=None):
	buf = into if into is not None else bytearray(n)
	view = memoryview(buf)
	got = 0
	while got < n:
		k = sock.recv_into(view[got:n])
		if k == 0:
			raise Closed()
		got += k
	return buf


def Recv(sock):
	"""(kind, body) of the next message."""
	kind, n = HEAD.unpack(bytes(RecvExactly(sock, HEAD.size)))
	if n > MAX_BODY:
		raise ValueError("a message of {} bytes: not this protocol".format(n))
	return kind, RecvExactly(sock, n) if n else bytearray()


def Tune(sock):
	"""Low delay: no Nagle, large buffers (a set is about a megabyte). A socket pair (to ssh) has no Nagle."""
	if sock.family in (socket.AF_INET, socket.AF_INET6):
		sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
	for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
		try:
			sock.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
		except OSError:
			pass
	return sock


def PackSet(set_number, sent_ns, cams, payloads):
	"""cams: [(frame number, host ns, stamp, codec)], payloads: [bytes-like] in the same order."""
	parts = [SET_HEAD.pack(set_number, sent_ns, len(cams))]
	for (frame, host, stamp, codec), payload in zip(cams, payloads):
		parts.append(CAM_HEAD.pack(frame, host, stamp, codec, len(payload)))
	return parts + list(payloads)


def UnpackSet(body):
	"""(set number, sent ns, [(frame, host, stamp, codec, memoryview payload)])."""
	view = memoryview(body)
	set_number, sent_ns, n = SET_HEAD.unpack_from(view, 0)
	at = SET_HEAD.size
	heads = []
	for _ in range(n):
		heads.append(CAM_HEAD.unpack_from(view, at))
		at += CAM_HEAD.size
	cams = []
	for frame, host, stamp, codec, size in heads:
		cams.append((frame, host, stamp, codec, view[at:at + size]))
		at += size
	if at != len(body):
		raise ValueError("a set of {} bytes says {}".format(len(body), at))
	return set_number, sent_ns, cams
