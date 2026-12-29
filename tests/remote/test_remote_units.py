"""Camera units (gpu.py --unit): two rig sides, each with its own cameras, frame numbers and clock (one 300 ms ahead,
one 250 ms behind), into one GPU side over TCP on loopback, with a stand-in for campy-live that pairs the cameras by
host time. Checks each unit's clock is learnt, every frame's stamped number reads back after decoding, the sets pair
across units, each unit gets the rows back matched to its own sets and on its own clock, a unit that drops comes back
with a new stream, and camera names two units share are refused. And the stream codecs on their own: one packet a
frame, each decoded as soon as it comes, a keyframe at each start."""

import json, os, platform, subprocess, sys, threading, time, types

import numpy as np
import pytest

from luc3d_feeds import clock, livefeed, liveresults

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_remote_bridge import FreePort, Proxy # noqa: E402

SHAPE = (64, 256, 1) # 256 wide: the stamp's 32 blocks of 8 px


def Picture(frame, slot, shape=SHAPE):
	"""Camera slot's frame: a level, a bar that moves, and the frame's number stamped in its corner."""
	from luc3d_live_remote import stream
	img = np.full(shape, (frame * 7 + slot * 31) % 200 + 20, np.uint8)
	x = (frame * 3) % (shape[1] - 16)
	img[24:56, x:x + 16] = 230
	stream.Stamp(img[:, :, 0], frame)
	return img


def StreamTools(encoder="ffmpeg"):
	"""Skips unless this computer can run the stream codecs: PyAV, campy's encoder settings, and ffmpeg 6.1 or newer
	(or, for gst, GStreamer's bindings in the system's Python and a Jetson's encoder)."""
	try:
		import av # noqa: F401
		from campy import writer # noqa: F401
	except ImportError as e:
		pytest.skip("no {}".format(e.name))
	from luc3d_live_remote import stream
	if encoder == "gst":
		probe = "import gi; gi.require_version('Gst', '1.0'); from gi.repository import Gst; Gst.init(None); " \
			"assert Gst.ElementFactory.find('nvv4l2h265enc')"
		if not os.path.exists("/usr/bin/python3") or subprocess.run(["/usr/bin/python3", "-c", probe],
				capture_output=True).returncode:
			pytest.skip("no Jetson encoder (nvv4l2h265enc) through the system's Python")
		return
	try:
		exe = stream.Ffmpeg()
	except SystemExit as e:
		pytest.skip(str(e))
	v = stream.FfmpegVersion(exe)
	if v is None or v < stream.MIN_FFMPEG:
		pytest.skip("ffmpeg {} at {}: the stream codecs need 6.1 or newer".format(v, exe))


def NalTypes(packet, codec):
	"""The NAL unit types in an Annex-B packet."""
	out, i, b = [], 0, bytes(packet)
	while True:
		i = b.find(b"\x00\x00\x01", i)
		if i < 0 or i + 3 >= len(b):
			return out
		h = b[i + 3]
		out.append((h >> 1) & 0x3F if codec == "hevc" else h & 0x1F)
		i += 3


def test_encoder_takes_a_packet_bigger_than_a_pipe_before_its_line():
	"""An encoder that writes a packet's bytes before its size's line (gst_encode.py did, and the Jetson's keyframes at
	QP 24 or finer are bigger than a pipe's 64 KiB): the packet still comes out, and the encoder isn't left blocked on a
	reader waiting for the line."""
	from luc3d_live_remote import stream
	sizes = (300000, 70000, 5)
	script = ("import sys\n"
		"for n in {}:\n"
		"    if len(sys.stdin.buffer.read(16)) < 16: break\n"
		"    sys.stdout.buffer.write(bytes([n % 251]) * n); sys.stdout.buffer.flush()\n"
		"    sys.stderr.buffer.write(b'LIVEPKT 0 %d\\n' % n); sys.stderr.buffer.flush()\n").format(sizes)
	enc = stream.Encoder([sys.executable, "-c", script], name="fake", say=lambda *a: None)
	try:
		for k, n in enumerate(sizes):
			enc.Put(np.zeros((4, 4, 1), np.uint8), k)
			item = enc.Get(10)
			assert item is not None, (k, enc.Why())
			assert item[0] == k and item[1] == bytes([n % 251]) * n, (k, len(item[1]))
	finally:
		enc.Close()


SLOW_ENCODER = """
import queue, sys, threading, time
q = queue.Queue()
def Write():
	n = 0
	while True:
		t = q.get()
		if t is None:
			return
		time.sleep(max(0, t + 0.04 - time.monotonic())) # 40 ms a frame, more than a frame interval at 60 fps
		sys.stderr.buffer.write(b"LIVEPKT %d 3\\n" % n)
		sys.stderr.buffer.flush()
		sys.stdout.buffer.write(b"abc")
		sys.stdout.buffer.flush()
		n += 1
threading.Thread(target=Write).start()
while True:
	if len(sys.stdin.buffer.read(16)) < 16:
		q.put(None)
		break
	q.put(time.monotonic())
"""


def test_x265_4_runs_in_plain_c_on_arm():
	# x265 4.x's ARM assembly gives wrong frames (stream.X265PlainC); 3.5's and other machines' assembly is kept
	from luc3d_live_remote import stream
	assert stream.X265PlainC("aarch64", (4, 3))
	assert stream.X265PlainC("arm64", (4, 0))
	assert not stream.X265PlainC("aarch64", (3, 5))
	assert not stream.X265PlainC("x86_64", (4, 3))
	assert not stream.X265PlainC("aarch64", None)
	cmd, _ = stream.EncoderCommand(stream.Ffmpeg(), (64, 256, 1), 60, "hevc", 26, "")
	params = cmd[len(cmd) - cmd[::-1].index("-x265-params")] # the last: campy's recording settings may give one too
	plain = stream.X265PlainC(platform.machine(), stream.X265Version(stream.Ffmpeg()))
	assert params.endswith(":asm=0") == plain, (platform.machine(), stream.X265Version(stream.Ffmpeg()), params)


def test_replay_stamps_frames_read_from_a_npy(tmp_path):
	# Frames another computer decoded (--cache) come as a .npy, mapped read-only: --stamp writes into them. Before,
	# a unit's replay failed at its first frame (assignment destination is read-only)
	from luc3d_live_remote import replay, stream
	p = str(tmp_path / "Camera0.600.npy")
	np.save(p, np.full((3,) + SHAPE[:2], 50, np.uint8))
	frames = replay.Decode(p, 2)
	assert frames.shape == (2,) + SHAPE and frames.flags.writeable
	stream.Stamp(frames[1][:, :, 0], 5)
	assert stream.ReadStamp(frames[1][:, :, 0]) == 5
	assert np.load(p)[1, 0, 0] == 50 # the file itself unchanged


def test_a_replay_follows_anothers_clock():
	"""25 minutes on simulated clocks 18 ms apart and 3 ppm fast (two real units' drift): frame k plays at the same
	moment on both. By its own clock the second would end 4.5 ms off."""
	from luc3d_live_remote import replay
	true = [0] # ns
	drift = lambda t: t + 18_000_000 + t * 3 // 1_000_000 # noqa: E731
	lead = replay.Lead(now=lambda: true[0] + 5_000_000_000)
	follow = replay.Follow(now=lambda: drift(true[0]))
	rng = np.random.default_rng(0)
	def Ask(): # each way 0.1 ms, and up to 0.4 ms more in a queue
		ask = follow.Ask()
		true[0] += 100_000 + int(rng.uniform(0, 400_000))
		answer = lead.Answer(ask)
		true[0] += 100_000 + int(rng.uniform(0, 400_000))
		follow.Got(answer)
		true[0] += 100_000_000
	for _ in range(20):
		Ask()
	assert not follow.ready.is_set() # the leader hasn't set the start
	lead.start = lead.now() + 2_000_000_000
	Ask()
	assert follow.ready.is_set() and follow.start == lead.start
	worst = 0
	while true[0] < 25 * 60 * 1_000_000_000:
		Ask()
		worst = max(worst, abs(follow.Here(lead.now()) - drift(true[0])))
	assert worst < 250_000, worst / 1e6


def test_two_replays_start_together(tmp_path, monkeypatch):
	"""replay --lead and --follow, over UDP on loopback: the follower, there first and with another start of its own,
	plays frame k when the leader does. A follower with no leader gives up."""
	from luc3d_live_remote import replay
	np.save(tmp_path / "c.npy", np.full((3,) + SHAPE[:2], 50, np.uint8))
	at = {}
	write = livefeed.RingWriter.Write
	def Write(self, img, frame, host, stamp):
		at.setdefault(threading.current_thread().name, {})[frame] = host
		return write(self, img, frame, host, stamp)
	monkeypatch.setattr(livefeed.RingWriter, "Write", Write)
	where, tag = "127.0.0.1:{}".format(FreePort()), "w{}".format(os.getpid() % 10000)
	args = ["--videos", str(tmp_path / "c.npy"), "--seconds", "1", "--wait-sec", "20"]
	runs = [threading.Thread(target=replay.Main, name=name, args=(args + more,), daemon=True) for name, more in (
		("follow", ["--follow", where, "--feed", tag + "f", "--start-delay", "0"]),
		("lead", ["--lead", where, "--feed", tag + "l", "--start-delay", "1.5"]))]
	for t in runs:
		t.start()
		time.sleep(0.3)
	for t in runs:
		t.join(30)
	assert sorted(at["lead"]) == sorted(at["follow"]) == list(range(1, 61))
	apart = [abs(at["lead"][k] - at["follow"][k]) / 1e6 for k in at["lead"]]
	assert np.median(apart) < 5, apart # a busy computer writes some late
	with pytest.raises(SystemExit):
		replay.Main(args[:4] + ["--wait-sec", "0.3", "--follow", where, "--feed", tag + "n"])


def test_gst_path_chooses_the_jetson_encode_path():
	"""--gst-path: nv12 (the default) gives the encoder each gray frame as NV12, with no campy chain; campy gives
	campy's own Jetson chain; anything else is refused."""
	from luc3d_live_remote import stream
	cmd, _ = stream.GstCommand((1024, 1280, 1), 60)
	assert "--chain" not in cmd
	cmd, _ = stream.GstCommand((1024, 1280, 1), 60, encoder="x265enc")
	assert "--chain" not in cmd and cmd[cmd.index("--encoder") + 1] == "x265enc"
	with pytest.raises(ValueError):
		stream.GstCommand((1024, 1280, 1), 60, path="fast")
	try:
		from campy import writer
	except ImportError:
		pytest.skip("no campy: its chain isn't checked")
	if not hasattr(writer, "JetsonEncoderArgs"):
		pytest.skip("this campy has no Jetson chain")
	cmd, _ = stream.GstCommand((1024, 1280, 1), 60, path="campy")
	chain = cmd[cmd.index("--chain") + 1]
	assert chain.startswith("rawvideoparse") and "num-B-Frames=0" in chain


# An awake stream's stand-in, as gst_awake.py: until its stdin ends, or, with an argument, ends by itself saying why
FAKE_AWAKE = """
import sys
if len(sys.argv) > 1:
	sys.stderr.write("some library's line\\n" + sys.argv[1] + "\\n")
	sys.exit(1)
sys.stdin.buffer.read()
"""


def test_the_awake_stream_lives_as_long_as_the_connection(monkeypatch):
	"""--gst-awake: one awake stream for all the cameras, kept over new encoders on the same rig side, ended by Reset
	(no connection, or the end); without the option none. If it ends by itself, the encoders go on, it is said once,
	and the next Start has a new one."""
	from luc3d_live_remote import codec, stream
	how, sides = [], []
	monkeypatch.setattr(stream, "GstCommand", lambda *a: ([sys.executable, "-c", SLOW_ENCODER], None))
	monkeypatch.setattr(stream, "AwakeCommand", lambda side, python="": sides.append(side) or
		[sys.executable, "-c", FAKE_AWAKE] + how)
	said = []
	c = codec.Codec("hevc", 26, stream_options=dict(encoder="gst", gst_awake=256), awake_ended=said.append)
	img = np.zeros((4, 4, 1), np.uint8)
	try:
		c.Start([img.shape] * 2, 60, ["a", "b"])
		first = c.awake
		c.Start([img.shape] * 2, 60, ["a", "b"])
		assert c.awake is first and first.Running() and sides == [256]
		c.Reset()
		assert c.awake is None and not first.Running()
		first.watcher.join(10)
		assert said == [] # ended on purpose

		how.append("no encoder left")
		c.Start([img.shape] * 2, 60, ["a", "b"])
		broken = c.awake
		broken.watcher.join(20)
		assert said == ["some library's line | no encoder left"]
		assert c.Encode([img, img], [1, 1], timeout=20) == [b"abc", b"abc"]
		how.clear()
		c.Start([img.shape] * 2, 60, ["a", "b"])
		assert c.awake is not broken and c.awake.Running() and len(said) == 1
		c.Reset()

		c = codec.Codec("hevc", 26, stream_options=dict(encoder="gst"))
		c.Start([img.shape], 60, ["a"])
		assert c.awake is None and c.Describe()["gst_awake"] == 0
	finally:
		c.Reset()


def test_gst_awake_reaches_the_encoders_and_its_end_the_logs(tmp_path, capsys):
	"""rig --gst-awake: to the codec and what the logs say of it; an awake stream that ended by itself is counted and in
	rig-events.jsonl. Refused where there is no Jetson encoder to keep awake, and at a size it doesn't take."""
	from luc3d_live_remote import rig
	base = ["--codec", "hevc", "--encoder", "gst", "--out", str(tmp_path)]
	r = rig.Rig(rig.Parser().parse_args(base + ["--gst-awake", "256"]))
	assert r.codec.opts["gst_awake"] == r.codec.Describe()["gst_awake"] == 256
	r.codec.awakeEnded("no encoder left")
	assert r.c["awake_ended"] == 1
	for log in (r.events, r.setsLog, r.rowsLog):
		log.Close()
	last = json.loads(open(tmp_path / "rig-events.jsonl").read().splitlines()[-1])
	assert (last["kind"], last["error"]) == ("awake stream ended", "no encoder left")
	for bad in (["--encoder", "ffmpeg", "--gst-awake", "256"], ["--codec", "jpeg", "--gst-awake", "256"],
			["--gst-encoder", "x265enc", "--gst-awake", "256"], ["--gst-awake", "100"], ["--gst-awake", "257"],
			["--gst-awake", "-1"]):
		with pytest.raises(SystemExit):
			rig.Main(base + bad)
		assert "--gst-awake" in capsys.readouterr().err, bad


def test_the_awake_stream_is_on_by_default_beside_a_jetsons_encoder_only(tmp_path):
	"""With no --gst-awake: 256 for --encoder gst with a Jetson's element, none for ffmpeg, another element or JPEG;
	--gst-awake 0 turns it off."""
	from luc3d_live_remote import rig
	jetson = ["--codec", "hevc", "--encoder", "gst"]
	for k, (args, side) in enumerate(((jetson, 256), (jetson + ["--gst-encoder", "nvv4l2h265enc"], 256),
			(jetson + ["--gst-awake", "0"], 0), (jetson + ["--gst-awake", "1280"], 1280),
			(jetson + ["--gst-encoder", "x265enc"], 0), (["--codec", "hevc"], 0), ([], 0))):
		r = rig.Rig(rig.Parser().parse_args(args + ["--out", str(tmp_path / str(k))]))
		for log in (r.events, r.setsLog, r.rowsLog):
			log.Close()
		assert r.codec.opts["gst_awake"] == side, args


@pytest.mark.alone # reads the encoder's clock while it encodes in real time
def test_the_awake_stream_raises_a_jetsons_encoder_clock():
	"""On a Jetson: with the awake stream, the encoder's clock is at least 1.5 times as high while 2 cameras encode at
	60 fps, and their streams are the same bytes. It ends when its rig side is killed, too."""
	import glob
	StreamTools("gst")
	clocks = glob.glob("/sys/class/devfreq/*.nvenc/cur_freq")
	if not clocks:
		pytest.skip("no encoder clock to read (/sys/class/devfreq/*.nvenc)")
	from luc3d_live_remote import codec, stream
	shape = (1024, 1280, 1)
	pictures = [[Picture(k, cam, shape) for cam in range(2)] for k in range(1, 181)]
	mhz, streams = {}, {}
	for side in (0, 256):
		c = codec.Codec("hevc", 26, stream_options=dict(encoder="gst", gst_awake=side))
		try:
			c.Start([shape] * 2, 60, ["a", "b"])
			seen, out = [], []
			t0 = None
			for k, imgs in enumerate(pictures):
				while t0 is not None and time.monotonic() < t0 + k / 60:
					time.sleep(0.001)
				out.append(c.Encode(imgs, [k, k], timeout=20))
				t0 = t0 or time.monotonic() # from the first packets: the encoders have started
				if k >= 60:
					seen.append(int(open(clocks[0]).read()) / 1e6)
			assert not side or c.awake.Running()
			mhz[side], streams[side] = float(np.mean(seen)), out
		finally:
			c.Reset()
	assert mhz[256] > 1.5 * mhz[0], mhz
	assert streams[256] == streams[0]

	# A rig side that is killed closes nothing itself
	script = "import subprocess, sys, time; p = subprocess.Popen({!r}, stdin=subprocess.PIPE, " \
		"stdout=subprocess.DEVNULL); print(p.pid, flush=True); time.sleep(60)".format(stream.AwakeCommand(256))
	parent = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE)
	pid = int(parent.stdout.readline())
	time.sleep(2)
	assert os.path.exists("/proc/{}".format(pid))
	parent.kill()
	parent.wait()
	t_end = time.monotonic() + 10
	while os.path.exists("/proc/{}".format(pid)) and time.monotonic() < t_end:
		time.sleep(0.05)
	assert not os.path.exists("/proc/{}".format(pid))


@pytest.mark.alone # timed
def test_sets_go_into_the_encoders_while_earlier_ones_encode():
	"""Codec.Put / Ready / Take, as the rig side uses them: two cameras whose encoders take 40 ms a frame (a Jetson's
	take ~20 ms a 1280 x 1024 frame), fed at 60 fps with up to 3 sets in them, give back all 30 sets, in order, in
	about the recording's time; one set at a time would take 30 x 40 ms."""
	from luc3d_live_remote import codec, stream
	c = codec.Codec("hevc", 26)
	c.encoders = [stream.Encoder([sys.executable, "-c", SLOW_ENCODER], name="slow{}".format(i), say=lambda *a: None)
		for i in range(2)]
	try:
		put, got = [], []
		t0 = time.monotonic()
		k = 0
		while len(got) < 30 and time.monotonic() - t0 < 5:
			while c.Ready():
				got.append((put.pop(0), c.Take(None, timeout=1)))
			if k < 30 and len(put) < 3 and time.monotonic() >= t0 + k / 60:
				c.Put([np.full((4, 4, 1), k, np.uint8)] * 2)
				put.append(k)
				k += 1
			time.sleep(0.0005)
		took = time.monotonic() - t0
		assert [g[0] for g in got] == list(range(30)), got
		assert all(p == [b"abc", b"abc"] for _, p in got)
		assert took < 0.9, took # 0.5 s of frames + 40 ms; one at a time: 1.2 s
	finally:
		c.Reset()


def Diagnosis(packets, k, shape, name, cam):
	"""Why frame k's stamp read wrong after PyAV's decoder: the same packets decoded again by the encoder's own ffmpeg,
	with its assembly code and without (-cpuflags 0: plain C), and what each part is (versions, the CPU features the
	encoder used). An encoder's fault reads wrong both ways; a decoder's reads right in C. For libx265, the frames
	encoded again with each level of its assembly code (asm=0: plain C), to say which is at fault."""
	import platform, re
	try:
		import av
		from luc3d_live_remote import stream
		exe = stream.Ffmpeg()
		h, w = int(shape[0]), int(shape[1])

		def StampOf(data, flags=()):
			r = subprocess.run([exe, "-hide_banner", "-loglevel", "error"] + list(flags) + ["-f", name, "-i",
				"pipe:0", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"], input=data, capture_output=True, timeout=60)
			px = np.frombuffer(r.stdout, np.uint8)
			px = px[:len(px) // (h * w) * h * w].reshape(-1, h, w)
			return stream.ReadStamp(px[k - 1]) if len(px) >= k else "no frame {} ({})".format(k,
				r.stderr.decode(errors="replace")[-200:])
		data = b"".join(bytes(p) for p in packets)
		said = ["ffmpeg reads {}".format(StampOf(data)), "ffmpeg -cpuflags 0 reads {}".format(StampOf(data,
			["-cpuflags", "0"]))]
		if name == "hevc":
			cmd, env = stream.EncoderCommand(exe, shape, 60, name, 18, "")
			i = len(cmd) - 1 - cmd[::-1].index("-x265-params")
			raw = b"".join(Picture(j, cam, shape).tobytes() for j in range(1, k + 1))
			for asm in ("0", "NEON", "NEON,Neon_DotProd,Neon_I8MM", "NEON,Neon_DotProd,Neon_I8MM,SVE"):
				again = list(cmd)
				again[i + 1] += ":asm=" + asm
				r = subprocess.run(again, input=raw, capture_output=True, timeout=60, env=env)
				said.append("x265 asm={} reads {}".format(asm, StampOf(r.stdout) if r.stdout else
					"(no stream: {})".format(r.stderr.decode(errors="replace")[-120:])))
		version = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=30).stdout.split("\n")[0]
		probe = subprocess.run([exe, "-hide_banner", "-f", "lavfi", "-i", "color=s=64x64", "-frames:v", "1", "-c:v",
			"libx265" if name == "hevc" else "libx264", "-f", "null", "-"], capture_output=True, text=True,
			timeout=60).stderr
		encoder = "; ".join(m.strip() for m in re.findall(r"(HEVC encoder version \S+|using cpu capabilities:[^\n]*)",
			probe))
		features = ""
		if os.path.exists("/proc/cpuinfo"):
			line = next((x for x in open("/proc/cpuinfo") if x.lower().startswith(("features", "flags"))), "")
			features = " ".join(f for f in line.split(":")[-1].split() if f in ("neon", "asimd", "sve", "sve2",
				"asimddp", "i8mm", "avx2", "avx512f"))
		return "{}. Encoder: {} ({}). PyAV {} (libavcodec {}). CPU: {} {}".format("; ".join(said), version, encoder,
			av.__version__, av.library_versions.get("libavcodec"), platform.machine(), features)
	except Exception as e:
		return "no diagnosis: {!r}".format(e)


@pytest.mark.parametrize("name,encoder,gst_path", [("hevc", "ffmpeg", ""), ("h264", "ffmpeg", ""),
	("hevc", "gst", "nv12"), ("hevc", "gst", "campy")])
def test_stream_codec_round_trip(name, encoder, gst_path):
	"""One packet a frame, in order; each frame decoded from its own packet, stamp and pixels intact; a keyframe
	first, and again first after the encoders start again (a new connection) with a new decoder. gst, on a Jetson
	only: nv12 (each gray frame as NV12 into nvv4l2h265enc) and campy (campy's chain, stream.JetsonChain)."""
	StreamTools(encoder)
	from luc3d_live_remote import codec, wire
	keyframe = (19, 20) if name == "hevc" else (5,)
	shape = SHAPE if encoder == "ffmpeg" else (256, 320, 1) # the Jetson's encoder: frames of at least 145 x 49
	c = codec.Codec(name, quality=18, stream_options=dict(encoder=encoder, gst_path=gst_path or "nv12"))
	frames = 40
	try:
		for run in range(2):
			c.Start([shape, shape], 60, ["a", "b"])
			d = codec.Decoder(threads=1)
			sent = [[], []]
			for k in range(1, frames + 1):
				imgs = [Picture(k, 0, shape), Picture(k, 1, shape)]
				packets = c.Encode(imgs, [k, k], timeout=20)
				for cam, (img, p) in enumerate(zip(imgs, packets)):
					sent[cam].append(p)
					types = NalTypes(p, name)
					if k == 1:
						assert any(t in keyframe for t in types), (run, types)
					else:
						assert not any(t in keyframe for t in types), (run, k, types) # --keyint 3600
					got = d._Decode((wire.CODECS[name], p, shape, np.uint8, cam))
					assert got is not None, "frame {} not out from its own packet (run {})".format(k, run)
					from luc3d_live_remote import stream
					stamp = stream.ReadStamp(got[:, :, 0])
					if stamp != k:
						pytest.fail("frame {} (run {}, camera {}) reads {} after PyAV's decoder. {}".format(k, run, cam,
							stamp, Diagnosis(sent[cam], k, shape, name, cam)))
					err = np.abs(got[8:].astype(int) - img[8:].astype(int)).mean()
					assert err < 3, (k, err)
	finally:
		c.Reset()


@pytest.mark.parametrize("gst_path", ["nv12", "campy"])
def test_gst_quality_sets_the_quantizer(gst_path):
	"""On a Jetson: a coarser quality gives a smaller stream, on both paths. The NV12 path's first settings
	(ratecontrol-enable=false, quant-p-frames) were ignored: every quality gave the same bytes."""
	StreamTools("gst")
	from luc3d_live_remote import codec
	shape = (256, 320, 1)
	rng = np.random.default_rng(1)
	base = rng.integers(0, 255, shape, dtype=np.uint8) # detail the quantizer has to throw away
	sizes = {}
	for q in (18, 40):
		c = codec.Codec("hevc", quality=q, stream_options=dict(encoder="gst", gst_path=gst_path))
		try:
			c.Start([shape], 60, ["a"])
			sizes[q] = sum(len(c.Encode([np.roll(base, k, axis=1)], [k], timeout=20)[0]) for k in range(1, 11))
		finally:
			c.Reset()
	assert sizes[40] < sizes[18] * 0.7, sizes


def UnitFeed(units, frames, fps, events_file, ready_units):
	"""Writes each unit's rings: frame k of every camera of every unit at one host time (as cameras triggered
	together), each unit numbering its frames its own way (+1000 a unit). Starts once the GPU side has every unit.
	The host times are the trigger's, exactly 1 / fps apart, however late this loop writes a frame: stamped as they
	were written, a frame 9 ms late was within half a frame of the next, and the stand-in campy-live, which pairs
	frames that near, could take either."""
	writers = []
	for u, tag in enumerate(units):
		writers.append([livefeed.RingWriter(livefeed.RingName(tag, c), SHAPE, np.uint8, frameRate=fps, camera=c,
			cameraName="u{}cam{}".format(u, c)) for c in range(2)])

	def Run():
		t_end = time.monotonic() + 30
		while time.monotonic() < t_end:
			if os.path.exists(events_file) and open(events_file).read().count('"kind": "unit"') >= ready_units:
				break
			time.sleep(0.02)
		time.sleep(0.5) # their clocks: the first PONGs
		t0 = clock.HostNs() # not time.monotonic(): on Windows it steps 15.6 ms, and a frame went before its own time
		for k in range(1, frames + 1):
			t = t0 + round(k * 1e9 / fps)
			while clock.HostNs() < t:
				time.sleep(0.0005)
			for u, ws in enumerate(writers):
				for c, w in enumerate(ws):
					n = k + 1000 * u
					w.Write(Picture(n, 2 * u + c), n, t, k / fps)
		time.sleep(0.6)
		for ws in writers:
			for w in ws:
				w.Close()
	th = threading.Thread(target=Run, daemon=True)
	th.start()
	return th


def Unit(tag, port, out, codec, offset_ms, name):
	args = [sys.executable, "-m", "luc3d_live_remote", "rig", "--feed", tag, "--cameras", "2", "--listen",
		"127.0.0.1:{}".format(port), "--codec", codec, "--out", str(out), "--wait-sec", "20", "--deadline-ms", "1000",
		"--unit-name", name, "--clock-offset-ms", str(offset_ms)]
	if codec != "raw":
		args += ["--quality", "18"]
	return subprocess.Popen(args, stdout=open(str(out) + ".console.txt", "w"), stderr=subprocess.STDOUT)


def Watch(name, seen, t_max=40):
	res = None
	t_end = time.monotonic() + t_max
	try:
		while time.monotonic() < t_end:
			if res is None:
				try:
					res = liveresults.Results(liveresults.RingName(name))
				except (FileNotFoundError, ValueError):
					time.sleep(0.01)
					continue
			for n in range(max(1, res.Latest() - res.slots + 1), res.Latest() + 1):
				if n not in seen:
					row = res.Read(n)
					if row is not None:
						seen[n] = row
			if res.Ended():
				return
			time.sleep(0.002)
	finally:
		if res is not None:
			res.Close() # (left to the garbage collector, its shared memory can't close: BufferError)


def test_the_stand_in_doesnt_wait_for_a_skipped_frame(monkeypatch):
	"""fake_live.py --pair host: the second camera's frame 2 was skipped and its frame 3 is there, so frame 2 won't
	come: no pair, at once. A frame that can still come is waited for."""
	monkeypatch.syspath_prepend(HERE)
	import fake_live
	tag = "k{}".format(os.getpid() % 10000)
	writers = [livefeed.RingWriter(livefeed.RingName(tag, c), (4, 4, 1), np.uint8, frameRate=60, camera=c,
		cameraName="cam{}".format(c)) for c in range(2)]
	readers = []

	def Write(c, n):
		writers[c].Write(np.zeros((4, 4, 1), np.uint8), n, 10 ** 9 + round(n * 1e9 / 60), n / 60)
	naps = []

	def Nap(s): # instead of time.sleep: the frame waited for comes
		naps.append(s)
		assert len(naps) == 1
		Write(1, 4)
	monkeypatch.setattr(fake_live, "time", types.SimpleNamespace(monotonic=lambda: 0.0, sleep=Nap))
	try:
		for n in (1, 2, 3, 4):
			Write(0, n)
		for n in (1, 3):
			Write(1, n)
		readers = [livefeed.RingReader(livefeed.RingName(tag, c)) for c in range(2)]
		assert fake_live.Pair(readers, 2, "no stop file") is None and not naps
		assert [f.frameNumber for f in fake_live.Pair(readers, 4, "no stop file")] == [4, 4] and len(naps) == 1
	finally:
		for r in readers:
			r.Close()
		for w in writers:
			w.Close()


@pytest.mark.alone # times rows against a 1 s deadline, with 2 rig sides and their encoders: beside other tests' load,
# the stand-in campy-live drops half a second of sets at each late frame
@pytest.mark.parametrize("codec", ["raw", "hevc"])
def test_units_join(tmp_path, codec, monkeypatch):
	"""Two units, each 2 cameras, own frame numbers and own clock, into one GPU side; with hevc, the second unit's
	connection is cut mid-recording and comes back with new streams."""
	if codec != "raw":
		StreamTools()
	monkeypatch.setenv("PYTHONPATH", HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
	from luc3d_live_remote import gpu
	tag = "u{}{}".format(os.getpid() % 10000, codec[0])
	offsets = [300.0, -250.0]
	cut = codec != "raw"
	fps, frames = 60, 300
	ports = [FreePort(), FreePort()]
	proxy = Proxy(ports[1]) if cut else None
	gpuOut = tmp_path / "gpu"
	units = ["{}x{}".format(tag, u) for u in range(2)]
	feeder = UnitFeed(units, frames, fps, str(gpuOut / "gpu-events.jsonl"), 2)
	procs = [Unit(units[u], ports[u], tmp_path / "unit{}".format(u), codec, offsets[u], "unit{}".format(u))
		for u in range(2)]
	reach = [ports[0], proxy.port if cut else ports[1]]
	g = threading.Thread(target=gpu.Main, args=(["--unit", "tcp:127.0.0.1:{}#2".format(reach[0]),
		"--unit", "tcp:127.0.0.1:{}#2".format(reach[1]), "--cameras", "4", "--prefix", tag + "g",
		"--out", str(gpuOut), "--live-module", "fake_live", "--until", "45", "--check-stamps", "--", "--pair", "host"],),
		daemon=True)
	g.start()
	seen = {}
	w = threading.Thread(target=Watch, args=(tag + "g", seen), daemon=True)
	w.start()
	if cut:
		def Cut():
			t_end = time.monotonic() + 30
			while time.monotonic() < t_end:
				if os.path.exists(gpuOut / "gpu-events.jsonl") and \
						open(gpuOut / "gpu-events.jsonl").read().count('"kind": "unit"') >= 2:
					break
				time.sleep(0.02)
			time.sleep(0.5 + 2.0)
			proxy.Cut()
		threading.Thread(target=Cut, daemon=True).start()
	try:
		for p in procs:
			p.wait(60)
	finally:
		for p in procs:
			if p.poll() is None:
				p.kill()
		if proxy:
			proxy.Close()
	feeder.join(5)
	g.join(30)
	w.join(5)

	gs = json.load(open(gpuOut / "gpu-summary.json"))
	for u, us in enumerate(gs["units"]):
		c = us["counts"]
		# Each unit's clock, learnt from its PONGs: its offset (here, on one computer, the one it was given)
		assert abs(us["clock"]["offset_ms"] - offsets[u]) < 5, us["clock"]
		assert c["sets"] >= 100, c
		# Every frame decoded from its own packet, and the right one
		assert c["frames_without_picture"] == 0, c
		assert c["stamps_wrong"] == 0 and c["stamps_checked"] >= 2 * c["sets"], c
	if cut:
		assert gs["units"][1]["counts"]["connections"] >= 2, gs["units"][1]
		events = [json.loads(line) for line in open(gpuOut / "gpu-events.jsonl")]
		assert sum(e["kind"] == "unit" and e.get("unit") == "unit1" for e in events) >= 2

	# The sets pair across units by host time: the same trigger's frame from each, their host times together
	fake = json.load(open(str(gpuOut / "campy-live") + ".fake.json"))
	assert fake["rows"] >= 150, fake
	assert len(seen) >= 150
	for row in seen.values():
		own = [int(x) for x in row["cam_frame"]]
		k = [own[0], own[1], own[2] - 1000, own[3] - 1000]
		assert len(set(k)) == 1, own
		host = [int(x) for x in row["host_ns"]]
		assert (max(host) - min(host)) / 1e6 < 5, host
		if codec == "raw":
			assert [float(x) for x in row["mean"]] == [float(Picture(own[s], s).mean()) for s in range(4)]

	for u in range(2):
		s = json.load(open(tmp_path / "unit{}".format(u) / "rig-summary.json"))
		c = s["counts"]
		# Rows back for most sets. With the cut, both units lose a second or more of them (the cut unit's link, its new
		# streams' start, and the stand-in's wait for frames that never come, as it needs every camera): checked
		# below that rows come back again after it
		assert c["published_remote"] >= (0.5 if cut else 0.7) * c["sets_sent"], c
		assert c["encoder_failures"] == 0, c
		# Rows back on the unit's own clock: timed from its own set, and from the set's last frame on any unit
		assert 0 < s["frame_to_row_ms"]["remote"]["p50"] < 300, s["frame_to_row_ms"]
		assert 0 < s["set_to_row_ms"]["p50"] < 300, s["set_to_row_ms"]
		# Each row matched to one of the unit's own sets (its own frame numbers)
		sent = np.genfromtxt(tmp_path / "unit{}".format(u) / "rig-sets.csv", delimiter=",", names=True)["set"]
		rows = np.genfromtxt(tmp_path / "unit{}".format(u) / "rig-rows.csv", delimiter=",", names=True, dtype=None,
			encoding=None)
		remote = rows["frame"][rows["source"] == "remote"]
		assert np.isin(remote, sent).mean() >= 0.95, (u, remote[:5], sent[:5])
		assert remote.min() > 1000 * u
		if cut:
			# The last second's sets (but the very last few), well after the cut (2 s into the 5 s): rows back again
			late = sent[-75:-15]
			assert np.isin(late, remote).mean() >= 0.8, (u, late, remote[-20:])


def test_units_with_one_camera_name_refused(tmp_path, monkeypatch):
	"""Two units whose cameras have the same names: the second is refused (campy-live would take its cameras for the
	first's) and told why, and the first's sets go on."""
	monkeypatch.setenv("PYTHONPATH", HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
	from luc3d_live_remote import gpu
	tag = "d{}".format(os.getpid() % 10000)
	ports = [FreePort(), FreePort()]
	units = ["{}x{}".format(tag, u) for u in range(2)]
	writers = [[livefeed.RingWriter(livefeed.RingName(t, c), SHAPE, np.uint8, frameRate=60, camera=c,
		cameraName="cam{}".format(c)) for c in range(2)] for t in units]
	procs = [Unit(units[u], ports[u], tmp_path / "unit{}".format(u), "raw", 0, "unit{}".format(u)) for u in range(2)]
	gpuOut = tmp_path / "gpu"
	g = threading.Thread(target=gpu.Main, args=(["--unit", "tcp:127.0.0.1:{}#2".format(ports[0]),
		"--unit", "tcp:127.0.0.1:{}#2".format(ports[1]), "--cameras", "4", "--prefix", tag + "g",
		"--out", str(gpuOut), "--live-module", "fake_live", "--until", "8"],), daemon=True)
	g.start()
	try:
		t0 = time.monotonic()
		for k in range(1, 241):
			while time.monotonic() < t0 + 1 + k / 60:
				time.sleep(0.0005)
			t = clock.HostNs()
			for ws in writers:
				for c, w in enumerate(ws):
					w.Write(Picture(k, c), k, t, k / 60)
		time.sleep(0.6)
		for ws in writers:
			for w in ws:
				w.Close()
		for p in procs:
			p.wait(60)
	finally:
		for p in procs:
			if p.poll() is None:
				p.kill()
	g.join(30)
	events = [json.loads(line) for line in open(gpuOut / "gpu-events.jsonl")]
	refused = [e for e in events if e["kind"] == "refused"]
	assert refused and "cam0" in refused[0]["reason"], refused
	units_served = {e.get("unit") for e in events if e["kind"] == "unit"}
	assert len(units_served) == 1, units_served
	served = units_served.pop()
	other = "unit1" if served == "unit0" else "unit0"
	# (No rows: the stand-in campy-live waits for all 4 cameras' rings)
	gs = {us["name"]: us["counts"] for us in json.load(open(gpuOut / "gpu-summary.json"))["units"]}
	assert gs[served]["sets"] >= 100, gs
	assert gs[other]["sets"] == 0, gs
	byes = [json.loads(line) for line in open(tmp_path / other / "rig-events.jsonl")]
	assert any(e["kind"] == "gpu says bye" and "another unit's" in e.get("why", "") for e in byes)
	# Refused again (it connects again) without a flood of attempts: backing off
	assert len(refused) <= 8, len(refused)
