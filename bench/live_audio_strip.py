"""
How smoothly campy-live-view's audio strip (u) moves, beside the cameras' view (campy's
campy/liveaudio.py, luc3d_live/liveviewqt.py), on any computer, without cameras or RECORDER.

A feeding process writes 8 synthetic cameras at --fps (60; 720x540 mono) and campy-live's rows for every frame (2D,
3 mice), as pull request 714's frame-time bench did, and a stand-in for RECORDER's ring buffer
(campy's tests/fake_recorder/ringwav.py, as the tests write it): two 250 kHz channels of noise and call-like sweeps, 8,192
samples a step, as RECORDER moves its pointer. Each step is written --delay-ms (16) plus up to --jitter-ms (20, at
random) after its last sample, never before the step before it: a reader polling every 5 ms then has each sound
about 42 ms after it happened (median), as the test reader had on the Dell Pro Tower Plus (14 and 15 December 2026).
The viewer's Qt window (offscreen) runs in this process for --seconds with the strip shown, and each picture of the
strip it shows is logged: when, and which sample of the ring is at its right edge.

Out (a .json, and printed):
- results_per_s: the cameras' view, campy-live's results drawn a second; with the viewer's own summary (summary)
- shown_per_s: pictures of the strip shown a second
- step_ms: how far the strip's sound moved from one shown picture to the next (ms of sound): p1, p50, p99, the
  standard deviation, and how many moved not at all (still)
- every_ms: the time from one shown picture to the next: p50, p99
- delay_ms: from a sound to its reaching the strip's right edge on the screen, sampled every millisecond (the screen
  shows the last picture shown): p50, p99, max

    python bench/live_audio_strip.py out.json [--seconds 40] [--off] [--repo <folder>] [--fps 60] [--size 1800x960]

--off leaves the strip off (the cameras' view alone); --repo imports the viewer and campy-live from another
LUC3D-LIVE checkout, to measure it the same way (campy and its tests' stand-in come from the checkout campy is
installed from, or CAMPY_TESTS); --size is the viewer's window.

results_per_s shows what the strip costs the cameras' view only when the view can't keep up with the feed: at 60 fps
a Mac's or the Dell Pro Tower Plus's view draws every result with the strip or without (59 a second), the strip's
work fitting in the time between, while in real use on that PC it drew 54-57. A faster feed (--fps 120 or more) has
the view draw as many as it can, so that the strip's cost shows in how many fewer it draws.
"""

import argparse, json, multiprocessing as mp, os, sys, tempfile, time

import numpy as np

CAMS, H, W, MICE, NODES, RATE, STEP = 8, 540, 720, 3, 15, 250000, 8192
SETTLE_S = 3.0 # the first seconds are left out of the strip's numbers (the viewer starting)
# Times are time.perf_counter's, in both processes (one clock on Windows, macOS and Linux): time.monotonic moves on
# only every 15.6 ms on Windows before Python 3.13


def CampyTests():
	# campy's tests folder, for its stand-in RECORDER (tests/fake_recorder): the checkout campy is installed from
	# (pip install -e), or CAMPY_TESTS, as LUC3D-LIVE's tests/conftest.py finds it
	import campy
	return os.environ.get("CAMPY_TESTS") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(campy.__file__))),
		"tests")


def Paths(root):
	for p in (root, os.path.join(root, "modules", "pose"), CampyTests()):
		if p not in sys.path:
			sys.path.insert(0, p)


def Sound(start, n, channel, rng):
	# n samples of a channel from sample start: noise, and a call-like sweep (60 to 80 kHz, 40 ms) every 0.3 s
	t = (start + np.arange(n)) / RATE
	x = rng.normal(0, 0.01, n)
	phase = t % 0.3
	call = phase < 0.04
	f = 60e3 + 10e3 * channel + 20e3 * phase / 0.04
	x[call] += 0.1 * np.sin(2 * np.pi * f[call] * t[call])
	return x


def Feed(root, prefix, recording, stop, ready, t0, delay_s, jitter_s, fps):
	Paths(root)
	from luc3d_feeds import livefeed, liveresults
	from luc3d_live_pose import live
	from fake_recorder.ringwav import RingWriter
	writers = [livefeed.RingWriter(livefeed.RingName(prefix, c), (H, W), np.uint8, slots=8, frameRate=fps,
		cameraName="Camera{}".format(c), description=json.dumps({"kind": livefeed.CAMERA_KIND,
		"folder": os.path.join(recording, "Camera{}".format(c))})) for c in range(CAMS)]
	rows = live.RowType(CAMS, MICE, NODES, 0)
	pub = liveresults.Publisher(liveresults.RingName(prefix), rows, cameras=["Camera{}".format(c) for c in range(CAMS)],
		rings=[livefeed.RingName(prefix, c) for c in range(CAMS)], edges=[[k, k + 1] for k in range(NODES - 1)],
		animals=MICE, frame_rate=fps)
	audio = os.path.join(recording, "audio")
	os.makedirs(audio, exist_ok=True)
	with open(os.path.join(audio, "avisoft.json"), "w") as f:
		json.dump({"ring": True, "started": time.time(), "stopped": None}, f)
	ring = RingWriter(os.path.join(audio, "ring.wav"), RATE, 2, 1 << 20) # RECORDER's: 1,048,576 frames
	rng = np.random.default_rng(0)
	images = [rng.integers(0, 255, (H, W), np.uint8) for _ in range(4)]
	base = np.arange(NODES, dtype=np.float32)
	start = time.perf_counter()
	t0.value = start # the first sample's moment
	ready.set()
	n, steps, due = 0, 0, start + STEP / RATE + delay_s + rng.uniform(0, jitter_s)
	while not stop.is_set():
		now = time.perf_counter()
		if now >= due:
			x = np.stack([Sound(steps * STEP, STEP, c, rng) for c in range(2)], 1)
			ring.Write(np.round(np.clip(x, -1, 0.9999) * 32767).astype("<i2").tobytes())
			steps += 1
			due = max(due, start + (steps + 1) * STEP / RATE + delay_s + rng.uniform(0, jitter_s))
		if now >= start + n / fps:
			n += 1
			host = time.perf_counter_ns()
			for c, w in enumerate(writers):
				w.Write(images[n % 4], n, host + c)
			row = np.zeros((), rows)
			row["frame"] = n
			row["host_ns"] = host
			row["written_ns"] = time.perf_counter_ns()
			row["found"] = MICE
			row["cam_frame"] = n
			for a in range(MICE):
				row["keypoints"][:, a, :, 0] = 100 + 150 * a + 10 * base + 20 * np.sin(n / 30)
				row["keypoints"][:, a, :, 1] = 200 + 5 * base
			row["peak_vals"] = 0.9
			pub.Write(row)
		time.sleep(0.0005)
	for w in writers:
		w.Close()
	pub.Close()


def Pct(x, q):
	return round(float(np.percentile(x, q)), 2) if len(x) else None


def Strip(shows, t0, offset, start, end):
	# The strip's numbers, from the shown pictures: (when, its right edge in the channel's seconds)
	shows = [(t, e) for t, e in shows if e is not None and start <= t < end]
	if len(shows) < 3:
		return {"shown": len(shows)}
	t = np.array([s[0] for s in shows])
	frames = np.array([s[1] for s in shows]) * RATE + offset # the ring's sample at the right edge
	steps = np.diff(frames) / RATE * 1e3
	grid = np.arange(t[0], t[-1], 0.001)
	k = np.searchsorted(t, grid, side="right") - 1
	delay = (grid - (t0 + frames[k] / RATE)) * 1e3
	return {"shown": len(shows), "shown_per_s": round(len(shows) / (t[-1] - t[0]), 1),
		"step_ms": {"p1": Pct(steps, 1), "p50": Pct(steps, 50), "p99": Pct(steps, 99),
			"sd": round(float(np.std(steps)), 2), "still": int((steps == 0).sum())},
		"every_ms": {"p50": Pct(np.diff(t) * 1e3, 50), "p99": Pct(np.diff(t) * 1e3, 99)},
		"delay_ms": {"p50": Pct(delay, 50), "p99": Pct(delay, 99), "max": round(float(delay.max()), 1)}}


def main(argv=None):
	p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
	p.add_argument("out")
	p.add_argument("--seconds", type=float, default=40)
	p.add_argument("--off", action="store_true", help="The strip off: the cameras' view alone.")
	p.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
		help="The LUC3D-LIVE checkout whose viewer to measure (default: this one).")
	p.add_argument("--delay-ms", type=float, default=16)
	p.add_argument("--jitter-ms", type=float, default=20)
	p.add_argument("--fps", type=float, default=60, help="The cameras' frame rate (60).")
	p.add_argument("--size", default="1800x960", help="The viewer's window, WxH (1800x960).")
	a = p.parse_args(argv)
	root = os.path.abspath(a.repo)
	Paths(root)
	os.environ["QT_QPA_PLATFORM"] = "offscreen"
	from campy import liveaudio
	from luc3d_live import liveview, liveviewqt
	recording = tempfile.mkdtemp(prefix="bench-audio-strip-")
	prefix = "astrip{}".format(os.getpid())
	stop, ready, t0 = mp.Event(), mp.Event(), mp.Value("d", 0.0)
	feed = mp.Process(target=Feed, args=(root, prefix, recording, stop, ready, t0, a.delay_ms / 1e3,
		a.jitter_ms / 1e3, a.fps))
	feed.start()
	ready.wait(30)

	# Each picture of the strip shown, and the sample at its right edge
	sections, shows, drawn = [], [], {}
	made = liveaudio.Section.__init__

	def Made(self, *args, **kw):
		made(self, *args, **kw)
		sections.append(self)
	liveaudio.Section.__init__ = Made
	smooth = hasattr(liveaudio.Section, "Edge") # this change's: the section says the edge of what it gives
	if not smooth: # before it: the picture as last drawn, its right edge the newest sample read
		draw = liveaudio.Section.Draw

		def Draw(self, now):
			draw(self, now)
			first = sorted(self.channels)[0] if self.channels else None
			c = self.channels.get(first)
			drawn[id(self.picture)] = (self.picture, c.samples / c.rate if c else None)
			while len(drawn) > 64:
				drawn.pop(next(iter(drawn)))
		liveaudio.Section.Draw = Draw
	show = liveviewqt.Window.ShowAudio

	def ShowAudio(self):
		before = self.audioShown
		show(self)
		if self.audioShown is not None and self.audioShown is not before:
			edge = sections[-1].Edge() if smooth else drawn.get(id(self.audioShown), (None, None))[1]
			shows.append((time.perf_counter(), edge))
	liveviewqt.Window.ShowAudio = ShowAudio

	summaryPath = a.out + ".summary.json"
	args = liveview.ParseArgs(["--name", prefix, "--cameras", str(CAMS), "--gui", "qt", "--priority", "normal",
		"--seconds", str(a.seconds), "--summary", summaryPath, "--size", a.size, "--bookmarks",
		os.path.join(recording, "b.csv")] + ([] if a.off else ["--audio", "--audio-folder",
		os.path.join(recording, "audio")]))
	began = time.perf_counter()
	try:
		code = liveview.Run(args)
	finally:
		ended = time.perf_counter()
		stop.set()
		feed.join(10)
	summary = json.load(open(summaryPath))
	painted = hasattr(liveviewqt, "AudioView") # its own widget paints the strips (no picture made each show)
	out = {"strip": "off" if a.off else "painted" if painted else "smooth" if smooth else "as drawn", "repo": root,
		"seconds": a.seconds, "fps": a.fps, "size": a.size,
		"results_per_s": round(summary["results_drawn"] / a.seconds, 1)}
	if not a.off and sections:
		s = sections[-1]
		ring = s.lastRing
		first = sorted(s.channels)[0]
		offset = ring.at // ring.fmt["block"] - s.channels[first].samples # the ring's sample of the channel's first
		out.update(Strip(shows, t0.value, offset, began + SETTLE_S, ended),
			audio_ring={"moves": ring.moves, "skipped": ring.skipped, "refused": s.refused})
	out["summary"] = summary
	with open(a.out, "w") as f:
		json.dump(out, f, indent=1)
	print(json.dumps({k: v for k, v in out.items() if k != "summary"}, indent=1))
	for k in ("draw_ms", "audio_look_ms", "audio_show_ms", "audio_paint_ms", "shown_after_frame_ms"):
		if k in summary:
			print(k, summary[k])
	return code


if __name__ == "__main__":
	sys.exit(main())
