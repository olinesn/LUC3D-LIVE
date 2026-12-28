"""
campy-watch (luc3d_live/livewatch.py): campy-live-view's checks (livehealth),
sent once they last. A camera a frame behind, for 10 s: critical; lost or
late frames for 30 s: a warning; tracking with too few animals for most of
3 minutes; campy-live stopping while the cameras record. And end to end:
emulated cameras with the live feed, one of them falling half a second
behind, and campy-watch's Slack message about it.
"""

import json
import os
import re
import subprocess
import sys
import types

import pytest

from luc3d_live import livewatch
from campy import notify

from test_emu import write_clip
from test_notify import Service
from test_watch import Capture, Clock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def Cameras(*problems):
	# A livehealth.Rig whose Status says these problems: [(camera, tag, sentence)]
	names = sorted({p[0] for p in problems} | {"Camera0"})
	cams = [types.SimpleNamespace(name=n, problems=[(t, s) for c, t, s in problems if c == n]) for n in names]
	return types.SimpleNamespace(Status=lambda: types.SimpleNamespace(cameras=cams))


def Make():
	clock = Clock()
	channel = Capture()
	n = notify.Notifier("Test rig", channels=[channel], clock=clock, background=False, say=lambda t: None)
	said = []
	w = livewatch.LiveWatch(n, clock=clock, say=said.append)
	return w, clock, channel, said


def Texts(channel):
	return [t.split("*Test rig*: ", 1)[1] for t in channel.texts]


def Run(w, clock, seconds):
	end = clock.now + seconds
	while clock.now < end:
		clock.now += 1
		w.Check()


def test_kinds():
	assert [livewatch.Kind(t) for t in ("NO FRAMES", "24.8 FPS", "1 FRAME BEHIND", "2 FRAMES AHEAD", "LOST 3",
		"GAP 2", "LATE 7")] == ["noframes", "slow", "offset", "offset", "lost", "gaps", "late"]


def test_a_camera_a_frame_behind(monkeypatch):
	w, clock, channel, said = Make()
	behind = "Camera1: 1 frame behind the other cameras (+33 ms for the same frame number): campy-live pairs its " \
		"frames by host time instead (it says so on its console), and campy-align puts each frame on its trigger pulse."
	w.rig = Cameras(("Camera1", "1 FRAME BEHIND", behind))
	Run(w, clock, livewatch.OFFSET_HOLD_S - 1)
	assert channel.texts == [] # not yet: a moment's offset is no alert
	Run(w, clock, 2)
	# A warning: campy-live re-pairs its sets by host time (it was critical, "stop and start again", before)
	assert Texts(channel) == [behind] and channel.texts[0].startswith(":large_orange_circle:")
	w.rig = Cameras()
	Run(w, clock, 1)
	assert Texts(channel)[-1].endswith(": Camera1: in step with the other cameras again")


def test_lost_frames_and_no_frames(monkeypatch):
	w, clock, channel, said = Make()
	w.rig = Cameras(("Camera2", "LOST 4", "Camera2: the camera lost 4 frames in the last 10 s (its timestamps "
		"skipped them)"), ("Camera0", "NO FRAMES", "Camera0: no frame for 3.0 s"))
	Run(w, clock, livewatch.COUNTS_HOLD_S + 1)
	assert Texts(channel) == ["Camera2: the camera lost 4 frames in the last 10 s (its timestamps skipped them)"]
	assert channel.texts[0].startswith(":large_orange_circle:") # NO FRAMES: campy-acquire's watch says it


def test_a_problem_that_does_not_last(monkeypatch):
	w, clock, channel, said = Make()
	late = ("Camera1", "LATE 2", "Camera1: 2 frames here a frame late or more in the last 10 s")
	for _ in range(5):
		w.rig = Cameras(late)
		Run(w, clock, 10)
		w.rig = Cameras()
		Run(w, clock, 2)
	assert channel.texts == []


def test_tracking_collapse(monkeypatch):
	w, clock, channel, said = Make()
	bad = ["Good 3D for 3 of 5 animals: #1 not found in 3D, #4 error 41 px"]
	state = {"alerts": []}
	w.tracking = types.SimpleNamespace(Alerts=lambda: state["alerts"])
	Run(w, clock, 60)
	state["alerts"] = bad
	Run(w, clock, livewatch.COLLAPSE_S * 0.7)
	assert channel.texts == [] # 70 % of 3 minutes, not yet of the whole 3 minutes
	Run(w, clock, livewatch.COLLAPSE_S * 0.3)
	assert Texts(channel) == ["Tracking: good 3D for too few animals 70% of the last 3 min. Now: Good 3D for 3 of 5 "
		"animals: #1 not found in 3D, #4 error 41 px"]
	state["alerts"] = []
	Run(w, clock, livewatch.COLLAPSE_S * 0.7)
	assert Texts(channel)[-1].startswith("resolved, after ") and "good 3D for every animal again" in Texts(channel)[-1]


def test_campy_live_stops(monkeypatch):
	w, clock, channel, said = Make()
	frame = [0]
	for _ in range(40):
		clock.now += 1
		frame[0] += 30
		w.Frames(frame[0], clock.now)
		w.Rows(frame[0] if clock.now < 5010 else 300, clock.now) # campy-live's rows stop at 10 s
		w.Check()
	assert Texts(channel) == ["campy-live has made no result for 30 s, while the cameras record: it has stopped or "
		"hangs"]
	assert channel.texts[0].startswith(":red_circle:")
	clock.now += 1
	w.Rows(400, clock.now)
	w.Check()
	assert Texts(channel)[-1].endswith(": campy-live: results again")


def test_a_camera_that_stops_is_not_a_hung_campy_live(monkeypatch):
	# A campy-live from before November 2026 waits for a frame from each camera: one unplugged stops its sets.
	# campy-acquire says that one, not campy-watch. (campy-live now leaves that camera out after a second.)
	w, clock, channel, said = Make()
	frames = [0, 0]
	for _ in range(60):
		clock.now += 1
		frames[0] += 30
		if clock.now < 5010:
			frames[1] += 30 # Camera1 unplugged at 10 s
		w.Frames(list(frames), clock.now)
		w.Rows(min(frames), clock.now)
		w.Check()
	assert channel.texts == []


def test_campy_live_ends_when_the_recording_ends(monkeypatch):
	w, clock, channel, said = Make()
	w.Frames(100, clock.now)
	w.Rows(100, clock.now)
	w.resultsEnded = True # both stop together: no alert
	Run(w, clock, livewatch.STALL_S)
	assert channel.texts == []


def test_campy_live_started_again_resolves_its_end(monkeypatch):
	# campy-session starts a campy-live that died again (live.restart). Its "campy-live has ended" warning was resolved
	# only once the cameras stopped, so it was reminded every 30 min for the rest of the recording, while the new
	# campy-live tracked
	w, clock, channel, said = Make()
	frame = rows = 0
	w.Rows(0, clock.now)
	t0 = clock.now
	while clock.now - t0 < 2 * 3600:
		t = clock.now - t0
		frame += 30
		w.Frames([frame, frame], clock.now)
		if 60 <= t < 80:
			w.resultsEnded = True # its results ended: campy-live died
		elif 80 <= t < 81:
			w.resultsEnded, rows = False, 0 # the new campy-live's results (campy-watch's Run does both)
			w.Rows(0, clock.now)
		else:
			rows += 30
			w.Rows(rows, clock.now)
		w.Check(clock.now)
		clock.now += 1
	assert Texts(channel) == ["campy-live has ended, while the cameras still record",
		"resolved, after 15 s: campy-live: results again (campy-live was started again)"]
	assert w.notifier.Open() == []


# ---------------------------------------------------------------------- end to end

QUICK = """
from luc3d_live import livewatch
livewatch.OFFSET_HOLD_S = 1.0
"""


@pytest.fixture
def service():
	s = Service()
	yield s
	s.server.shutdown()


def test_campy_watch_says_a_camera_fell_behind(tmp_path, service):
	names = ["Camera0", "Camera1", "Camera2"]
	for name in names:
		(tmp_path / name).mkdir()
		write_clip(str(tmp_path / name / "clip.mp4"), frames=10)
	feed = "campy-test-watch-{}".format(os.getpid())
	(tmp_path / "config.yaml").write_text("\n".join([
		"numCams: 3", 'cameraMake: "emu"', 'videoFolder: "{}"'.format(tmp_path.as_posix()),
		'videoFilename: "emuclip.mp4"', "frameRate: 30", "recTimeInSec: 10", "chunkLengthInSec: 100",
		"displayFrameRate: 0", 'pixelFormatInput: "gray"', 'pixelFormatOutput: "yuv420p"', "gpuID: -1",
		'codec: "h264"', 'preflight: "off"', "liveFeed: True", 'liveFeedName: "{}"'.format(feed), "alerts: False", ""]))
	alerts = tmp_path / "alerts.json"
	alerts.write_text(json.dumps({"rig": "Test rig", "slack": {"token": "xoxb-test", "user": "U1",
		"api": service.url + "/api/"}}))
	env = dict(os.environ, PYTHONPATH=REPO, PYTHONUNBUFFERED="1", CAMPY_ALERTS_FILE=str(alerts),
		CAMPY_EMU_FAULTS="1:stall@60+0.5") # Camera1 half a second late from frame 60 on: 15 frames behind
	env.pop("IMAGEIO_FFMPEG_EXE", None)
	acquire = "import sys; sys.argv = ['campy-acquire', sys.argv[1]]; from campy.campy import Main; Main()"
	watcher = subprocess.Popen([sys.executable, "-c", QUICK + "import sys\nsys.exit(livewatch.Main(sys.argv[1:]))",
		"--name", feed, "--cameras", "3"], cwd=str(tmp_path), env=env, stdout=subprocess.PIPE,
		stderr=subprocess.STDOUT, text=True)
	try:
		recording = subprocess.run([sys.executable, "-c", acquire, str(tmp_path / "config.yaml")], cwd=str(tmp_path),
			env=env, capture_output=True, text=True, timeout=120)
		assert recording.returncode == 0, recording.stdout + recording.stderr
		out, _ = watcher.communicate(timeout=30)
	finally:
		if watcher.poll() is None:
			watcher.kill()
	assert "campy-watch: watching Camera0, Camera1, Camera2." in out and "campy-watch: the recording ended." in out, out
	texts = [t.split("*Test rig*: ", 1)[1] for t in service.Texts()]
	behind = [t for t in texts if t.startswith("Camera1: ") and " behind the other cameras" in t]
	assert behind, (texts, out)
	# About 15 frames (0.5 s), or a few less: the offset is a mean over the last 2 s, and the alert can go out
	# before all of them are from after the pause. Or a few more on a busy computer, up to 600 ms: 18 frames at
	# 30 fps (590 ms, 18 frames, once on a CI runner running other tests beside this one)
	m = re.match(r"Camera1: (\d+) frames behind the other cameras \(\+(\d+) ms for the same frame number\)", behind[0])
	assert m and 8 <= int(m.group(1)) <= 18 and 250 <= int(m.group(2)) <= 600, behind[0]
	assert service.Texts()[0].startswith(":large_orange_circle:") # a warning: campy-live re-pairs by host time
	assert watcher.returncode == 0
	# Its own log, beside campy-acquire's alerts.log
	(session,) = [d for d in tmp_path.iterdir() if re.fullmatch(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", d.name)]
	lines = [json.loads(line) for line in (session / "alerts-live.log").read_text().splitlines()]
	assert any(l["key"] == "live/Camera1/offset" and l["state"] == "open" for l in lines), lines
	assert (session / "alerts.log").exists()


def test_a_camera_unplugged_is_not_the_recordings_end(monkeypatch):
	# One camera's feed ends (unplugged) while the others record on: campy-watch used to say "the recording ended"
	# and stop watching every camera. Now it watches the others on, until every feed has ended
	import threading, time
	import numpy as np
	from luc3d_feeds import livefeed
	from test_livefeed import name
	monkeypatch.setattr(livewatch, "LOST_AFTER_S", 0.0)
	monkeypatch.setattr(livewatch, "ATTACH_S", 0.0)
	prefix = name()
	writers = [livefeed.RingWriter(livefeed.RingName(prefix, c), (8, 8), np.uint8, frameRate=100.0,
		cameraName="Camera{}".format(c)) for c in range(3)]
	said = []
	n = notify.Notifier("Test rig", channels=[Capture()], background=False, say=lambda t: None)
	args = types.SimpleNamespace(name=prefix, cameras=3, rings="", stop_file=None, launcher_pid=0, bad_px=20.0,
		source="campy-watch")
	thread = threading.Thread(target=livewatch.Run, args=(args, n, said.append), daemon=True)
	try:
		for w in writers:
			w.Write(np.zeros((8, 8), np.uint8), 1, 1000)
		thread.start()
		deadline = time.monotonic() + 10
		while not any(t.startswith("campy-watch: watching") for t in said) and time.monotonic() < deadline:
			time.sleep(0.01)
		writers[1].Close()
		k = 2
		while not any("Camera1's feed ended" in t for t in said) and time.monotonic() < deadline:
			for c in (0, 2):
				writers[c].Write(np.zeros((8, 8), np.uint8), k, 1000 * k)
			k += 1
			time.sleep(0.01)
		assert thread.is_alive() and "campy-watch: the recording ended." not in said, said
		assert any(t == "campy-watch: Camera1's feed ended while the other cameras record on (camera lost): watching "
			"the others." for t in said), said
	finally:
		for w in writers:
			w.Close()
		thread.join(10)
	assert not thread.is_alive() and "campy-watch: the recording ended." in said, said # every feed ended: now it ends


@pytest.fixture
def python_ctrl_c():
	# Python's own Ctrl-C handler, as in campy-watch started from a console, whatever the test runner's process has
	import signal
	previous = signal.signal(signal.SIGINT, signal.default_int_handler)
	yield
	signal.signal(signal.SIGINT, previous)


def test_ctrl_c_is_only_marked_and_stops_campy_watch_as_before(monkeypatch, python_ctrl_c):
	# Ctrl-C while campy-watch waits for the feed: its own handler marks the press, raising nothing, and its loop
	# stops as Ctrl-C did ("stopped (Ctrl-C)."), its handler put back. Python's own KeyboardInterrupt, raised
	# wherever the main thread was, could escape the loop's except on Python 3.13+, at a jump back that no handler
	# covers (campy/ctrlc.py)
	import signal
	returned = []

	def Attach(names): # no feed yet; Ctrl-C comes here
		signal.raise_signal(signal.SIGINT)
		returned.append(True) # not raised
	monkeypatch.setattr(livewatch, "Attach", Attach)
	said = []
	n = notify.Notifier("Test rig", channels=[Capture()], background=False, say=lambda t: None)
	args = types.SimpleNamespace(name="cc-none", cameras=1, rings="", stop_file=None, launcher_pid=0, bad_px=20.0,
		source="campy-watch")
	assert livewatch.Run(args, n, said.append) == 0
	assert returned == [True] and said[-1] == "campy-watch: stopped (Ctrl-C).", said
	assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


@pytest.mark.skipif(sys.platform == "win32", reason="Ctrl-C to the process from another thread, as on Linux and macOS")
def test_ctrl_c_at_any_instruction_of_campy_watch_stops_it(monkeypatch, python_ctrl_c):
	# campy-watch watching three cameras' feeds, its loop not sleeping (so Ctrl-C comes while it runs its own
	# instructions), Ctrl-C from another thread at a random moment: it stops as Ctrl-C does, every time. With Python's
	# own handler, on Python 3.13.9, some ended with a KeyboardInterrupt past its except and finally (campy/ctrlc.py)
	import os, random, signal, threading, time
	import numpy as np
	from luc3d_feeds import livefeed
	from test_livefeed import name

	class Spin: # campy-watch's time, its waits taking no time
		sleep = staticmethod(lambda seconds: None)

		def __getattr__(self, attr):
			return getattr(time, attr)
	monkeypatch.setattr(livewatch, "time", Spin())

	def ctrl_c(said, wait, done):
		deadline = time.monotonic() + 10
		while not any(t.startswith("campy-watch: watching") for t in said) and time.monotonic() < deadline:
			time.sleep(0.005)
		time.sleep(wait)
		os.kill(os.getpid(), signal.SIGINT)
		while not done.wait(3.0): # lost: a second one, which fails the test below
			lost.append(True)
			os.kill(os.getpid(), signal.SIGINT)
	lost = []
	for trial in range(5):
		prefix = name()
		writers = [livefeed.RingWriter(livefeed.RingName(prefix, c), (8, 8), np.uint8, frameRate=100.0,
			cameraName="Camera{}".format(c)) for c in range(3)]
		said, done = [], threading.Event()
		n = notify.Notifier("Test rig", channels=[Capture()], background=False, say=lambda t: None)
		args = types.SimpleNamespace(name=prefix, cameras=3, rings="", stop_file=None, launcher_pid=0, bad_px=20.0,
			source="campy-watch")
		try:
			for w in writers:
				w.Write(np.zeros((8, 8), np.uint8), 1, 1000)
			threading.Thread(target=ctrl_c, args=(said, random.uniform(0.02, 0.2), done), daemon=True).start()
			try:
				code = livewatch.Run(args, n, said.append)
			except KeyboardInterrupt: # not out of the test: it would end pytest
				pytest.fail("Ctrl-C ended campy-watch with a traceback (trial {})".format(trial))
		finally:
			done.set()
			for w in writers:
				w.Close()
		assert code == 0 and said[-1] == "campy-watch: stopped (Ctrl-C).", said[-3:]
		assert any(t.startswith("campy-watch: watching") for t in said), said
		assert not lost, "a Ctrl-C was lost (trial {})".format(trial)
		assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_a_triggered_camera_that_is_slow_is_campy_acquires_to_say(monkeypatch):
	# campy-acquire's recording watch compares the triggered cameras itself: a second alert would say the same thing. A
	# camera that isn't triggered is said here, as before
	w, clock, channel, said = Make()
	w.triggered = {"Camera0", "Camera1"}
	w.rig = Cameras(("Camera1", "27.1 FPS", "Camera1: 27.1 frames/s, behind the fastest camera's 40.0"),
		("Camera2", "20.0 FPS", "Camera2: 20.0 frames/s, behind the fastest camera's 40.0"))
	Run(w, clock, livewatch.COUNTS_HOLD_S + 2)
	assert Texts(channel) == ["Camera2: 20.0 frames/s, behind the fastest camera's 40.0"]


# Found missing by mutation testing (27 December 2026)

def test_a_triggered_cameras_other_problems_are_still_said(monkeypatch):
	w, clock, channel, said = Make()
	w.triggered = {"Camera0", "Camera1"}
	lost = "Camera1: the camera lost 4 frames in the last 10 s (its timestamps skipped them)"
	w.rig = Cameras(("Camera1", "LOST 4", lost), ("Camera1", "27.1 FPS", "Camera1: 27.1 frames/s, behind"))
	Run(w, clock, livewatch.COUNTS_HOLD_S + 2)
	assert Texts(channel) == [lost]


@pytest.mark.parametrize("triggered", [1, 2])
def test_who_says_a_triggered_camera_is_slow(monkeypatch, triggered):
	# From the feeds themselves, as campy-watch attaches to them: with one triggered camera beside free-running ones,
	# campy-acquire has none to compare it with, so campy-watch still says it
	import numpy as np
	from luc3d_feeds import livefeed
	from test_livefeed import name
	monkeypatch.setattr(livewatch, "ATTACH_S", 0.0)
	made = []

	class Kept(livewatch.LiveWatch):
		def __init__(self, *args, **kwargs):
			super().__init__(*args, **kwargs)
			made.append(self)
	monkeypatch.setattr(livewatch, "LiveWatch", Kept)
	prefix, clock, channel = name(), Clock(), Capture()
	writers = []
	for c in range(3):
		feed = livefeed.Feed(dict(liveFeed=True, cameraName="Camera{}".format(c), n_cam=c, liveFeedName=prefix,
			cameraMake="flir", cameraTrigger="Line3" if c < triggered else "None"))
		writers.append(livefeed.RingWriter(livefeed.RingName(prefix, c), (8, 8), np.uint8, frameRate=40.0,
			cameraName="Camera{}".format(c), description=feed.Description()))
		writers[-1].Write(np.zeros((8, 8), np.uint8), 1, 1000)

	def Say(text):
		if text.startswith("campy-watch: watching"):
			for w in writers:
				w.Close() # the recording ends: Run returns
	try:
		livewatch.Run(types.SimpleNamespace(name=prefix, cameras=3, rings="", stop_file=None, launcher_pid=0, bad_px=20.0,
			source="campy-watch"), notify.Notifier("Test rig", channels=[channel], clock=clock, background=False,
			say=lambda t: None), Say)
	finally:
		for w in writers:
			w.Close()
	(w,) = made
	slow = "Camera0: 27.1 frames/s, behind the fastest camera's 40.0"
	w.rig = Cameras(("Camera0", "27.1 FPS", slow))
	for t in range(int(livewatch.COUNTS_HOLD_S) + 2):
		clock.now += 1
		w.Check(clock.now)
	assert Texts(channel) == ([slow] if triggered == 1 else [])
