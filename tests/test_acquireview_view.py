"""
campy-live-view on a real campy-acquire's cameras (campy/acquireview.py, with campy-live-view in place of campy's
camera window): every camera's feed read, a camera unplugged and plugged back in. Moved from campy's
tests/test_acquireview.py, whose tests of how campy-acquire starts its window stay in campy.
"""

import json, os, re, subprocess, sys, types
import pytest
from campy import acquireview, configurator, manifest
from luc3d_feeds import livefeed
from test_emu import write_clip
from test_acquireview import REPO # campy's tests (tests/conftest.py)


def test_campy_acquire_opens_one_view_that_reads_every_cameras_feed(tmp_path):
	# A real recording: 2 emulated cameras, liveFeed left False, displayFrameRate 5. Its campy-live-view, in Qt's
	# window (on Qt's offscreen platform here) drawn with this environment's OpenCV (headless in the tests), reads
	# both cameras' feeds, which the camera processes made from the environment.
	pytest.importorskip("cv2")
	pytest.importorskip("PyQt5")
	from test_liveviewqt import OFFSCREEN, QtStarts
	if not QtStarts():
		pytest.skip("Qt's offscreen platform does not start here")
	names = ["Camera0", "Camera1"]
	for camera in names:
		(tmp_path / camera).mkdir()
		write_clip(str(tmp_path / camera / "clip.mp4"), frames=7)
	feed = "cv{}".format(os.getpid() % 100000)
	config = tmp_path / "config.yaml"
	config.write_text("\n".join([
		"numCams: 2", 'cameraMake: "emu"', 'videoFolder: "{}"'.format(tmp_path.as_posix()), 'videoFilename: "emuclip.mp4"',
		"frameRate: 20", "recTimeInSec: 4", "chunkLengthInSec: 1", "displayFrameRate: 5",
		'pixelFormatInput: "gray"', 'pixelFormatOutput: "yuv420p"', "gpuID: -1", 'codec: "h264"',
		'preflight: "off"', 'liveFeedName: "{}"'.format(feed), ""]))
	env = dict(OFFSCREEN, PYTHONPATH=REPO, PYTHONUNBUFFERED="1")
	for key in (manifest.LAUNCHER_ENV, livefeed.FEED_ENV, "IMAGEIO_FFMPEG_EXE"):
		env.pop(key, None)
	code = ("import sys; sys.argv = ['campy-acquire', sys.argv[1]]\n"
		"from campy import acquireview\n"
		# campy-acquire's window is campy's camera window; these tests put campy-live-view in its place
		"acquireview.VIEW_MODULE, acquireview.VIEW_NAME, acquireview.LOG = 'luc3d_live.liveview', "
		"'campy-live-view window', 'campy-live-view.log'\n"
		"args = acquireview.Args\n"
		"acquireview.Args = lambda p: args(p) + ['--gui', 'qt', '--priority', 'normal']\n"
		"from campy.campy import Main; Main()")
	proc = subprocess.run([sys.executable, "-c", code, str(config)], cwd=str(tmp_path), env=env,
		capture_output=True, text=True, timeout=120)
	out = proc.stdout
	assert proc.returncode == 0, out + proc.stderr
	session, = [d for d in tmp_path.iterdir() if re.fullmatch(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", d.name)]
	assert "All 2 cameras in one campy-live-view window, at 5 fps" in out, out
	for camera in names:
		assert re.search(r"{}: live feed in shared memory {}-\d".format(camera, feed), out), out
	log = (session / "campy-live-view.log").read_text()
	assert re.search(r"Live feed: Camera0 64x48, Camera1 64x48", log), log
	assert "No Qt here" not in log and "Cannot open a window" not in log, log
	assert "window stopped" not in out


# campy-live-view as campy-acquire starts it, but closing its window 25 drawn views after it said that a camera is lost,
# and then ending the recording (stopFile: "stop" beside this script)
CLOSES_AFTER_THE_LOSS = """
import os
from campy import stopfile
from luc3d_live import liveview, liveviewqt
step, drawn = liveviewqt.Window.Step, []
def Step(self):
	step(self)
	if self.viewer.lost:
		drawn.append(self.viewer.raw)
		if drawn[-1] >= drawn[0] + 25:
			self.close()
liveviewqt.Window.Step = Step
try:
	liveview.Main()
finally:
	stopfile.Write(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stop"))
"""


def test_a_camera_unplugged_mid_recording_leaves_the_others_in_the_view(tmp_path):
	# A real recording of 3 emulated cameras, camera 1 unplugged at its 60th frame (3 s in: CAMPY_EMU_FAULTS lost).
	# campy records on with cameras 0 and 2, and so does the view: it says camera 1 is lost, and goes on drawing
	# the others' frames (it used to call one camera's feed ending the recording's end, and drew nothing more).
	# The view closes itself once it has drawn 25 views more after saying so (CLOSES_AFTER_THE_LOSS), writes its
	# --summary, and ends the recording: about 8 s in, of 30, so a slow start or slow drawing on a busy computer has 22 s
	# to spare. (It used to close 5 s after it opened: on 27 December 2026, before the first frame had come.) A view that
	# draws no more after the loss never gets there: campy ends it with the recording, and there is no summary
	pytest.importorskip("cv2")
	pytest.importorskip("PyQt5")
	from test_liveviewqt import OFFSCREEN, QtStarts
	if not QtStarts():
		pytest.skip("Qt's offscreen platform does not start here")
	names = ["Camera0", "Camera1", "Camera2"]
	for camera in names:
		(tmp_path / camera).mkdir()
		write_clip(str(tmp_path / camera / "clip.mp4"), frames=7)
	feed = "cu{}".format(os.getpid() % 100000)
	config = tmp_path / "config.yaml"
	config.write_text("\n".join([
		"numCams: 3", 'cameraMake: "emu"', 'videoFolder: "{}"'.format(tmp_path.as_posix()), 'videoFilename: "emuclip.mp4"',
		"frameRate: 20", "recTimeInSec: 30", "chunkLengthInSec: 1", "displayFrameRate: 10",
		'pixelFormatInput: "gray"', 'pixelFormatOutput: "yuv420p"', "gpuID: -1", 'codec: "h264"',
		'preflight: "off"', 'liveFeedName: "{}"'.format(feed), "cameraReconnect: False",
		'stopFile: "{}"'.format((tmp_path / "stop").as_posix()), ""]))
	# (cameraReconnect False: its feed ends, as a camera campy can't open again does; the test below has it back)
	summary = tmp_path / "view_summary.json"
	env = dict(OFFSCREEN, PYTHONPATH=REPO, PYTHONUNBUFFERED="1", CAMPY_EMU_FAULTS="1:lost@60")
	for key in (manifest.LAUNCHER_ENV, livefeed.FEED_ENV, "IMAGEIO_FFMPEG_EXE"):
		env.pop(key, None)
	view = tmp_path / "view.py"
	view.write_text(CLOSES_AFTER_THE_LOSS)
	code = ("import sys; view, summary = sys.argv[2:]; sys.argv = ['campy-acquire', sys.argv[1]]\n"
		"from campy import acquireview, children\n"
		# campy-acquire's window is campy's camera window; these tests put campy-live-view in its place
		"acquireview.VIEW_MODULE, acquireview.VIEW_NAME, acquireview.LOG = 'luc3d_live.liveview', "
		"'campy-live-view window', 'campy-live-view.log'\n"
		"args, start = acquireview.Args, acquireview.View.Start\n"
		"acquireview.Args = lambda p: args(p) + ['--gui', 'qt', '--priority', 'normal', '--summary', summary]\n"
		"def Popen(command, **options):\n"
		"	assert command[1:3] == ['-m', 'luc3d_live.liveview'], command\n"
		"	return children.Child([command[0], view] + command[3:], **options)\n"
		"acquireview.View.Start = lambda self: start(self, popen=Popen)\n"
		"from campy.campy import Main; Main()")
	proc = subprocess.run([sys.executable, "-c", code, str(config), str(view), str(summary)], cwd=str(tmp_path), env=env,
		capture_output=True, text=True, timeout=120)
	out = proc.stdout + proc.stderr
	session, = [d for d in tmp_path.iterdir() if re.fullmatch(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", d.name)]
	assert re.search(r"Camera1: the camera is gone, after frame \d+", out), out
	log = (session / "campy-live-view.log").read_text()
	lost = re.search(r"Camera1's feed ended at its frame \d+ while the other cameras record on", log)
	assert lost, log
	assert "The recording ended." not in log, log # not taken for the recording's end
	assert summary.exists(), log # it drew its 25 views after the loss, and closed itself
	assert json.loads(summary.read_text())["frames_alone"] >= 25, log


def test_a_camera_plugged_back_in_comes_back_into_the_view(tmp_path):
	# 3 emulated cameras, camera 1 unplugged at its 20th frame (1 s in) and plugged back in 2 s later
	# (cameraReconnect, the default): the view says it is lost while campy waits for it, then shows it again
	pytest.importorskip("cv2")
	pytest.importorskip("PyQt5")
	from test_liveviewqt import OFFSCREEN, QtStarts
	if not QtStarts():
		pytest.skip("Qt's offscreen platform does not start here")
	names = ["Camera0", "Camera1", "Camera2"]
	for camera in names:
		(tmp_path / camera).mkdir()
		write_clip(str(tmp_path / camera / "clip.mp4"), frames=7)
	feed = "cr{}".format(os.getpid() % 100000)
	config = tmp_path / "config.yaml"
	config.write_text("\n".join([
		"numCams: 3", 'cameraMake: "emu"', 'videoFolder: "{}"'.format(tmp_path.as_posix()), 'videoFilename: "emuclip.mp4"',
		"frameRate: 20", "recTimeInSec: 7", "chunkLengthInSec: 1", "displayFrameRate: 10",
		'pixelFormatInput: "gray"', 'pixelFormatOutput: "yuv420p"', "gpuID: -1", 'codec: "h264"',
		'preflight: "off"', 'liveFeedName: "{}"'.format(feed), ""]))
	env = dict(OFFSCREEN, PYTHONPATH=REPO, PYTHONUNBUFFERED="1", CAMPY_EMU_FAULTS="1:lost@20+2")
	for key in (manifest.LAUNCHER_ENV, livefeed.FEED_ENV, "IMAGEIO_FFMPEG_EXE"):
		env.pop(key, None)
	code = ("import sys; sys.argv = ['campy-acquire', sys.argv[1]]\n"
		"from campy import acquireview\n"
		# campy-acquire's window is campy's camera window; these tests put campy-live-view in its place
		"acquireview.VIEW_MODULE, acquireview.VIEW_NAME, acquireview.LOG = 'luc3d_live.liveview', "
		"'campy-live-view window', 'campy-live-view.log'\n"
		"args = acquireview.Args\n"
		"acquireview.Args = lambda p: args(p) + ['--gui', 'qt', '--priority', 'normal']\n"
		"from campy.campy import Main; Main()")
	proc = subprocess.run([sys.executable, "-c", code, str(config)], cwd=str(tmp_path), env=env,
		capture_output=True, text=True, timeout=120)
	out = proc.stdout + proc.stderr
	assert proc.returncode == 0, out
	assert re.search(r"Camera1: back, plugged in again after \d+\.\d s", out), out
	session, = [d for d in tmp_path.iterdir() if re.fullmatch(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", d.name)]
	log = (session / "campy-live-view.log").read_text()
	lost = re.search(r"Camera1's feed stopped at its frame \d+ while the other cameras record on \(unplugged: campy "
		r"waits for it to be plugged back in\)", log)
	back = re.search(r"Camera1 is back: its frames are shown again, from frame \d+", log)
	assert lost and back and lost.start() < back.start(), log
	assert "The recording ended." not in log[:back.start()], log
