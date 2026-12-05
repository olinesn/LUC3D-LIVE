"""
Cameras of different sizes in one recording (a 1920x1200 camera beside
1280x1024 ones): campy-live fits each camera's frame on its own into one
shared frame for the model (campy/live.py: CameraFit) and puts its keypoints
back on its own pixels; campy-session gives campy-live each camera's size
(--frame-shape), and the panel's model checks say each camera's scale.
No torch needed here (tests/test_live_mixed_sizes_torch.py runs the models).
"""

import os
import re
import subprocess
import sys

import numpy as np
import pytest

from campy import livemodels, session
from luc3d_live_pose import live
from test_emu import write_clip
from test_livemodels import live_config, model # noqa: F401
from test_session import home, write_config # noqa: F401 (home: a fixture)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RIG = [(1024, 1280, 1)] * 3 + [(1200, 1920, 1)] # (height, width, channels): three cameras and a larger one


# ------------------------------------------------------------------ the fit

def test_the_models_frame_size_fits_each_camera_as_sleap_nn_does():
	# --camera-fit model (the default), a model trained at 1024x1280: the larger camera shrunk to 2/3 (its 1200
	# rows to 800), the others as they are, all in the model's own 1024x1280 frame (its sizematcher then idle)
	fit = live.CameraFit(RIG, (1024, 1280))
	assert fit.Needed() and fit.Shape() == (1024, 1280, 1) and fit.keepsSizematcher
	assert fit.scales == [1.0, 1.0, 1.0, pytest.approx(2 / 3)]
	assert fit.fitted == [(1024, 1280)] * 3 + [(800, 1280)] # int(round(side * scale)), as sleap-nn rounds
	assert fit.Resized() == [(3, pytest.approx(2 / 3))]
	text = fit.Describe(["A", "B", "C", "Wide"])
	assert "Wide 1920x1200 at 0.667 (1280x800), each into a 1280x1024 frame" in text
	# said plainly: the resized camera's animals are smaller than in its own frames
	assert "Warning: Wide's animals are 0.667 times their size in its own frames" in text
	assert "--camera-fit pixels" in text


def test_pixels_keeps_every_camera_at_its_own_pixels():
	# --camera-fit pixels: no camera resized; the shared frame the largest camera's, the model's own frame size
	# left out (it would shrink the whole shared frame)
	fit = live.CameraFit(RIG, (1024, 1280), "pixels")
	assert fit.scales == [1.0] * 4 and fit.Shape() == (1200, 1920, 1) and not fit.keepsSizematcher
	assert "left out" in fit.Describe() and "Warning" not in fit.Describe()
	# A model with no frame size of its own: the same, without anything left out
	fit = live.CameraFit(RIG, None)
	assert fit.scales == [1.0] * 4 and fit.Shape() == (1200, 1920, 1) and fit.keepsSizematcher
	assert "left out" not in fit.Describe()
	# Every camera fits in the model's frame: that frame, its sizematcher idle
	fit = live.CameraFit([(480, 640, 1), (512, 640, 1)], (1024, 1280), "pixels")
	assert fit.Shape() == (1024, 1280, 1) and fit.keepsSizematcher


def test_camera_scale_sets_each_cameras_scale():
	# --camera-scale: over --camera-fit, one per camera or one for all; no warning (it was asked for)
	fit = live.CameraFit(RIG, (1024, 1280), "model", [1, 1, 1, 0.5])
	assert fit.scales == [1, 1, 1, 0.5] and fit.fitted[3] == (600, 960) and fit.Shape() == (1024, 1280, 1)
	assert "--camera-scale" in fit.Describe() and "Warning" not in fit.Describe()
	# the same size for every camera, but a scale asked for: fitted too
	fit = live.CameraFit([(1024, 1280, 1)] * 2, None, "model", [0.5])
	assert fit.Needed() and fit.Shape() == (512, 640, 1)
	with pytest.raises(SystemExit, match="one per camera"):
		live.CameraFit(RIG, None, "model", [1, 1])
	with pytest.raises(SystemExit, match="above 0"):
		live.CameraFit(RIG, None, "model", [1, 1, 0, 1])


def test_cameras_of_one_size_go_to_the_model_as_they_always_have():
	# No fit: the model's own sizematcher fits the whole set, as before (a uniform rig is unchanged)
	fit = live.CameraFit([(1024, 1280, 1)] * 3, (1360, 1680))
	assert not fit.Needed() and fit.Shape() == (1024, 1280, 1) and fit.Describe() is None
	result = {"centroids": np.ones((3, 2, 2))}
	assert fit.Back(result) is result and (result["centroids"] == 1).all()


def test_grey_and_colour_cameras_are_refused_with_a_reason():
	with pytest.raises(SystemExit, match="grey and colour"):
		live.CameraFit([(1024, 1280, 1), (1200, 1920, 3)])


def test_keypoints_go_back_on_each_cameras_own_pixels():
	# Camera 0 at 1 into a 100 x 200 frame, camera 1 (50 x 80) at 1 (padded), camera 2 (200 x 400) at 0.5
	fit = live.CameraFit([(100, 200, 1), (50, 80, 1), (200, 400, 1)], None, "model", [1, 1, 0.5])
	assert fit.canvas == (100, 200) and fit.fitted == [(100, 200), (50, 80), (100, 200)]
	B, K, n = 3, 2, 2
	cent = np.array([[[10, 20], [150, 90]], [[30, 40], [120, 10]], [[60, 70], [np.nan, np.nan]]], np.float32)
	kp = np.zeros((B, K, n, 2), np.float32)
	kp[:, :, 0] = cent
	kp[:, :, 1] = cent + 5
	kp[1, 0, 1] = [83, 40] # camera 1's first animal: a keypoint past its frame's right edge (80), kept
	vals = np.ones((B, K), np.float32)
	peaks = np.ones((B, K, n), np.float32)
	found = np.array([[True, True], [True, True], [True, False]])
	r = fit.Back(dict(centroids=cent.copy(), keypoints=kp.copy(), centroid_vals=vals.copy(), peak_vals=peaks.copy(),
		found_mask=found.copy()))
	# camera 0: as it was
	assert np.array_equal(r["centroids"][0], cent[0]) and np.array_equal(r["keypoints"][0], kp[0])
	# camera 1: its second animal's centroid (120, 10) is in the padding: dropped whole; the first keeps its
	# centroid, and its keypoint past the edge (sleap-nn keeps those in a frame of its own size too)
	assert np.array_equal(r["centroids"][1, 0], [30, 40]) and np.isnan(r["centroids"][1, 1]).all()
	assert np.isnan(r["keypoints"][1, 1]).all() and np.isnan(r["peak_vals"][1, 1]).all()
	assert not r["found_mask"][1, 1] and np.isnan(r["centroid_vals"][1, 1])
	assert np.array_equal(r["keypoints"][1, 0, 0], [30, 40]) and np.array_equal(r["keypoints"][1, 0, 1], [83, 40])
	assert (r["peak_vals"][1, 0] == 1).all()
	# camera 2, at 0.5: twice its coordinates in the shared frame
	assert np.array_equal(r["centroids"][2, 0], [120, 140]) and np.array_equal(r["keypoints"][2, 0, 1], [130, 150])
	assert np.isnan(r["centroids"][2, 1]).all()


def test_each_camera_is_copied_to_the_top_left_of_the_host_buffer():
	shapes = [(4, 6, 1), (2, 3, 1)]
	host = live.HostBuffer(False, (2, 4, 6, 1), np.uint8)
	host.array[:] = 0
	views = live.HostViews(host, shapes)
	views[0][...] = 1
	views[1][...] = 2
	assert (host.array[0] == 1).all()
	assert (host.array[1, :2, :3] == 2).all() and host.array[1].sum() == 2 * 6 # the rest left black


def test_frame_shape_takes_one_shape_or_one_per_camera():
	assert live.FrameShapes("1024x1280x1", 3) == [(1024, 1280, 1)] * 3
	assert live.FrameShapes("1024x1280x1,1200x1920x1", 2) == [(1024, 1280, 1), (1200, 1920, 1)]
	assert live.FrameShapes("1024x1280,1200x1920", 2) == [(1024, 1280, 1), (1200, 1920, 1)]
	with pytest.raises(SystemExit, match="one per camera"):
		live.FrameShapes("1024x1280x1,1200x1920x1", 3)
	assert live.CameraScales("1, 0.5") == [1.0, 0.5] and live.CameraScales("") is None
	with pytest.raises(SystemExit, match="camera-scale"):
		live.CameraScales("1,half")
	args = live.ParseArgs(["--camera-fit", "pixels", "--camera-scale", "1,0.5"])
	assert args.camera_fit == "pixels" and args.camera_scale == "1,0.5"
	assert live.ShapesText([(1024, 1280, 1)] * 2) == "1024x1280x1"
	assert live.ShapesText([(1024, 1280, 1), (1200, 1920, 1)]) == "1024x1280x1, 1200x1920x1"


# ------------------------------------------------------------------ campy-session and the panel

def test_campy_session_gives_campy_live_each_cameras_size(tmp_path, home):
	path = write_config(tmp_path / "c.yaml", {"numCams": 3, "frameHeight": [1024, 1024, 1200],
		"frameWidth": [1280, 1280, 1920], "pixelFormatInput": "gray", "videoFolder": str(tmp_path / "data")})
	config = session.Config(str(path))
	assert session.FrameShapes(config) == [(1024, 1280, 1), (1024, 1280, 1), (1200, 1920, 1)]
	assert session.FrameShapeText(session.FrameShapes(config)) == "1024x1280x1,1024x1280x1,1200x1920x1"
	# one size, as before; a Bayer camera's live feed has one channel (it was given 3, and campy-live made its
	# model again when the feed came)
	path = write_config(tmp_path / "d.yaml", {"numCams": 2, "frameHeight": 1024, "frameWidth": 1280,
		"pixelFormatInput": "bayer_rggb8", "videoFolder": str(tmp_path / "data")})
	assert session.FrameShapeText(session.FrameShapes(session.Config(str(path)))) == "1024x1280x1"


def test_the_panel_says_each_cameras_scale_and_warns_when_one_is_resized(tmp_path, home):
	c = model(tmp_path / "c", "centroid", scale=0.25, hw=(1024, 1280))
	i = model(tmp_path / "i", "centered_instance", crop=192)

	def Checks(**live):
		config = live_config(tmp_path, centroid=c, instance=i, **live)
		config.acquire.update(numCams=2, frameHeight=[1024, 1200], frameWidth=[1280, 1920], cameraNames=["Side", "Top"])
		return [(lv, t) for lv, t in livemodels.Picker(config).Checks() if "different sizes" in t]

	(level, text), = Checks()
	assert level == "warn"
	assert "Side 1280x1024; Top 1920x1200 at 0.667" in text and "Top 0.667x" in text and "--camera-fit" in text
	(level, text), = Checks(args=["--camera-fit", "pixels"])
	assert level == "ok" and "Top 1920x1200;" not in text and text.endswith("Top 1920x1200.")
	(level, text), = Checks(args=["--camera-scale", "1,0.5"])
	assert level == "ok" and "Top 1920x1200 at 0.5" in text
	(level, text), = Checks(args=["--camera-scale", "1,0.5,1"])
	assert level == "block"


# ------------------------------------------------------------------ a recording

def test_a_recording_of_cameras_of_different_sizes_with_campy_live(tmp_path):
	# Two emulated grey cameras, 64x48 and 96x80, recorded by campy-acquire with the live feed, read by
	# campy-live (--model none): each video at its camera's size, every frame, and campy-live reads every set
	# of the two (it stopped at "the cameras' frames differ in size or type" before)
	sizes = {"Camera0": (64, 48), "Camera1": (96, 80)}
	for name, size in sizes.items():
		(tmp_path / name).mkdir()
		write_clip(str(tmp_path / name / "clip.mp4"), frames=7, size=size)
	ring = "campy-test-mixed-{}".format(os.getpid())
	config = tmp_path / "config.yaml"
	config.write_text("\n".join([
		"numCams: 2", 'cameraMake: "emu"', 'videoFolder: "{}"'.format(tmp_path.as_posix()), 'videoFilename: "emuclip.mp4"',
		"frameRate: 20", "recTimeInSec: 3", "displayFrameRate: 0", "frameWidth: [64, 96]", "frameHeight: [48, 80]",
		'pixelFormatInput: "gray"', 'pixelFormatOutput: "yuv420p"', "gpuID: -1", 'codec: "h264"',
		'preflight: "off"', "liveFeed: True", 'liveFeedName: "{}"'.format(ring), ""]))
	env = dict(os.environ, PYTHONPATH=REPO, PYTHONUNBUFFERED="1")
	env.pop("IMAGEIO_FFMPEG_EXE", None)
	out = str(tmp_path / "live")
	reader = subprocess.Popen([sys.executable, "-m", "luc3d_live_pose.live", "--cameras", "2", "--name", ring, "--model", "none",
		"--out", out, "--wait-sec", "60", "--report-sec", "0", "--cpus", "none",
		"--frame-shape", "48x64x1,80x96x1"], cwd=str(tmp_path), env=env, stdout=subprocess.PIPE,
		stderr=subprocess.STDOUT, text=True)
	try:
		code = "import sys; sys.argv = ['campy-acquire', sys.argv[1]]; from campy.campy import Main; Main()"
		acquire = subprocess.run([sys.executable, "-c", code, str(config)], cwd=str(tmp_path), env=env,
			capture_output=True, text=True, timeout=120)
		said, _ = reader.communicate(timeout=60)
	finally:
		if reader.poll() is None:
			reader.kill()
	assert acquire.returncode == 0, acquire.stdout + acquire.stderr
	assert reader.returncode == 0, said
	assert "Live feed: 2 cameras (Camera0 48x64x1, Camera1 80x96x1), uint8" in said, said
	assert "making it again" not in said # --frame-shape gave each camera's size
	for name, (w, h) in sizes.items():
		rings = re.findall(r"{}: live feed in shared memory \S+ \(\d+ slots of (\S+) uint8\)".format(name), acquire.stdout)
		assert rings == ["{}x{}x1".format(h, w)], acquire.stdout
	session_dir, = [d for d in tmp_path.iterdir() if re.fullmatch(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", d.name)]
	import imageio
	for name, size in sizes.items():
		video = imageio.get_reader(str(session_dir / name / "emuclip.mp4"))
		try:
			assert tuple(video.get_meta_data()["size"]) == size and video.count_frames() == 60
		finally:
			video.close()
	rows = np.load(out + ".npy")
	assert len(rows) >= 50 # every set, give or take the first few before campy-live attached
	import json
	summary = json.load(open(out + ".json"))
	assert summary["frame_shapes"] == [[48, 64, 1], [80, 96, 1]] and summary["camera_fit"] is None
