"""
campy-live-view with cameras of different sizes (a 1920x1200 camera beside
1280x1024 ones): the tiles are of the largest camera's shape, and each
camera's frame is shown whole in its own shape, in the middle of its tile,
black around it, never stretched; what is drawn on a frame, a click on it
and its zoom all follow its own scale. And campy-cage's camera check and
sheet with pictures of different sizes.
"""

import types

import numpy as np
import pytest

from luc3d_live import liveview
from test_liveview import centroid, square, view_args
from test_livefeed import name

SHAPES = [(1024, 1280), (1200, 1920), (512, 640)] # (height, width): a camera, a wider one, a smaller one


def viewer_of(frames):
	viewer = liveview.Viewer(view_args(name()))
	viewer.description = {"cameras": ["Camera0", "Wide", "Small"]}
	viewer.lastSeen = 30.0
	return viewer, viewer.Compose(frames, None)


def test_each_camera_is_shown_whole_in_its_own_shape():
	at = [(640, 512), (300, 900), (100, 400)] # a white square in each camera's frame, at (x, y)
	frames = [square(p, shape=s) for p, s in zip(at, SHAPES)]
	viewer, image = viewer_of(frames)
	layout = viewer.layout
	# The tiles: the largest camera's (the wide one's) shape
	assert layout.frame == (1200, 1920)
	th, tw = layout.tile
	for k, (cell, shape, p) in enumerate(zip(viewer.cells, SHAPES, at)):
		c, y, x, h, w = cell
		assert c == k and (h, w) == layout.tile
		scale, origin = viewer.Window(c)
		# One scale for x and y (no stretch) for the cameras of another shape than the tiles'; the whole frame shown
		if shape != layout.frame:
			assert scale[0] == scale[1] == pytest.approx(min(th / shape[0], tw / shape[1]))
		shown = np.array(shape[::-1]) * scale
		assert (shown <= np.array([tw, th]) + 1e-6).all() and (abs(shown - [tw, th]) < 1).any() # fits one side
		tile = image[y:y + h, x:x + w]
		# The white square where the frame's pixel lands (Place), and back again by a click there
		want = liveview.Place(np.array(p, float), scale, origin)
		assert centroid(tile, want) == pytest.approx(want, abs=0.6)
		assert viewer.FramePixel(cell, x + want[0], y + want[1]) == pytest.approx(p, abs=0.6)
	# The 1280x1024 camera in a 1920x1200-shaped tile: black bars left and right (none above it), the frame's
	# own gray (40) between them; the small one at the same scale, so as large
	c, y, x, h, w = viewer.cells[0]
	scale, origin = viewer.Window(0)
	left = int(np.floor(-origin[0] * scale[0]))
	tile = image[y:y + h, x:x + w]
	# (inside the 2 px outline round the camera picked, and below the name line)
	assert left > 10 and not tile[60:h - 4, 4:left - 1].any() and not tile[60:h - 4, w - left + 1:w - 4].any()
	assert (tile[h // 2 + 40:h - 5, left + 5:w - left - 5] == 40).all()
	assert viewer.Window(2)[0] == pytest.approx(viewer.Window(0)[0] * 2)


def test_cameras_of_one_size_are_shown_as_before():
	frames = [square((640, 512)) for _ in range(3)]
	viewer, image = viewer_of(frames)
	assert viewer.layout.frame == (1024, 1280)
	for c in range(3):
		scale, origin = viewer.Window(c)
		assert tuple(scale) == viewer.layout.scale and tuple(origin) == (0, 0)


def test_a_camera_zoomed_keeps_its_own_shape():
	frames = [square((640, 512), shape=s) for s in SHAPES[:2]] + [square((320, 256), shape=SHAPES[2])]
	viewer, image = viewer_of(frames)
	c, y, x, h, w = viewer.cells[1] # the wide camera: as large as the tile, so it zooms as before
	viewer.ZoomCamera(1, 2.0)
	scale, origin = viewer.Window(1)
	assert scale[0] == scale[1] and viewer.ZoomOf(1).times == pytest.approx(2)
	c, y, x, h, w = viewer.cells[0] # the narrower one, zoomed twice: it fills the tile's width now
	viewer.ZoomCamera(0, 2.0)
	scale, origin = viewer.Window(0)
	assert scale[0] == scale[1] and (origin >= 0).all() # covers the tile: no black bars
	image = viewer.Compose(frames, None)
	tile = image[y:y + h, x:x + w]
	want = liveview.Place(np.array([640.0, 512.0]), scale, origin)
	assert centroid(tile, want) == pytest.approx(want, abs=0.6)


def test_the_layout_takes_one_shape_or_each_cameras():
	one = liveview.Layout(3, (1024, 1280))
	assert one.frame == (1024, 1280) and one.Fit((1024, 1280)) == one.scale
	mixed = liveview.Layout(3, [(1024, 1280), (1200, 1920), (512, 640)])
	assert mixed.frame == (1200, 1920)
	f = mixed.Fit((1024, 1280))
	assert f[0] == f[1] == pytest.approx(min(mixed.tile[0] / 1024, mixed.tile[1] / 1280))


# ------------------------------------------------------------------ campy-cage

def test_the_cage_check_never_matches_a_picture_with_a_calibration_of_another_size(monkeypatch):
	from campy import cagegrid
	cams = [types.SimpleNamespace(name=n, size=s) for n, s in (("A", [1280, 1024]), ("B", [1920, 1200]))]
	assert cagegrid.CalibrationShape(cams[1], (0, 0)) == (1200, 1920)
	assert cagegrid.CalibrationShape(types.SimpleNamespace(size=None), (5, 6)) == (5, 6)
	read = []

	class Views:
		def __init__(self, cameras, images, maps):
			self.cameras, self.shapes = cameras, [im.shape for im in images]
			self.maps = {"fine": list(images)}

	monkeypatch.setattr(cagegrid, "Views", Views)
	monkeypatch.setattr(cagegrid, "GridLines", lambda grid: ("on", "off"))
	monkeypatch.setattr(cagegrid, "MeanRidge", lambda vw, j, ridge, lines: read.append((ridge.shape, j)) or
		(3.0 if lines == "on" else 1.0))
	images = [np.zeros((1024, 1280), np.float32), np.zeros((1200, 1920), np.float32)]
	r = cagegrid.Identity(cams, images, None)
	# each picture read only against its own size's calibration: no swap, every camera its own
	assert r["ratio"] == [[3.0, 0.0], [0.0, 3.0]] and r["swaps"] == {} and r["match"] == {"A": "A", "B": "B"}
	assert sorted(set(read)) == [((1024, 1280), 0), ((1200, 1920), 1)]


def test_the_cage_sheet_keeps_each_pictures_shape():
	from campy import cagegrid
	pictures = [np.full((1024, 1280, 3), 100, np.uint8), np.full((1200, 1920, 3), 200, np.uint8)]
	sheet = cagegrid.Sheet(pictures, tile=(640, 512), per_row=2)
	assert sheet.shape == (512, 1280, 3)
	assert (sheet[:, :640] == 100).all() # 5:4 in a 5:4 tile: all of it
	wide = sheet[:, 640:]
	rows = np.flatnonzero(wide[:, 320, 0] == 200)
	assert len(rows) == 400 and rows[0] == 56 and not wide[:50].any() and not wide[-50:].any() # 16:10, bars above/below


# ------------------------------------------------------------------ a recording, end to end

def test_a_recording_of_cameras_of_different_sizes_tracked_and_viewed(tmp_path):
	# Two emulated grey cameras, 64x48 and 96x80: campy-acquire records them with the live feed, campy-live
	# (--model none here: CI has no torch; tests/test_live_mixed_sizes_torch.py runs the models) logs every set,
	# and campy-live-view (no window) draws them, each camera in its own shape
	import json, os, re, subprocess, sys
	from test_emu import write_clip
	repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
	sizes = {"Camera0": (64, 48), "Camera1": (96, 80)}
	for cam, size in sizes.items():
		(tmp_path / cam).mkdir()
		write_clip(str(tmp_path / cam / "clip.mp4"), frames=7, size=size)
	ring = "campy-test-mixview-{}".format(os.getpid())
	config = tmp_path / "config.yaml"
	config.write_text("\n".join([
		"numCams: 2", 'cameraMake: "emu"', 'videoFolder: "{}"'.format(tmp_path.as_posix()), 'videoFilename: "emuclip.mp4"',
		"frameRate: 20", "recTimeInSec: 4", "displayFrameRate: 0", "frameWidth: [64, 96]", "frameHeight: [48, 80]",
		'pixelFormatInput: "gray"', 'pixelFormatOutput: "yuv420p"', "gpuID: -1", 'codec: "h264"',
		'preflight: "off"', "liveFeed: True", 'liveFeedName: "{}"'.format(ring), ""]))
	env = dict(os.environ, PYTHONPATH=repo, PYTHONUNBUFFERED="1")
	env.pop("IMAGEIO_FFMPEG_EXE", None)
	out = str(tmp_path / "live")
	common = dict(cwd=str(tmp_path), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
	live = subprocess.Popen([sys.executable, "-m", "luc3d_live_pose.live", "--cameras", "2", "--name", ring, "--model", "none",
		"--out", out, "--wait-sec", "60", "--report-sec", "0", "--cpus", "none", "--frame-shape", "48x64x1,80x96x1"],
		**common)
	view = subprocess.Popen([sys.executable, "-m", "luc3d_live.liveview", "--cameras", "2", "--name", ring, "--no-window",
		"--summary", str(tmp_path / "view.json"), "--priority", "normal", "--seconds", "60"], **common)
	try:
		code = "import sys; sys.argv = ['campy-acquire', sys.argv[1]]; from campy.campy import Main; Main()"
		acquire = subprocess.run([sys.executable, "-c", code, str(config)], cwd=str(tmp_path), env=env,
			capture_output=True, text=True, timeout=120)
		said_live, _ = live.communicate(timeout=60)
		said_view, _ = view.communicate(timeout=60)
	finally:
		for p in (live, view):
			if p.poll() is None:
				p.kill()
	assert acquire.returncode == 0, acquire.stdout + acquire.stderr
	assert live.returncode == 0, said_live
	assert view.returncode == 0, said_view
	assert "Live feed: 2 cameras (Camera0 48x64x1, Camera1 80x96x1)" in said_live
	assert len(np.load(out + ".npy")) >= 60
	# The view: both cameras' frames drawn, each at its own size (the tiles' layout itself:
	# test_each_camera_is_shown_whole_in_its_own_shape)
	assert "Live feed: Camera0 64x48, Camera1 96x80." in said_view
	summary = json.load(open(str(tmp_path / "view.json")))
	# results or frames alone, as campy-live's results come in time or not (the Mac drew frames alone, CI's
	# runners results)
	assert summary["results_drawn"] + summary["frames_alone"] >= 40, summary
	session, = [d for d in tmp_path.iterdir() if re.fullmatch(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", d.name)]
	for cam in sizes:
		assert (session / cam / "emuclip.mp4").exists()
