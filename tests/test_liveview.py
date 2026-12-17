"""
campy-live-view (luc3d_live/liveview.py) and the results it shows
(luc3d_feeds/liveresults.py): each campy-live row is drawn on the frames it was made
from, with each animal's 3D projected into the camera, in its identity's
colour, and the camera's own 2D beside it. No window is opened: the views are
drawn into arrays (and PNGs) and their pixels checked.
"""

import csv, itertools, json, os, threading, time, types

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from luc3d_live import liveview
from luc3d_live_pose import live
from campy import pose3d
from luc3d_feeds import clock, livefeed, liveresults

import test_pose3d as scene3d
from test_livefeed import name, rings, run_live, seeing # noqa: F401 (rings: a fixture)

EDGES = [[0, 5], [5, 6], [6, 3], [3, 4], [1, 5], [2, 5]]


def mice(n=3):
	# n mice standing still, seen by the test rig's 3 cameras: (cameras, truth (mice, nodes, 3), keypoints, order)
	cams = scene3d.rig()
	truth = scene3d.scene(1, n=n)[0]
	keypoints, scores, order = scene3d.observe(cams, truth, np.random.default_rng(0), noise=0.0, drop_node=0.0,
		instances=n)
	return cams, truth, keypoints, scores, order


def row_for(frame, cams, truth, keypoints, scores, order, wrong=None):
	# campy-live's row for a set: every mouse matched right (identity = true mouse), or with
	# wrong = (camera, identity a, identity b): a's and b's detections there swapped
	n, N = truth.shape[:2]
	row = np.zeros((), live.RowType(len(cams), n, N, n))
	row["frame"] = frame
	row["host_ns"] = 1000
	row["done_ns"], row["pose3d_ns"] = 2000, 3000
	row["keypoints"] = keypoints
	row["peak_vals"] = scores
	row["found"] = n
	row["points3d"] = truth
	row["n_views"] = len(cams)
	row["reproj_px"] = 0.5
	for c in range(len(cams)):
		for slot, mouse in enumerate(order[c]):
			row["members"][mouse, c] = slot
	if wrong is not None:
		c, a, b = wrong
		row["members"][[a, b], c] = row["members"][[b, a], c]
	return row


def like(pixels, color):
	# Which pixels (..., 3) are color, or color blended with black (anti-aliasing, the outline)
	p = np.asarray(pixels, float)
	c = np.asarray(color, float)
	k = (p @ c) / (c @ c)
	return (k > 0.5) & (np.linalg.norm(p - k[..., None] * c, axis=-1) < 25)


def near(img, xy, color, r=3):
	# Whether color is among the pixels within r of xy
	x, y = int(round(xy[0])), int(round(xy[1]))
	patch = img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
	return bool(like(patch, color).any())


def share(flags):
	flags = list(flags)
	return sum(flags) / len(flags)


def scaled(cam, s):
	# The camera, with images s times the size
	K = np.array(cam.K) * s
	K[2, 2] = 1
	return pose3d.Camera(cam.name, K, cam.dist, cam.R, cam.t)


# -------------------------------------------------------------- the results ring

def test_a_ring_carries_its_description(rings):
	ring = name()
	rings(ring, (1, 64, 1), np.uint8, description='{"kind": "x", "nodes": ["Nose"]}')
	reader = livefeed.RingReader(ring)
	try:
		assert json.loads(reader.Description()) == {"kind": "x", "nodes": ["Nose"]}
	finally:
		reader.Close()
	plain = name()
	rings(plain, (4, 4), np.uint8)
	reader = livefeed.RingReader(plain)
	try:
		assert reader.Description() == "" # a camera's
	finally:
		reader.Close()
	with pytest.raises(ValueError, match="at most"):
		livefeed.RingWriter(name(), (4, 4), np.uint8, description="x" * (livefeed.DESCRIPTION_BYTES + 1))


def test_rows_go_through_the_results_ring_as_they_are():
	cams, truth, keypoints, scores, order = mice()
	ring = name()
	rows = [row_for(n, cams, truth, keypoints, scores, order) for n in (5, 9, 10)]
	said = []
	publisher = liveresults.Publisher(ring, rows[0].dtype, say=said.append, slots=4, cameras=["a", "b", "c"],
		edges=EDGES, animals=3, frame_rate=30.0)
	try:
		results = liveresults.Results(ring)
		try:
			assert results.Latest() == 0 and results.Newest() == (0, None)
			for row in rows:
				publisher.Write(row)
			assert results.Latest() == 3
			n, got = results.Newest()
			assert n == 3 and got.tobytes() == rows[2].tobytes()
			assert results.Read(1)["frame"] == 5 and results.Read(2)["frame"] == 9
			assert results.description["edges"] == EDGES and results.description["cameras"] == ["a", "b", "c"]
			assert results.rows_type == rows[0].dtype
			for _ in range(4): # the ring holds the newest 4
				publisher.Write(rows[0])
			assert results.Read(1) is None and results.Read(7) is not None
			assert results.Newest(after=7) == (7, None) # nothing newer
			assert not results.Ended()
			publisher.Close()
			assert results.Ended()
		finally:
			results.Close()
	finally:
		publisher.Close()
	assert said == []


def test_shared_memory_of_another_kind_is_not_results(rings):
	ring = name()
	rings(ring, (4, 4), np.uint8) # a camera's
	with pytest.raises(ValueError, match="not campy-live's results"):
		liveresults.Results(ring)
	with pytest.raises(FileNotFoundError):
		liveresults.Results(name())


def test_a_results_ring_that_fails_is_said_once_and_campy_live_goes_on(monkeypatch):
	cams, truth, keypoints, scores, order = mice()
	row = row_for(1, cams, truth, keypoints, scores, order)
	said = []
	publisher = liveresults.Publisher(name(), row.dtype, say=said.append)
	def Write(*a, **k):
		raise OSError("the memory went")
	monkeypatch.setattr(publisher.writer, "Write", Write)
	for _ in range(3):
		publisher.Write(row) # never raises
	assert len(said) == 1 and "the memory went" in said[0] and publisher.writer is None


# -------------------------------------------------------------- drawing

def test_each_animals_3d_is_drawn_where_the_camera_sees_it():
	cams, truth, keypoints, scores, order = mice()
	row = row_for(1, cams, truth, keypoints, scores, order)
	for c, cam in enumerate(cams):
		img = np.zeros((512, 640, 3), np.uint8)
		offsets = liveview.DrawCamera(img, 0.5, row, c, cam, EDGES, show2d=False, lines=False)
		for a in range(3):
			px = cam.Project(truth[a]) * 0.5
			# Identity a's nodes, in its colour, where the camera sees them (a label may cover one)
			assert share(near(img, p, liveview.Color(a), 1) for p in px) > 0.9
			assert offsets[a] < 0.01 # its 2D is its 3D projected
		# And nothing far from every mouse
		assert (img[:20, -20:] == 0).all()


def test_the_cameras_2d_is_drawn_in_the_colour_it_was_matched_to():
	cams, truth, keypoints, scores, order = mice()
	row = row_for(1, cams, truth, keypoints, scores, order)
	c = 1
	row["members"][2, c] = -1 # mouse 2's detection in camera 1 matched to no animal
	img = np.zeros((1024, 1280, 3), np.uint8)
	liveview.DrawCamera(img, 1.0, row, c, cams[c], EDGES, show3d=False)
	r = liveview.RADIUS_2D
	for slot, mouse in enumerate(order[c]):
		color = liveview.UNMATCHED if mouse == 2 else liveview.Pale(liveview.Color(mouse))
		# A cross on each node, in a paler shade of its identity's colour (the 3D's dots are its full colour): its
		# arms r px each way, diagonally
		assert share(near(img, p + [r - 1, r - 1], color, 1) for p in keypoints[c, slot]) > 0.8
		if mouse != 2:
			assert not like(img, liveview.Color(mouse)).any() # none of it in the 3D's colour
	# A cross, not a circle: a detection of one node alone has its colour on the diagonals, none straight aside
	row["keypoints"][c, 0, 1:] = np.nan
	img[:] = 0
	liveview.DrawCamera(img, 1.0, row, c, cams[c], EDGES, show3d=False)
	p = row["keypoints"][c, 0, 0]
	pale = liveview.Pale(liveview.Color(order[c][0]))
	assert all(near(img, p + [dx, dy], pale, 1) for dx in (r - 1, 1 - r) for dy in (r - 1, 1 - r))
	assert not any(near(img, p + d, pale, 1) for d in ([r, 0], [-r, 0], [0, r], [0, -r]))


def test_a_wrong_match_shows_its_2d_away_from_its_3d():
	# Identities 0 and 1 swapped in camera 2: there, each one's 2D (pale
	# crosses) is on the other's mouse, far from its own 3D (dots), and its
	# label says how far; the cameras that matched them right say ~0
	cams, truth, keypoints, scores, order = mice()
	row = row_for(1, cams, truth, keypoints, scores, order, wrong=(2, 0, 1))
	img = np.zeros((1024, 1280, 3), np.uint8)
	offsets = liveview.DrawCamera(img, 1.0, row, 2, cams[2], EDGES)
	apart = np.linalg.norm(cams[2].Project(truth[0]) - cams[2].Project(truth[1]), axis=-1).mean()
	assert offsets[0] == pytest.approx(apart, rel=1e-6) and offsets[1] == pytest.approx(apart, rel=1e-6)
	assert offsets[2] < 0.01
	# Identity 0's crosses on mouse 1, and 1's on mouse 0 (the 3D, drawn over them, left out)
	img[:] = 0
	liveview.DrawCamera(img, 1.0, row, 2, cams[2], EDGES, show3d=False)
	r = liveview.RADIUS_2D
	for a, mouse in ((0, 1), (1, 0)):
		assert share(near(img, p + [r - 1, r - 1], liveview.Pale(liveview.Color(a)), 1)
			for p in keypoints[2, order[2].index(mouse)]) > 0.8
	ok = np.zeros((1024, 1280, 3), np.uint8)
	assert all(v < 0.01 for v in liveview.DrawCamera(ok, 1.0, row, 0, cams[0], EDGES).values())


def test_3d_behind_the_camera_or_missing_is_not_drawn():
	cams, truth, keypoints, scores, order = mice()
	row = row_for(1, cams, truth, keypoints, scores, order)
	row["points3d"][0] = np.nan # not triangulated this set
	row["points3d"][1] = cams[0].center + (cams[0].center - truth[1]) # behind camera 0
	img = np.zeros((1024, 1280, 3), np.uint8)
	offsets = liveview.DrawCamera(img, 1.0, row, 0, cams[0], EDGES, show2d=False)
	assert set(offsets) == {1, 2}
	assert not like(img, liveview.Color(0)).any()
	# Identity 1 is only named, at the foot of the image, as 3D that lands off it
	assert not like(img[:-30], liveview.Color(1)).any() and like(img[-30:], liveview.Color(1)).sum() > 20
	assert like(img[:-30], liveview.Color(2)).sum() > 50


def test_2d_only_results_are_drawn_unmatched():
	cams, truth, keypoints, scores, order = mice()
	row = np.zeros((), live.RowType(3, 3, truth.shape[1])) # campy-live without --calibration
	row["keypoints"] = keypoints
	img = np.zeros((1024, 1280, 3), np.uint8)
	assert liveview.DrawCamera(img, 1.0, row, 0, None, EDGES) == {}
	r = liveview.RADIUS_2D
	assert near(img, keypoints[0, 0, 0] + [r - 1, r - 1], liveview.UNMATCHED, 1)


def test_while_the_2d_is_shown_a_key_says_which_marks_are_which():
	# At the right of the tile's foot: a cross for the 2D (p), a dot for the 3D (r); none with the 2D hidden, and
	# no 3D part without a calibration
	cams, truth, keypoints, scores, order = mice()
	row = row_for(1, cams, truth, keypoints, scores, order)
	x0, y0, x1, y1 = liveview.Legend(np.zeros((512, 640, 3), np.uint8), True)
	assert 640 - liveview.PAD <= x1 < 640 and 512 - liveview.PAD < y1 < 512 and x0 > 320 # the foot's right, inside
	def Drawn(show2d, camera, words=None):
		img = np.zeros((512, 640, 3), np.uint8)
		liveview.DrawCamera(img, 0.5, row, 0, camera, EDGES, show2d=show2d, words=words)
		return img
	img = Drawn(True, cams[0])
	key = img[y0:y1, x0:x1]
	assert (key[1, 1] == liveview.BOX).all() and like(key, liveview.TEXT).sum() > 50 # its texts
	assert like(key, liveview.Pale(liveview.TEXT)).sum() > 5 # its cross
	assert not (Drawn(False, cams[0])[y0:y1, x0:x1] == liveview.BOX).all(-1).any() # 2D hidden: no key
	short = liveview.Legend(np.zeros((512, 640, 3), np.uint8), False)
	assert short[2] == x1 and short[0] > x0 + 50 # without the 3D: the cross alone, narrower
	assert (Drawn(True, None)[short[1] + 1, short[0] + 1] == liveview.BOX).all()
	# In the Qt window, its texts go to the window's fonts, in the same place
	words = liveview.Words()
	Drawn(True, cams[0], words.Tile("camera", 0, 0, 512, 640))
	said = {item[0]: item for item in words.Items()}
	assert {"2D (p)", "3D reprojected (r)"} <= set(said) and said["2D (p)"][1] > x0 and said["2D (p)"][2] == 512 - liveview.PAD
	words = liveview.Words()
	Drawn(False, cams[0], words.Tile("camera", 0, 0, 512, 640))
	assert not {"2D (p)", "3D reprojected (r)"} & {item[0] for item in words.Items()}


def test_a_label_goes_a_line_up_or_down_where_another_is():
	labels = liveview.Labels(130)
	asked = [("#0  (2 cams)", (50, 100)), ("#2  (2 cams)", (60, 100)), ("#1", (55, 100)), ("#3", (56, 98))]
	placed = [labels.Place(text, at, 0.45) for text, at in asked]
	boxes = [liveview.TextBox(text, at, 0.45) for (text, _), at in zip(asked, placed)]
	assert [at[0] for at in placed] == [at[0] for _, at in asked] # straight up or down
	assert placed[0] == (50, 100) # the first where it was asked
	# Then each just past the box in its way (a pixel between; the boxes' heights are the font's: OpenCV's
	# differ by a pixel from one version to another): up first, then down, then the nearest place free (2
	# lines up, 4 px nearer than 2 down)
	assert boxes[1][3] == boxes[0][1] - 1 and boxes[2][1] == boxes[0][3] + 1 and boxes[3][3] == boxes[1][1] - 1
	assert not any(liveview.Over(a, b) for k, a in enumerate(boxes) for b in boxes[:k])
	# At the tile's foot (130 px): up, though down is nearer
	at = labels.Place("#4", (57, placed[2][1] + 2), 0.45)
	assert at[0] == 57 and liveview.TextBox("#4", at, 0.45)[3] == boxes[3][1] - 1
	# Not over what is taken (the tile's name line), nor above the tile
	name = liveview.TextBox("1  Camera0  frame 9,149  0:05:04.93  found 3", (liveview.PAD, liveview.PAD + 12), 0.5)
	at = liveview.Labels(100, taken=[name]).Place("#0  (2 cams)", (20, 15), 0.45)
	box = liveview.TextBox("#0  (2 cams)", at, 0.45)
	assert at[0] == 20 and box[1] > name[3]
	# Nowhere free: where it was asked
	assert liveview.Labels(10, taken=[(0, 0, 640, 10)]).Place("#0", (20, 8), 0.45) == (20, 8)


def test_the_labels_of_mice_side_by_side_do_not_cover_each_other():
	# Mice 0 and 1 a centimetre apart (2026-10-21: "#2 21 px" ran into "#0 10 px"): every camera's labels
	# apart, measured in the font they are drawn in: OpenCV's, or the window's (wider)
	cams = scene3d.rig()
	truth = scene3d.scene(1, n=3)[0]
	truth[1] = truth[0] + [10, 0, 0]
	keypoints, scores, order = scene3d.observe(cams, truth, np.random.default_rng(0), noise=0.0, drop_node=0.0,
		instances=3)
	row = row_for(1, cams, truth, keypoints, scores, order)
	for measure in (None, lambda text, size: ((14 * len(text), 16), 5)):
		for c, cam in enumerate(cams):
			pen = liveview.Words(measure).Tile(("camera", c), 0, 0, 512, 640)
			liveview.DrawCamera(np.zeros((512, 640, 3), np.uint8), 0.5, row, c, cam, EDGES, words=pen)
			labels = [item for item in pen.items if item[0].startswith("#")]
			boxes = [liveview.TextBox(text, (x, y), size, pen) for text, x, y, color, size, box, clip in labels]
			assert len(boxes) == 3
			assert boxes[0][0] < boxes[1][2] and boxes[1][0] < boxes[0][2] # side by side: one above the other
			assert not any(liveview.Over(a, b) for k, a in enumerate(boxes) for b in boxes[:k])
	# OpenCV's window draws them where they are handed over
	img = np.zeros((512, 640, 3), np.uint8)
	pen = liveview.Words().Tile("camera", 0, 0, 512, 640)
	liveview.DrawCamera(img, 0.5, row, 0, cams[0], EDGES, words=pen)
	drawn = np.zeros_like(img)
	liveview.DrawCamera(drawn, 0.5, row, 0, cams[0], EDGES)
	for text, x, y, color, size, box, clip in pen.items:
		if text.startswith("#"):
			x0, y0, x1, y1 = liveview.TextBox(text, (x, y), size)
			assert like(drawn[y0:y1, x0:x1], color).sum() > 20


def test_a_planned_trigger_pause_is_a_grey_paused_badge_not_a_fault():
	# Every camera quiet at once with --pause-sec (a bout session's gap): PAUSED with how long, dim, no red frame
	paused = types.SimpleNamespace(cameras=[types.SimpleNamespace(problems=[], fps=0.0, paused_s=125.0)])
	header = liveview.TextBox("1  Camera0", (liveview.PAD, liveview.PAD + 12), 0.5)
	text, at, color, box, wrong, where = liveview.Viewer.Badge(None, 0, paused, 800, header)
	assert text == "PAUSED 02:05" and color == liveview.DIM and box == liveview.BOX and not wrong


def test_the_health_badge_goes_under_the_name_line_where_both_do_not_fit():
	# The badge at a tile's top right: level with its name line, or under it on a narrow tile, in the
	# font it is drawn in; what is wrong white on a red box
	PAD = liveview.PAD
	ahead = types.SimpleNamespace(cameras=[types.SimpleNamespace(problems=[("1 FRAME AHEAD", "")], fps=30.0)])
	fine = types.SimpleNamespace(cameras=[types.SimpleNamespace(problems=[], fps=30.0)])
	name = "1  Camera0  frame 9,149  0:05:04.93  found 3  zoom 1.6x" # the Dell Pro Max Slim FCS1250's, 2026-10-21
	header = liveview.TextBox(name, (PAD, PAD + 12), 0.5)
	text, at, color, box, wrong, where = liveview.Viewer.Badge(None, 0, ahead, 800, header)
	assert text == "1 FRAME AHEAD" and at[1] == PAD + 12 and (color, box, wrong) == ((255, 255, 255), liveview.WARN, True)
	assert where[2] == 800 - PAD - 4 + 3 and not liveview.Over(where, header)
	text, at, color, box, wrong, where = liveview.Viewer.Badge(None, 0, fine, 400, header)
	assert (text, color, box, wrong) == ("30.0 fps", liveview.FINE, liveview.BOX, False)
	assert where[1] > header[3] and where[2] == 400 - PAD - 4 + 3 # under the name line
	assert liveview.Viewer.Badge(None, 1, fine, 400, header) is None
	# In a wider font, under it on a tile that has room for both in OpenCV's
	pen = liveview.Words(lambda text, size: ((14 * len(text), 16), 5)).Tile("camera", 0, 0, 256, 600)
	assert liveview.Viewer.Badge(None, 0, fine, 600, header)[1][1] == PAD + 12
	header = liveview.TextBox(name, (PAD, PAD + 12), 0.5, pen)
	where = liveview.Viewer.Badge(None, 0, fine, 600, header, pen)[-1]
	assert where[1] > header[3] and not liveview.Over(where, header)
	# Drawn: OpenCV's box red, the window's handed over with its box's colour
	img = np.zeros((40, 200, 3), np.uint8)
	liveview.Text(img, "1 FRAME AHEAD", (10, 25), (255, 255, 255), 0.45, liveview.WARN)
	assert like(img, liveview.WARN).sum() > 500 and (img.min(-1) > 200).sum() > 20 # white on it
	liveview.Text(None, "1 FRAME AHEAD", (10, 25), (255, 255, 255), 0.45, liveview.WARN, words=pen)
	liveview.Text(None, "30.0 fps", (10, 25), liveview.FINE, 0.45, words=pen)
	liveview.Text(None, "now", (10, 25), liveview.DIM, 0.45, box=False, words=pen)
	assert [item[5] for item in pen.items] == [liveview.WARN, liveview.BOX, None]


def test_layout_fits_the_grid_and_the_panel():
	three = liveview.Layout(3, (1024, 1280), size=(1800, 960))
	assert (three.cols, three.rows, three.inGrid) == (2, 2, True)
	assert three.size[0] <= 960 and three.size[1] <= 1800
	assert three.panel == (three.tile[0], three.tile[1], three.tile[0], three.tile[1]) # the 4th cell
	one = liveview.Layout(1, (1024, 1280), size=(1800, 960), panel_lines=9)
	assert not one.inGrid and one.panel[0] == one.tile[0] and one.size[0] <= 960
	assert liveview.Layout(1, (1024, 1280), scale=0.25).tile == (256, 320)
	# 3 cameras and the 3D: 3 columns, the tiles as large as 3 cameras', the panel in the grid
	four = liveview.Layout(4, (1024, 1280), size=(1800, 960), panel_lines=14)
	assert (four.cols, four.rows, four.inGrid) == (3, 2, True) and four.tile == three.tile
	assert four.panel == (four.tile[0], four.tile[1], four.tile[0], 2 * four.tile[1]) # the 5th and 6th cells


# -------------------------------------------------------------- the view

def view_args(prefix, *extra):
	return liveview.ParseArgs(["--name", prefix, "--cameras", "3", "--no-window", "--priority", "normal"] + list(extra))


def test_each_result_is_drawn_on_the_frames_it_was_made_from(rings):
	# The feed is ahead of the results: the view reads the row's own frames
	# back from the feed, not the newest
	cams, truth, keypoints, scores, order = mice()
	prefix = name()
	writers = [rings(livefeed.RingName(prefix, c), (64, 80), np.uint8, slots=8, cameraName="Camera{}".format(c))
		for c in range(3)]
	for n in range(1, 13):
		for w in writers:
			w.Write(np.full((64, 80), 10 * n, np.uint8), n, 1000 * n)
	small = [scaled(c, 1 / 16) for c in cams] # the rig at 80x64
	publisher = liveresults.Publisher(liveresults.RingName(prefix), live.RowType(3, 3, truth.shape[1], 3),
		cameras=["Camera0", "Camera1", "Camera2"], rings=[livefeed.RingName(prefix, c) for c in range(3)],
		edges=EDGES, animals=3)
	try:
		viewer = liveview.Viewer(view_args(prefix))
		viewer.Check()
		viewer.calibration = small
		assert viewer.Step()[2] is None # no row yet: the frames alone
		publisher.Write(row_for(9, cams, truth, keypoints / 16, scores, order))
		image, frame, row = viewer.Step()
		assert frame == 9 and row["frame"] == 9
		# Frame 9's pixels (90), not the newest frame's (120), under camera 0's tile
		th, tw = viewer.layout.tile
		corner = image[th - 6, 6] # bottom left of camera 0's tile, clear of the drawing (and its outline)
		assert tuple(corner) == (90, 90, 90)
		assert viewer.Step() is None # nothing newer
		# A row whose frames are no longer in the feed: counted, not drawn
		for n in range(13, 30):
			for w in writers:
				w.Write(np.full((64, 80), n, np.uint8), n, 1000 * n)
		publisher.Write(row_for(10, cams, truth, keypoints / 16, scores, order))
		assert viewer.Step() is None and viewer.gone == 1
		# Rows made while the view was busy: the newest is drawn, the others passed over
		for n in (25, 26, 27):
			publisher.Write(row_for(n, cams, truth, keypoints / 16, scores, order))
		image, frame, row = viewer.Step()
		assert frame == 27 and viewer.passed == 2
		viewer.Close()
	finally:
		publisher.Close()


def test_without_results_the_view_shows_the_newest_frames(rings):
	prefix = name()
	writers = [rings(livefeed.RingName(prefix, c), (64, 80), np.uint8, slots=8) for c in range(3)]
	for n in range(1, 6):
		for w in writers:
			w.Write(np.full((64, 80), 10 * n, np.uint8), n, 1000 * n)
	viewer = liveview.Viewer(view_args(prefix, "--camera", "1"))
	try:
		viewer.Check()
		viewer.lastRow = time.monotonic() - 1 # no row for a second
		image, frame, row = viewer.Step()
		assert viewer.Shown() == [1] and viewer.layout.cols == 1
		th, tw = viewer.layout.tile
		# A pixel inside the tile's 4 px border: no frame arrives after the
		# first five, so on a slow runner (over 0.5 s from Check to Step) the
		# camera's health says NO FRAMES and a red frame is drawn round its tile
		assert frame == 5 and row is None and tuple(image[th - 10, tw - 10]) == (50, 50, 50)
	finally:
		viewer.Close()


def test_keys_pick_the_cameras_and_what_is_drawn():
	viewer = liveview.Viewer(view_args(name()))
	assert viewer.Shown() == [0, 1, 2]
	assert viewer.Key(ord("2")) and viewer.Shown() == [1]
	assert viewer.Key(ord("9")) and viewer.Shown() == [1] # no camera 9
	assert viewer.Key(ord("0")) and viewer.Shown() == [1] # 0 is LUC3D's: the whole frame again, not the grid
	assert viewer.Key(ord("a")) and viewer.Shown() == [0, 1, 2]
	assert viewer.Key(ord("2")) and viewer.Key(ord("g")) and viewer.Shown() == [0, 1, 2]
	assert not viewer.show2d # the predictions: off at first
	assert viewer.Key(ord("d")) and viewer.show2d
	assert viewer.Key(ord("p")) and not viewer.show2d # LUC3D's p, as d
	assert viewer.Key(ord("r")) and not viewer.show3d # LUC3D's r
	assert viewer.Key(ord("l")) and not viewer.lines
	assert not viewer.Key(ord("q")) and not viewer.Key(27)


def test_the_predictions_start_off():
	# Each camera's 2D starts hidden, so the 3D is what is seen (the owner's wish, 10 December 2026); the
	# reprojections and the lines start on; p or d shows the 2D, and --predictions starts with it shown
	viewer = liveview.Viewer(view_args(name()))
	assert not viewer.show2d and viewer.show3d and viewer.lines
	assert viewer.Key(ord("p")) and viewer.show2d
	assert viewer.Key(ord("d")) and not viewer.show2d
	shown = liveview.Viewer(view_args(name(), "--predictions"))
	assert shown.show2d and shown.show3d and shown.lines
	assert shown.Key(ord("p")) and not shown.show2d


def test_without_3d_the_predictions_start_on(tmp_path):
	# The 2D starts hidden under the 3D; when campy-live's results have no 3D (no calibration, or one the view can't
	# read) it is all there is, so it is shown, unless p, d or --predictions chose
	cams = scene3d.rig()
	calibration = tmp_path / "calibration.toml"
	with open(calibration, "w") as f:
		for i, cam in enumerate(cams):
			f.write('[cam_{}]\nname = "Camera{}"\nmatrix = {}\ndistortions = {}\nrotation = {}\ntranslation = {}\n\n'
				.format(i, i, cam.K.tolist(), cam.dist.tolist(), cam.R.tolist(), cam.t.tolist()))
	cameras = ["Camera0", "Camera1", "Camera2"]
	two = {"cameras": cameras, "edges": EDGES} # 2D only
	three = dict(two, calibration=str(calibration), animals=3)
	unread = dict(two, calibration=str(tmp_path / "gone.toml"))
	viewer = liveview.Viewer(view_args(name()))
	assert not viewer.show2d # nothing said yet
	viewer.Describe(two)
	assert viewer.calibration is None and viewer.show2d
	viewer.Describe(three)
	assert viewer.calibration is not None and not viewer.show2d # hidden under the 3D
	viewer.Describe(unread)
	assert viewer.calibration is None and viewer.show2d # could not read it: 2D only
	assert viewer.Key(ord("p")) and not viewer.show2d # chosen: kept, whatever campy-live says next
	viewer.Describe(two)
	assert not viewer.show2d
	assert viewer.Key(ord("d")) and viewer.show2d
	viewer.Describe(three)
	assert viewer.show2d
	shown = liveview.Viewer(view_args(name(), "--predictions"))
	shown.Describe(three)
	assert shown.calibration is not None and shown.show2d


# -------------------------------------------------------------- bookmarks

def bookmarks(path):
	# The bookmarks' file, as rows of its columns
	with open(path, newline="") as f:
		return list(csv.DictReader(f))


def camera_feeds(rings, recording=None, frames=12, prefix=None):
	# 3 cameras' feeds (frames 1 to frames; camera c's host times 1000 n + c), saying their folders in the
	# recording as campy-acquire's do, or nothing (a campy from before)
	prefix = prefix or name()
	writers = []
	for c in range(3):
		description = json.dumps({"kind": livefeed.CAMERA_KIND, "folder": str(recording / "Camera{}".format(c))}) \
			if recording else ""
		writers.append(rings(livefeed.RingName(prefix, c), (64, 80), np.uint8, slots=8,
			cameraName="Camera{}".format(c), description=description))
	def Write(n):
		for c, w in enumerate(writers):
			w.Write(np.full((64, 80), 10 * n, np.uint8), n, 1000 * n + c)
	for n in range(1, frames + 1):
		Write(n)
	return prefix, Write


def test_a_campy_cameras_feed_says_its_folder_in_the_recording(tmp_path):
	prefix = name()
	recording = tmp_path / "2026-10-20_16-54-14"
	feed = livefeed.Feed({"liveFeed": True, "liveFeedName": prefix, "n_cam": 1, "cameraName": "Camera1",
		"videoFolder": str(recording), "frameRate": 30}, say=lambda text: None)
	try:
		feed.Write(np.zeros((16, 20), np.uint8), 1, 1000, 0.0)
		reader = livefeed.RingReader(livefeed.RingName(prefix, 1))
		try:
			assert json.loads(reader.Description()) == {"kind": "campy camera",
				"folder": os.path.abspath(str(recording / "Camera1")), "pid": os.getpid(), "parent_pid": os.getppid()}
			assert liveview.RecordingFolder([reader]) == os.path.abspath(str(recording))
			assert reader.HostTime(1) == 1000 and reader.HostTime(2) is None
		finally:
			reader.Close()
	finally:
		feed.Close()


def test_the_bookmark_keys_are_no_others():
	for key in "vgdplzrsqa \\0123456789":
		assert liveview.BookmarkKind(ord(key)) is None
	for key in ("left", "right", "up", "down", 27):
		assert liveview.BookmarkKind(key) is None
	assert liveview.BookmarkKind(ord("m")) == "mark"
	assert [liveview.BookmarkKind(ord(k)) for k in "!@#$%^&*("] == [str(k) for k in range(1, 10)]


def test_a_key_writes_a_bookmark_beside_the_recording_at_once(rings, tmp_path):
	cams, truth, keypoints, scores, order = mice()
	recording = tmp_path / "2026-10-20_16-54-14"
	recording.mkdir()
	prefix, Write = camera_feeds(rings, recording)
	publisher = liveresults.Publisher(liveresults.RingName(prefix), live.RowType(3, 3, truth.shape[1], 3),
		cameras=["Camera0", "Camera1", "Camera2"], rings=[livefeed.RingName(prefix, c) for c in range(3)],
		edges=EDGES, animals=3)
	elsewhere = tmp_path / "elsewhere.csv"
	args = view_args(prefix, "--bookmarks", str(elsewhere))
	viewer = liveview.Viewer(args)
	try:
		viewer.Check()
		assert viewer.recording == str(recording)
		publisher.Write(row_for(9, cams, truth, keypoints / 16, scores, order))
		assert viewer.Step()[1] == 9 # the view shows frame 9
		Write(13)
		Write(14) # the cameras are at frame 14
		assert viewer.Key(ord("m"))
		# In the file at once, while the view goes on: the frame shown, each camera's newest frame
		path = recording / "bookmarks.csv"
		marks = bookmarks(path)
		assert len(marks) == 1
		mark = marks[0]
		assert list(mark) == liveview.Bookmarks.Columns(3)
		assert (mark["number"], mark["event"], mark["note"], mark["frame"]) == ("1", "mark", "", "9")
		assert [(mark["frame_{}".format(c)], mark["host_ns_{}".format(c)]) for c in range(3)] == \
			[("14", "14000"), ("14", "14001"), ("14", "14002")]
		assert mark["recording"] == str(recording) and int(mark["host_ns"]) > 0
		assert mark["time"][:10] == time.strftime("%Y-%m-%d")
		# Shift+3 (# on a US keyboard): event 3, and not camera 3 alone
		assert viewer.Key(ord("#")) and viewer.Shown() == [0, 1, 2]
		marks = bookmarks(path)
		assert [(m["number"], m["event"], m["frame"]) for m in marks] == [("1", "mark", "9"), ("2", "3", "9")]
		assert not elsewhere.exists()
		# The view is outlined for a moment (drawn again, as when paused), then not
		image = viewer.Again()
		assert like(image[:, 3], liveview.MARKED).mean() > 0.9
		assert "Bookmark 2 at" in " ".join(text for text, color in viewer.PanelText(viewer.last[1]))
		assert not viewer.FlashOver()
		viewer.flashUntil = 0
		assert viewer.FlashOver()
		image = viewer.Again()
		assert not like(image[:, 3], liveview.MARKED).any()
		assert viewer.Summary(1)["bookmarks"] == 2 and viewer.Summary(1)["bookmark_files"] == [str(path)]
	finally:
		viewer.Close()
	# Started again: its bookmarks go on in the same file
	viewer = liveview.Viewer(args)
	try:
		viewer.Check()
		viewer.Mark("mark", "  rears\nup ")
		assert [(m["number"], m["note"]) for m in bookmarks(path)][-1] == ("3", "rears up")
	finally:
		viewer.Close()
		publisher.Close()


def test_without_the_recordings_folder_bookmarks_go_to_the_bookmarks_file(rings, tmp_path):
	path = tmp_path / "marks" / "b.csv"
	prefix = name()
	viewer = liveview.Viewer(view_args(prefix, "--bookmarks", str(path)))
	try:
		assert viewer.Key(ord("m")) # before the feed: the time only
		_, Write = camera_feeds(rings, frames=12, prefix=prefix) # a campy from before: its feeds say no folder
		viewer.Check()
		assert viewer.recording is None
		viewer.lastRow = time.monotonic() - 1 # no results: the frames alone
		assert viewer.Step()[1] == 12
		assert viewer.Key(ord("("))
		marks = bookmarks(path)
		assert [(m["number"], m["event"], m["frame"], m["frame_1"], m["host_ns_1"], m["recording"]) for m in marks] \
			== [("1", "mark", "", "", "", ""), ("2", "9", "12", "12", "12001", "")]
	finally:
		viewer.Close()
	# A file of other columns is left as it is
	other = tmp_path / "other.csv"
	other.write_text("a,b\n1,2\n")
	viewer = liveview.Viewer(view_args(prefix, "--bookmarks", str(other)))
	try:
		viewer.Check()
		assert viewer.Mark("mark")["path"] == str(tmp_path / "other_2.csv")
		assert other.read_text() == "a,b\n1,2\n" and len(bookmarks(tmp_path / "other_2.csv")) == 1
	finally:
		viewer.Close()


def test_buttons_turn_the_predictions_and_reprojections_on_and_off():
	# Clicked in the panel, the buttons do what d, p and l do, and show it; the predictions' starts off
	cams, truth, keypoints, scores, order = mice()
	viewer = liveview.Viewer(view_args(name()))
	viewer.description = {"cameras": ["Camera0", "Camera1", "Camera2"], "edges": EDGES, "animals": 3}
	viewer.calibration = cams
	frames = [types.SimpleNamespace(image=np.zeros((1024, 1280, 1), np.uint8), frameNumber=5, hostTime=0)
		for _ in range(3)]
	row = row_for(5, cams, truth, keypoints, scores, order)
	viewer.lastSeen = 30.0
	image = viewer.Compose(frames, row)
	keys = [b[4] for b in viewer.buttons]
	assert keys == [ord("p"), ord("r"), ord("l"), ord("u")] # u: the audio section, off at first
	def Centre(key):
		x0, y0, x1, y1, _ = next(b for b in viewer.buttons if b[4] == key)
		return (x0 + x1) // 2, (y0 + y1) // 2
	def Shade(image, key): # a pixel of the button's box, beside its label
		return tuple(image[Centre(key)[1], Centre(key)[0] + 60])
	pOff, rOn = Shade(image, ord("p")), Shade(image, ord("r"))
	assert not viewer.show2d and viewer.show3d and viewer.lines # the predictions off at first, the rest on
	assert viewer.Click(*Centre(ord("p"))) == ord("p") and viewer.Click(*Centre(ord("r"))) == ord("r")
	assert viewer.Click(5, 5) is None # a camera's tile
	def tiles(image): # the identities' colours on the cameras' frames, not in the panel
		y, x, h, w = viewer.layout.panel
		image = image.copy()
		image[y:y + h, x:x + w] = 0
		return sum(like(image, color).sum() for a in range(3)
			for color in (liveview.Color(a), liveview.Pale(liveview.Color(a))))
	reprojections = tiles(image) # at first: the reprojections alone
	viewer.Key(viewer.Click(*Centre(ord("p"))))
	assert viewer.show2d and viewer.show3d
	image = viewer.Compose(frames, row)
	assert Shade(image, ord("p")) != pOff # drawn as on
	both = tiles(image)
	viewer.Key(viewer.Click(*Centre(ord("r"))))
	assert not viewer.show3d and viewer.show2d
	image = viewer.Compose(frames, row)
	assert Shade(image, ord("r")) != rOn # drawn as off
	predictions = tiles(image)
	viewer.Key(viewer.Click(*Centre(ord("p"))))
	image = viewer.Compose(frames, row)
	assert 0 < predictions < both and tiles(image) == 0 # neither: nothing of the animals drawn
	viewer.Key(viewer.Click(*Centre(ord("r"))))
	assert 0 < reprojections < both and tiles(viewer.Compose(frames, row)) == reprojections # as at first


# -------------------------------------------------------------- the 3D view

TILE = (480, 600) # height, width


def posed(points, animals=None):
	# A row whose animals' 3D is points (animals, nodes, 3), from 3 cameras each
	points = np.asarray(points, float)
	n, N = points.shape[:2]
	row = np.zeros((), live.RowType(3, n, N, n))
	row["points3d"] = points
	row["n_views"] = 3
	row["reproj_px"] = 0.5
	row["members"] = -1
	return row


def bright(img, xy, r=3):
	# Whether a light gray (the cameras' frustums) is among the pixels within r of xy
	x, y = int(round(xy[0])), int(round(xy[1]))
	patch = img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].astype(int)
	return bool(((patch.min(-1) > 150) & (patch.max(-1) - patch.min(-1) < 20)).any())


def test_up_is_away_from_where_the_cameras_look_then_level_with_the_animals():
	# The test rig's floor is z = 0. The cameras alone give about up; the
	# animals going about on the floor, up and the floor themselves
	cams = scene3d.rig()
	scene = liveview.Scene(cams)
	assert np.degrees(np.arccos(scene.up @ [0, 0, 1])) < 30
	assert np.cross(scene.e1, scene.e2) @ scene.up == pytest.approx(1) # right-handed
	truth = scene3d.scene(900, n=3)
	for points in truth:
		scene.Learn(posed(points))
	assert np.degrees(np.arccos(scene.up @ [0, 0, 1])) < 1
	assert 0 <= scene.Ground()[2] <= 10 # the lowest nodes are 5 mm up
	assert np.linalg.norm(scene.Ground()[:2]) < 120 # the arena's middle
	# Badly triangulated nodes (from 1 camera, or far off in the cameras) do not count
	lone = liveview.Scene(cams)
	for points in truth[:300]:
		row = posed(points - [0, 0, 400])
		row["reproj_px"] = 50
		lone.Learn(row)
	assert lone.floor == 0 and lone.up @ liveview.Up(cams) == pytest.approx(1)
	# Told up: it stays
	told = liveview.Scene(cams, up=(0, 0.2, 1))
	for points in truth[:300]:
		told.Learn(posed(points))
	assert told.up == pytest.approx(liveview.Unit((0, 0.2, 1)))


def narrow_box_cameras():
	# 4 cameras 800 mm from a narrow box's middle, 45 degrees up, all on one side of it (azimuths -60 to 60 degrees
	# about -y): away from where they look is 36 degrees off up, as on the Dell Pro Tower Plus (38)
	cams = []
	for k, azimuth in enumerate((-60, -20, 20, 60)):
		a, e = np.radians(azimuth - 90), np.radians(45)
		eye = 800 * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
		cams.append(scene3d.look_at("c{}".format(k), eye))
	return cams


def wandering(frames, n=2, seed=0, box=(250, 460), speed=4.0):
	# n mice going about a box box mm wide (x) and long (y), on the floor z = 0: each turning a little at random,
	# moving speed mm a frame 4 frames in 5, its middle kept 20 mm from the walls. (frames, n, nodes, 3)
	rng = np.random.default_rng(seed)
	half = np.asarray(box, float) / 2 - 20
	where = rng.uniform(-half, half, (n, 2))
	heading = rng.uniform(0, 2 * np.pi, n)
	out = np.empty((frames, n, len(scene3d.SKELETON), 3))
	for f in range(frames):
		heading += rng.normal(0, 0.25, n)
		where += speed * np.stack([np.cos(heading), np.sin(heading)], -1) * (rng.random(n) < 0.8)[:, None]
		out_x, out_y = np.abs(where[:, 0]) > half[0], np.abs(where[:, 1]) > half[1]
		where = np.where(np.abs(where) > half, 2 * np.sign(where) * half - where, where) # off the wall
		heading = np.where(out_x, np.pi - heading, np.where(out_y, -heading, heading))
		for i in range(n):
			out[f, i] = scene3d.animal(np.append(where[i], 0.0), heading[i] - np.pi / 2)
	return out


def levelled(truth, up=None, seed=1):
	# The narrow box's scene (narrow_box_cameras) after each row of truth (frames, animals, nodes, 3; NaN: not seen),
	# every node 2 mm off at random: the scene, and how far its up was from the floor's (degrees) after each row
	scene = liveview.Scene(narrow_box_cameras(), up=up)
	rng = np.random.default_rng(seed)
	looks = []
	for points in truth:
		scene.Learn(posed(points + rng.normal(0, 2, points.shape)))
		looks.append(np.degrees(np.arccos(np.clip(scene.up @ [0, 0, 1], -1, 1))))
	return scene, np.array(looks)


def test_mice_going_about_a_narrow_box_level_the_floor_a_pile_or_a_line_does_not():
	# Dell Pro Tower Plus, 16 December 2026: in its box (about 25 x 46 cm, its cameras up to 80 cm away) the view
	# kept the cameras' up, 38 degrees off the floor, through recordings of 5 and 11 minutes: its last 1,000 middles
	# had to spread 80 mm (a tenth of the farthest camera's distance) the narrower way, and mice going about 25 cm
	# spread about 70 mm even over a whole recording. Now where they went, since it began, levels it
	scene, looks = levelled(wandering(1800)) # a minute at 30 a second
	assert looks[0] > 30 # at first, the cameras' up
	assert looks[-1] < 1 and 0 <= scene.Ground()[2] <= 10 # then the floor, under the lowest nodes (5 mm up)
	assert (looks[np.argmax(looks < 30):] < 1).all() # once levelled, it stays
	# Told up: it stays
	told, _ = levelled(wandering(600), up=(0, 0.2, 1))
	assert told.up == pytest.approx(liveview.Unit((0, 0.2, 1)))
	# Not by mice in a pile (3 shuffling within 60 mm of a corner, one on another's back) or along a wall (one
	# going back and forth by the long one), however long
	rng = np.random.default_rng(2)
	pile = np.empty((1800, 3, len(scene3d.SKELETON), 3))
	where = np.array([-80.0, 170]) + rng.uniform(-30, 30, (3, 2))
	for f in range(len(pile)):
		where = np.clip(where + rng.normal(0, 1, (3, 2)), [-110, 140], [-50, 200])
		for i in range(3):
			pile[f, i] = scene3d.animal(np.array([where[i, 0], where[i, 1], 25.0 * (i == 2)]), 0.3 * i)
	line = np.array([[scene3d.animal(np.array([-105 + rng.normal(0, 3), 200 - abs(4 * f % 800 - 400), 0]), 0.0)]
		for f in range(1800)])
	for truth in (pile, line):
		scene, _ = levelled(truth)
		assert scene.up == pytest.approx(scene.camerasUp)


def test_mice_put_into_a_narrow_box_dont_stand_its_floor_on_end():
	# Dell Pro Tower Plus, 16 December 2026 (this change's first version, run over its recordings): in the first
	# 10 s one mouse sat on a patch of the floor and the other was carried in from 300 mm up, a fifth of the cubes
	# they had been in; the plane through both stood on end, 77 degrees off the floor, until 83 s. Their cubes' SD
	# along it was wide enough, from the thin line the carried mouse left; the middle half of them, by how long the
	# mice were in each, is not
	for drop in (45, 90): # lowered in 1.5 or 3 s, onto the other end; then both go about the box
		rng = np.random.default_rng(0)
		start = np.empty((600, 2, len(scene3d.SKELETON), 3))
		a, b = np.array([-50.0, -150]), np.array([60.0, 170])
		for f in range(len(start)):
			a = np.clip(a + rng.normal(0, 1, 2), [-70, -170], [-30, -130])
			b = np.clip(b + rng.normal(0, 1, 2), [40, 150], [80, 190])
			start[f, 0] = scene3d.animal(np.append(a, 0.0), 0.2)
			start[f, 1] = scene3d.animal(np.append(b, max(0.0, 300 * (1 - f / drop))), 1.0)
		scene, looks = levelled(np.concatenate([start, wandering(1200)]))
		assert ((looks == looks[0]) | (looks < 1)).all() and looks[-1] < 1 # the cameras' up until the floor
	# A mouse held 150 mm above one end for the first 10 s, going about it there: the mice and it may tilt the floor
	# at first; from 30 s on, it is the floor again
	carried = np.concatenate([wandering(1800), np.full((1800, 1, len(scene3d.SKELETON), 3), np.nan)], 1)
	carried[:300, 2] = wandering(300, n=1, seed=5, box=(250, 200))[:, 0] + [0, 130, 150]
	scene, looks = levelled(carried)
	assert (looks[900:] < 1).all()


def test_a_3d_point_lands_where_the_virtual_camera_puts_it():
	# Seen level (elevation 0): what it orbits in the tile's middle, a point
	# beside it (e2) to the right, one above it (up) higher, each f * 50 /
	# distance px off, f from the field of view
	scene = liveview.Scene(scene3d.rig())
	scene.elevation = 0.0
	c, d = scene.centre, scene.distance
	f = 0.5 * TILE[1] / np.tan(np.radians(liveview.FOV) / 2)
	points = [[c], [c + 50 * scene.e2], [c + 50 * scene.up]]
	img = np.zeros(TILE + (3,), np.uint8)
	scene.Draw(img, posed(points))
	where = [(300, 240), (300 + f * 50 / d, 240), (300, 240 - f * 50 / d)]
	for a, xy in enumerate(where):
		assert scene.Project(points[a][0], TILE) == pytest.approx(xy)
		assert near(img, xy, liveview.Color(a), 1)
	assert where[1][0] - 300 > 20 # apart enough to tell
	# Behind the virtual camera: not drawn
	_, eye = scene.Eye()
	behind = eye + (eye - c)
	assert np.isnan(scene.Project(behind, TILE)).all()
	img[:] = 0
	scene.Draw(img, posed([[behind]]))
	assert not like(img, liveview.Color(0)).any()


def test_nearer_is_drawn_over_farther():
	scene = liveview.Scene(scene3d.rig())
	R, eye = scene.Eye()
	near_, far_ = eye + R[2] * scene.distance * 0.5, eye + R[2] * scene.distance * 1.5 # on its axis
	for first, second in ((near_, far_), (far_, near_)):
		img = np.zeros(TILE + (3,), np.uint8)
		scene.Draw(img, posed([[first], [second]]))
		nearer = 0 if first is near_ else 1
		assert like(img[240:241, 300:301], liveview.Color(nearer)).all()


def test_orbiting_and_zooming_change_the_view():
	cams, truth, keypoints, scores, order = mice()
	scene = liveview.Scene(cams)
	row = posed(truth)
	def view():
		img = np.zeros(TILE + (3,), np.uint8)
		scene.Draw(img, row, EDGES)
		return img
	before, where = view(), scene.Project(truth, TILE)
	scene.Orbit(100, 0) # dragged 100 px right
	turned = view()
	assert (turned != before).any()
	moved = np.linalg.norm(scene.Project(truth, TILE) - where, axis=-1)
	assert np.median(moved) > 20
	for a in range(3): # still there, where it now lands
		assert share(near(turned, p, liveview.Color(a), 1) for p in scene.Project(truth[a], TILE)) > 0.8
	scene.Orbit(-100, 0)
	assert (view() == before).all() # back
	# Nearer: everything farther from the middle of the tile, by 1 / 0.85
	off = scene.Project(truth, TILE) - [300, 240]
	scene.Zoom(1)
	assert np.linalg.norm(scene.Project(truth, TILE) - [300, 240], axis=-1).mean() > \
		1.1 * np.linalg.norm(off, axis=-1).mean()
	# Not over the top
	scene.Orbit(0, 1e5)
	assert scene.elevation == pytest.approx(np.radians(85))
	scene.Reset()
	assert (view() == before).all()


def test_the_cameras_are_drawn_where_they_are():
	cams = scene3d.rig()
	scene = liveview.Scene(cams)
	scene.Zoom(-6) # out, to see them above the cage
	img = scene.Background(TILE)
	for cam in cams:
		at = scene.Project(cam.center, TILE)
		assert 0 <= at[0] < TILE[1] and 0 <= at[1] < TILE[0] and bright(img, at, 2)
		# Its frustum points where it looks: its image's corners, in front of it
		w, h = 2 * cam.c
		for u, v in ((0, 0), (w, 0), (w, h), (0, h)):
			ray = np.array([(u - cam.c[0]) / cam.f[0], (v - cam.c[1]) / cam.f[1], 1.0]) * 0.12 * scene.reach
			assert bright(img, scene.Project(cam.center + cam.R.T @ ray, TILE), 2)
	assert scene.Background(TILE) is img # drawn once for each view of them
	scene.Orbit(10, 0)
	assert scene.Background(TILE) is not img


def three_cameras(cams, row):
	viewer = liveview.Viewer(view_args(name()))
	viewer.description = {"cameras": ["Camera0", "Camera1", "Camera2"], "edges": EDGES, "animals": 3}
	viewer.calibration = cams
	viewer.scene = liveview.Scene(cams)
	viewer.lastSeen = 30.0
	frames = [types.SimpleNamespace(image=np.zeros((1024, 1280, 1), np.uint8), frameNumber=5, hostTime=0)
		for _ in range(3)]
	return viewer, frames


def test_the_3d_tile_shows_the_row_the_cameras_show():
	cams, truth, keypoints, scores, order = mice()
	row = row_for(5, cams, truth, keypoints, scores, order)
	viewer, frames = three_cameras(cams, row)
	image = viewer.Compose(frames, row)
	# Beside the 3 cameras, as large as without it, the panel in the grid
	assert (viewer.layout.cols, viewer.layout.rows, viewer.layout.inGrid) == (3, 2, True)
	assert viewer.layout.tile == liveview.Layout(3, (1024, 1280), (1800, 960)).tile
	y, x, h, w = viewer.sceneCell
	assert (y, x) == viewer.layout.Cell(3) and (h, w) == viewer.layout.tile
	def drawn(row): # the scene's drawing of row, below the tile's header
		img = np.zeros((h, w, 3), np.uint8)
		viewer.scene.Draw(img, row, EDGES)
		return img[50:]
	tile = image[y:y + h, x:x + w]
	assert (tile[50:] == drawn(row)).all() and sum(like(tile, liveview.Color(a)).sum() > 50 for a in range(3)) == 3
	# Another row: its animals, not the last ones
	other = row_for(6, cams, truth + [0, 0, 60], keypoints, scores, order)
	tile = viewer.Compose(frames, other)[y:y + h, x:x + w]
	assert (tile[50:] == drawn(other)).all() and (tile[50:] != drawn(row)).any()
	# \\ (or its button) hides it: the cameras alone, and no 3D drawn
	keys = [b[4] for b in viewer.buttons]
	assert keys == [ord("p"), ord("r"), ord("l"), ord("\\"), ord("t"), ord("o"), ord("k"), ord("u")]
	x0, y0, x1, y1, _ = viewer.buttons[3]
	viewer.Key(viewer.Mouse(liveview.cv2.EVENT_LBUTTONDOWN, (x0 + x1) // 2, (y0 + y1) // 2, 0))
	assert not viewer.showScene
	image = viewer.Compose(frames, row)
	assert viewer.sceneCell is None and viewer.layout.cols == 2
	assert viewer.Key(ord("\\")) and viewer.showScene
	# Without a calibration (2D only): no 3D, no button
	plain = liveview.Viewer(view_args(name()))
	plain.description = {"cameras": ["Camera0", "Camera1", "Camera2"], "edges": EDGES}
	plain.lastSeen = 30.0
	plain.Compose(frames, np.zeros((), live.RowType(3, 3, truth.shape[1])))
	assert plain.sceneCell is None and len(plain.buttons) == 4 # p, r, l and u (the audio)


def test_dragging_in_the_3d_tile_turns_it():
	cv2_ = liveview.cv2
	cams, truth, keypoints, scores, order = mice()
	row = row_for(5, cams, truth, keypoints, scores, order)
	viewer, frames = three_cameras(cams, row)
	image = viewer.Compose(frames, row)
	y, x, h, w = viewer.sceneCell
	at = (x + w // 2, y + h // 2)
	scene = viewer.scene
	# On a camera's tile: nothing turns (a drag there moves the camera's picture)
	assert viewer.Mouse(cv2_.EVENT_LBUTTONDOWN, 10, 10, 0) is None and viewer.drag[0] == "pan"
	viewer.Mouse(cv2_.EVENT_MOUSEMOVE, 50, 10, cv2_.EVENT_FLAG_LBUTTON)
	viewer.Mouse(cv2_.EVENT_LBUTTONUP, 50, 10, 0)
	assert scene.azimuth == 0 and viewer.drag is None and not viewer.moved
	# Dragged 60 px to the right in the 3D tile
	assert viewer.Mouse(cv2_.EVENT_LBUTTONDOWN, *at, 0) is None
	turn = scene.azimuth
	viewer.Mouse(cv2_.EVENT_MOUSEMOVE, at[0] + 60, at[1], cv2_.EVENT_FLAG_LBUTTON)
	assert scene.azimuth == pytest.approx(turn - 60 * 0.008) and viewer.moved
	viewer.Mouse(cv2_.EVENT_LBUTTONUP, at[0] + 60, at[1], 0)
	viewer.Mouse(cv2_.EVENT_MOUSEMOVE, at[0] + 200, at[1], 0)
	assert viewer.drag is None and scene.azimuth == pytest.approx(turn - 60 * 0.008)
	# Drawn again as Run does: the 3D tile changes, the cameras' do not
	before = image.copy()
	viewer.Draw3D(image, viewer.last[1], viewer.last[0][0], viewer.lastCameras[0])
	assert not viewer.moved
	assert (image[y:y + h, x:x + w] != before[y:y + h, x:x + w]).any()
	th, tw = viewer.layout.tile
	assert (image[:th, :3 * tw][:, :x] == before[:th, :3 * tw][:, :x]).all()
	# The wheel, with the mouse over the 3D tile (its x, y are the screen's on Windows): nearer
	distance = scene.distance
	viewer.Mouse(cv2_.EVENT_MOUSEMOVE, *at, 0)
	viewer.Mouse(cv2_.EVENT_MOUSEWHEEL, 5000, 5000, 120 << 16)
	assert scene.distance == pytest.approx(distance * 0.85)
	viewer.Mouse(cv2_.EVENT_MOUSEMOVE, 10, 10, 0) # over a camera: not
	viewer.Mouse(cv2_.EVENT_MOUSEWHEEL, 5000, 5000, 120 << 16)
	assert scene.distance == pytest.approx(distance * 0.85)
	viewer.Mouse(cv2_.EVENT_MOUSEMOVE, *at, 0) # the wheel the other way, with ctrl held: farther
	viewer.Mouse(cv2_.EVENT_MOUSEWHEEL, 5000, 5000, (-120 << 16) | cv2_.EVENT_FLAG_CTRLKEY)
	assert scene.distance == pytest.approx(distance)
	# The right button moves it; a double click (or r) puts it back
	centre = scene.centre.copy()
	viewer.Mouse(cv2_.EVENT_RBUTTONDOWN, *at, 0)
	viewer.Mouse(cv2_.EVENT_MOUSEMOVE, at[0], at[1] + 40, cv2_.EVENT_FLAG_RBUTTON)
	viewer.Mouse(cv2_.EVENT_RBUTTONUP, at[0], at[1] + 40, 0)
	assert np.linalg.norm(scene.centre - centre) > 1
	viewer.Mouse(cv2_.EVENT_LBUTTONDBLCLK, *at, 0)
	assert scene.azimuth == 0 and scene.centre == pytest.approx(centre)
	scene.Orbit(30, 0)
	viewer.Key(ord("r")) # LUC3D's: the reprojections, not the 3D view put back
	assert scene.azimuth != 0 and not viewer.show3d
	viewer.Key(ord("r"))
	scene.Reset()
	# Hidden (\\) while dragged: the drag ends
	viewer.Mouse(cv2_.EVENT_LBUTTONDOWN, *at, 0)
	viewer.Key(ord("\\"))
	viewer.Compose(frames, row)
	viewer.Mouse(cv2_.EVENT_MOUSEMOVE, at[0] + 30, at[1], cv2_.EVENT_FLAG_LBUTTON)
	assert viewer.drag is None and scene.azimuth == 0

def test_luc3d_keys_switch_between_the_grid_and_one_camera():
	# As LUC3D: v one camera alone (the one last picked), g the grid, the
	# arrows the previous or next camera (wrapping), \\ the 3D on or off; the
	# 3D stays beside a single camera
	cams, truth, keypoints, scores, order = mice()
	row = row_for(5, cams, truth, keypoints, scores, order)
	viewer, frames = three_cameras(cams, row)
	def view():
		shown = viewer.Shown()
		return viewer.Compose([frames[c] for c in shown], row)
	def picked(image): # the camera whose tile has the outline
		return [c for c, y, x, h, w in viewer.cells if like(image[y + 1:y + 3, x + 20:x + w - 20], liveview.PICKED).all()]
	image = view()
	assert viewer.Shown() == [0, 1, 2] and picked(image) == [0]
	assert viewer.Key("down") and viewer.Shown() == [0, 1, 2] and picked(view()) == [1] # in the grid: which v shows
	assert viewer.Key(ord("v")) and viewer.Shown() == [1]
	view()
	assert (viewer.layout.cols, viewer.layout.rows) == (2, 1) and len(viewer.cells) == 1 # it and the 3D, side by side
	assert viewer.sceneCell is not None # the 3D stays up
	steps = []
	for key in ("down", "down", "up", "left", "right", "right"):
		viewer.Key(key)
		steps.append(viewer.Shown()[0])
	assert steps == [2, 0, 2, 1, 2, 0] # wrapping
	assert viewer.Key(ord("v")) and viewer.Shown() == [0] # already alone: stays
	assert viewer.Key(ord("\\")) and viewer.Shown() == [0]
	view()
	assert viewer.sceneCell is None # closed with \\
	viewer.Key(ord("\\"))
	viewer.Key("right")
	assert viewer.Key(ord("g")) and viewer.Shown() == [0, 1, 2]
	assert picked(view()) == [1] # the one last shown alone
	# Clicks: on a camera's tile picks it; a double click shows it alone, another the grid again
	c, y, x, h, w = viewer.cells[2]
	viewer.Press(x + w // 2, y + h // 2)
	assert viewer.current == 2 and viewer.Shown() == [0, 1, 2]
	c, y, x, h, w = viewer.cells[0]
	viewer.DoubleClick(x + w // 2, y + h // 2)
	assert viewer.Shown() == [0]
	view()
	c, y, x, h, w = viewer.cells[0]
	viewer.DoubleClick(x + w // 2, y + h // 2)
	assert viewer.Shown() == [0, 1, 2]
	assert any("v one camera" in text for text, color in viewer.PanelText(row))

def test_the_view_is_drawn_at_its_windows_size():
	# Windows' OpenCV stretches an image to its window: the view is drawn at
	# the window's own size (what the screen let it have), its frames in
	# their ratio, black around them; z sizes the window to the view
	cams, truth, keypoints, scores, order = mice()
	row = row_for(5, cams, truth, keypoints, scores, order)
	viewer, frames = three_cameras(cams, row)
	sizes = {}
	for size in ((1028, 749), (1800, 960), (2400, 1300)):
		viewer.windowSize = size
		image = viewer.Compose(frames, row)
		assert image.shape == (size[1], size[0], 3)
		th, tw = viewer.layout.tile
		assert abs(th / tw - 1024 / 1280) < 0.01 and viewer.layout.size[0] <= size[1] and viewer.layout.size[1] <= size[0]
		sizes[size] = tw
		# The view in the middle, black around it
		h, w = viewer.layout.size
		oy, ox = viewer.origin
		assert (oy, ox) == ((size[1] - h) // 2, (size[0] - w) // 2)
		inside = np.zeros(image.shape[:2], bool)
		inside[oy:oy + h, ox:ox + w] = True
		assert not image[~inside].any() and image[inside].any()
		c, y, x, th_, tw_ = viewer.cells[0] # where the tiles are: in the window's image
		assert (y, x) == (oy, ox)
	assert sizes[(1028, 749)] < sizes[(1800, 960)] < sizes[(2400, 1300)]
	viewer.windowSize = (9000, 6000) # frames never drawn larger than they are
	viewer.Compose(frames, row)
	assert viewer.layout.scale == (1.0, 1.0)
	viewer.windowSize = (1800, 1000)
	viewer.Compose(frames, row)
	w, h = viewer.Fit()
	assert (h, w) == viewer.layout.size and h < 1000
	viewer.windowSize = (w, h)
	assert viewer.Compose(frames, row).shape == (h, w, 3)
	# Waiting for a feed: the window's size too
	viewer.windowSize = (900, 500)
	assert viewer.Waiting().shape == (500, 900, 3)
	viewer.windowSize = None # no window: --size
	assert viewer.Compose(frames, row).shape[:2] == viewer.layout.size

# -------------------------------------------------------------- zoom

def square(at, r=4, shape=(1024, 1280)):
	# A frame (height x width x 1) of 40, with a white square 2r + 1 px wide about the pixel at (x, y)
	img = np.full(tuple(shape) + (1,), 40, np.uint8)
	x, y = at
	img[y - r:y + r + 1, x - r:x + r + 1] = 255
	return types.SimpleNamespace(image=img, frameNumber=5, hostTime=0)


def centroid(tile, about=None, r=30):
	# Where the white is in a tile, px (each pixel's middle at whole numbers); within r of about (x, y),
	# clear of what else is drawn
	m = np.clip(tile.min(-1).astype(float) - 40, 0, None) * (np.ptp(tile, -1) == 0) # gray, not the drawing's colours
	ys, xs = np.mgrid[:m.shape[0], :m.shape[1]]
	if about is not None:
		m *= (np.abs(xs - about[0]) <= r) & (np.abs(ys - about[1]) <= r)
	return np.array([(xs * m).sum(), (ys * m).sum()]) / m.sum()


def test_a_zoomed_camera_shows_its_frame_and_drawing_where_the_zoom_puts_them():
	# As LUC3D: the wheel zooms a camera's tile about the mouse; the frame and
	# what is drawn on it (here the 2D: pale crosses) go where the zoom puts
	# them, together
	cams, truth, keypoints, scores, order = mice()
	row = row_for(5, cams, truth, keypoints, scores, order)
	viewer, frames = three_cameras(cams, row)
	viewer.show2d, viewer.show3d = True, False # the 2D alone (the predictions start off)
	F = keypoints[0, 0] # camera 0's first detection, frame px
	mouse = order[0][0]
	at = np.round(F[0]).astype(int) + [60, 40] # a white square near it
	frames[0] = square(at)
	image = viewer.Compose(frames, row)
	c, y, x, h, w = viewer.cells[0]
	fit = np.array(viewer.layout.scale)
	r = liveview.RADIUS_2D
	# The frame's pixel x at (x + 0.5) * scale - 0.5 (as cv2.resize puts it), and the drawing with it
	assert centroid(image[y:y + h, x:x + w], at * fit) == pytest.approx((at + 0.5) * fit - 0.5, abs=0.1)
	whole = image[y:y + h, x:x + w].copy()
	# Twice as near, the wheel over the first node: what is under the mouse stays there
	M = np.round(F[0] * fit).astype(int)
	under = (M + 0.5) / fit - 0.5 # the frame's point under the mouse's pixel
	viewer.Wheel(np.log(2) / np.log(liveview.ZOOM_WHEEL), x + M[0], y + M[1])
	assert viewer.ZoomOf(0).times == pytest.approx(2)
	image = viewer.Compose(frames, row)
	tile = image[y:y + h, x:x + w]
	scale, origin = viewer.ZoomOf(0).Window((1024, 1280), viewer.layout.tile, viewer.layout.scale)
	assert scale == pytest.approx(2 * fit) and liveview.Place(under, scale, origin) == pytest.approx(M)
	def where(p): # where the zoom puts frame px p
		return liveview.Place(p, scale, origin)
	assert centroid(tile, where(at)) == pytest.approx(where(at), abs=0.1)
	nodes = [p for p in F if (0 <= where(p)).all() and (where(p) < [w - r - 2, h]).all()]
	assert len(nodes) > 5 and share(near(tile, where(p) + [r - 1, r - 1], liveview.Pale(liveview.Color(mouse)), 1)
		for p in nodes) > 0.8
	# The other cameras: as they were
	scale, origin = viewer.ZoomOf(1).Window((1024, 1280), viewer.layout.tile, viewer.layout.scale)
	assert tuple(origin) == (0, 0) and scale == pytest.approx(fit)
	# Dragged 40 px left: the frame with the mouse. A click without a drag moves nothing, and picks the camera
	before = viewer.ZoomOf(0).Window((1024, 1280), viewer.layout.tile, viewer.layout.scale)[1]
	cv2_ = liveview.cv2
	viewer.Mouse(cv2_.EVENT_LBUTTONDOWN, x + 200, y + 150, 0)
	viewer.Mouse(cv2_.EVENT_MOUSEMOVE, x + 160, y + 150, cv2_.EVENT_FLAG_LBUTTON)
	viewer.Mouse(cv2_.EVENT_LBUTTONUP, x + 160, y + 150, 0)
	moved = viewer.ZoomOf(0).Window((1024, 1280), viewer.layout.tile, viewer.layout.scale)[1]
	assert moved - before == pytest.approx([40 / (2 * fit[0]), 0])
	c1, y1, x1, h1, w1 = viewer.cells[1]
	viewer.Press(x1 + 50, y1 + 50)
	viewer.Move(x1 + 50, y1 + 50)
	viewer.Release()
	assert viewer.current == 1 and not viewer.ZoomOf(1).Zoomed()
	viewer.Compose(frames, row)
	# Kept from the grid to camera 0 alone and back: the same part of the frame, in a larger tile
	viewer.current = 0
	viewer.Key(ord("v"))
	viewer.Compose([frames[0]], row)
	scale, origin = viewer.ZoomOf(0).Window((1024, 1280), viewer.layout.tile, viewer.layout.scale)
	assert viewer.layout.tile[1] > w and origin == pytest.approx(moved)
	assert scale == pytest.approx(2 * np.array(viewer.layout.scale))
	viewer.Key(ord("g"))
	image = viewer.Compose(frames, row)
	assert viewer.ZoomOf(0).Window((1024, 1280), viewer.layout.tile, viewer.layout.scale)[1] == pytest.approx(moved)
	# + and - (and = and _), every camera shown, 1.2 times a press, about each one's middle
	viewer.Key(ord("+"))
	viewer.Key(ord("="))
	assert viewer.ZoomOf(0).times == pytest.approx(2 * 1.44) and viewer.ZoomOf(2).times == pytest.approx(1.44)
	viewer.Key(ord("-"))
	viewer.Key(ord("_"))
	assert viewer.ZoomOf(2).times == pytest.approx(1) and not viewer.ZoomOf(2).Zoomed()
	for _ in range(5):
		viewer.Key(ord("-")) # never farther than the whole frame
	assert viewer.ZoomOf(0).times == 1.0
	# Shift 0: one frame pixel for one screen pixel (the 9 px square, 9 px wide), about what each shows
	viewer.Key(ord(")"))
	image = viewer.Compose(frames, row)
	assert all(viewer.ZoomOf(k).native for k in range(3))
	scale, origin = viewer.ZoomOf(0).Window((1024, 1280), viewer.layout.tile, viewer.layout.scale)
	assert tuple(scale) == (1, 1) and (origin == np.round(origin)).all()
	tile = image[y:y + h, x:x + w]
	X, Y = np.round(at - origin).astype(int)
	assert (tile[Y - 10:Y + 11, X - 10:X + 11] == 255).all(-1).sum(axis=1).max() == 9
	assert centroid(tile, at - origin) == pytest.approx(at - origin, abs=0.01)
	viewer.Key(ord(")")) # and off: the whole frame again, as LUC3D
	assert not any(viewer.ZoomOf(k).Zoomed() for k in range(3))
	# 0: every camera's whole frame again, as it was drawn first
	viewer.Wheel(3, x + 100, y + 100)
	viewer.current = 1
	viewer.Key(ord("v"))
	viewer.Key(ord("+"))
	viewer.Key(ord("g"))
	assert viewer.ZoomOf(0).Zoomed() and viewer.ZoomOf(1).Zoomed()
	assert viewer.Key(ord("0")) and viewer.Shown() == [0, 1, 2] # the grid stays
	viewer.current = 0 # (outlined, as at first)
	image = viewer.Compose(frames, row)
	assert not any(z.Zoomed() for z in viewer.zooms.values())
	assert (image[y:y + h, x:x + w] == whole).all()


def test_zoomed_the_frame_is_cut_before_it_is_scaled(monkeypatch):
	# A camera zoomed 4x scales a quarter of its frame's width and height: no more work than the whole frame,
	# and the same place for the same pixel
	seen = []
	warp = liveview.cv2.warpAffine
	monkeypatch.setattr(liveview.cv2, "warpAffine", lambda img, *a, **k: seen.append(img.shape) or warp(img, *a, **k))
	frame = square((640, 512)).image
	zoom = liveview.Zoom()
	tile, fit = (384, 480), (480 / 1280, 384 / 1024)
	whole = liveview.Gray(frame, tile, *zoom.Window(frame.shape, tile, fit))
	assert not seen # the whole frame: cv2.resize, 4 times as fast
	zoom.About(4, (240, 192), frame.shape, tile, fit)
	scale, origin = zoom.Window(frame.shape, tile, fit)
	near_ = liveview.Gray(frame, tile, scale, origin)
	assert seen[0][1] <= 1280 / 4 + 4 and seen[0][0] <= 1024 / 4 + 4
	assert centroid(near_) == pytest.approx(liveview.Place([640, 512], scale, origin), abs=0.1)
	assert centroid(whole) == pytest.approx(liveview.Place([640, 512], fit), abs=0.1)


# -------------------------------------------------------------- trails and occupancy

def walked(scene, frames, start, end, seconds, bad=()):
	# One mouse walking on the floor from start to end (x, y mm), learned at 30 a second; at the times
	# in a bad (from, to) s, badly triangulated
	for k in range(frames):
		t = k * seconds / frames
		centre = np.asarray(start, float) + (np.asarray(end, float) - start) * k / (frames - 1)
		row = posed([scene3d.animal(np.append(centre, 0.0), 0.0)])
		if bad and bad[0] <= t < bad[1]:
			row["reproj_px"] = 50
		scene.Learn(row, t)


def test_trails_are_where_the_animals_were_and_fade():
	cams = scene3d.rig()
	scene = liveview.Scene(cams, trail_seconds=20)
	walked(scene, 900, (-150, 0), (150, 0), 30.0, bad=(15, 17))
	plain = np.zeros(TILE + (3,), np.uint8)
	scene.Draw(plain, None, trails=False)
	img = np.zeros(TILE + (3,), np.uint8)
	scene.Draw(img, None, trails=True)
	def at(t): # where the mouse's middle was at t s, on the floor, on the tile
		x = -150 + 300 * t / 30
		middle = scene3d.animal(np.array([x, 0, 0.0]), 0.0).mean(0)
		return scene.Project(middle - ((middle - scene.Ground()) @ scene.up) * scene.up, TILE)
	def red(t): # the trail's colour (identity 0: orange) about there: its red, over the backdrop's
		x, y = np.round(at(t)).astype(int)
		return int(img[y - 2:y + 3, x - 2:x + 3, 2].max()) - liveview.BACKDROP[2]
	assert like(img[int(round(at(29.5)[1])) - 1:int(round(at(29.5)[1])) + 2,
		int(round(at(29.5)[0])) - 1:int(round(at(29.5)[0])) + 2], liveview.Color(0)).any() # the newest: its colour
	assert red(29) > red(22) > red(12) > 20 # fading with age
	for t in (5, 16): # older than 20 s: gone; badly triangulated for 2 s: a gap, not a line across it
		x, y = np.round(at(t)).astype(int)
		assert (img[y - 2:y + 3, x - 2:x + 3] == plain[y - 2:y + 3, x - 2:x + 3]).all()
	# Off (t): none
	viewer = liveview.Viewer(view_args(name()))
	assert viewer.trails and viewer.Key(ord("t")) and not viewer.trails and viewer.moved
	assert not liveview.Viewer(view_args(name(), "--trail-seconds", "0")).trails


def test_the_occupancy_counts_only_well_triangulated_animals():
	# Two mice: one well triangulated, one far off in the cameras (as false 3D from a detection outside the
	# cage): only the first one's cells are counted and lit
	cams = scene3d.rig()
	scene = liveview.Scene(cams)
	A, B = np.array([-100.0, 60, 0]), np.array([130.0, -90, 0])
	for k in range(300):
		row = posed([scene3d.animal(A, 0.0), scene3d.animal(B, 1.0)])
		row["reproj_px"][1] = 50
		if k % 2:
			row["n_views"][1], row["reproj_px"][1] = 1, 0.5 # or from one camera
		scene.Learn(row, k / 30)
	def cell(P):
		i, j = scene.occupancy.Cells(scene3d.animal(P, 0.0).mean(0)[None])
		return int(i[0]), int(j[0])
	total = scene.occupancy.total
	assert total[cell(A)] == 300 and total.sum() == 300 and total[cell(B)] == 0
	plain = np.zeros(TILE + (3,), np.uint8)
	scene.Draw(plain, None, trails=False)
	img = np.zeros(TILE + (3,), np.uint8)
	scene.Draw(img, None, trails=False, heat=True)
	o, e1, e2 = scene.occupancy.basis
	def middle(P): # its cell's middle, on the tile
		i, j = cell(P)
		k = (np.array([i, j]) + 0.5 - scene.occupancy.n) * scene.occupancy.cell
		x, y = np.round(scene.Project(o + k[0] * e1 + k[1] * e2, TILE)).astype(int)
		return slice(y - 1, y + 2), slice(x - 1, x + 2)
	assert img[middle(A)].max() > 200 # the most visited: HEAT
	assert (img[middle(B)] == plain[middle(B)]).all()
	assert (img != plain).sum() < 0.05 * img.size # and little else
	# Drawn into the background, once for each second of rows (or each view of it)
	background = scene.Background(TILE, heat=True)
	assert scene.Background(TILE, heat=True) is background
	stamp = scene.heatStamp
	for k in range(10):
		scene.Learn(posed([scene3d.animal(A, 0.0)]), 12 + k / 30)
	assert scene.heatStamp - stamp <= 2 # (once more if the floor was levelled again)
	assert scene.Background(TILE, heat=True) is not background
	# Over the last minute: the older cells' counts go
	recent = liveview.Scene(cams, heat_minutes=1)
	for k in range(30):
		recent.Learn(posed([scene3d.animal(A, 0.0)]), k / 3) # 0-10 s
	for k in range(30):
		recent.Learn(posed([scene3d.animal(B, 0.0)]), 75 + k / 3) # 75-85 s
	assert recent.occupancy.total[cell(A)] == 0 and recent.occupancy.total[cell(B)] == 30
	# o, or the panel's button, shows it; --occupancy at first
	viewer = liveview.Viewer(view_args(name()))
	assert not viewer.occupancy and viewer.Key(ord("o")) and viewer.occupancy
	assert liveview.Viewer(view_args(name(), "--occupancy")).occupancy


def test_the_occupancy_stays_where_it_was_when_the_floor_is_levelled_again():
	# up turns a little (the animals' plane): the counts go to the new floor's cells about where they were,
	# none lost, none left as holes
	cams = scene3d.rig()
	scene = liveview.Scene(cams)
	walked(scene, 600, (-150, -100), (150, 100), 20.0)
	occupancy = scene.occupancy
	before = occupancy.total.copy()
	o, e1, e2 = occupancy.basis
	turn = liveview.Unit(scene.up + [0.03, 0, 0])
	new_e1 = liveview.Unit(e1 - (e1 @ turn) * turn)
	occupancy.Rebase((o, new_e1, np.cross(turn, new_e1)))
	assert occupancy.total.sum() == pytest.approx(before.sum())
	visited = before > 0
	assert (occupancy.total[visited] > 0).mean() > 0.9


# -------------------------------------------------------------- with campy-live

# -------------------------------------------------------------- rig health and tracking quality

def test_an_identity_with_a_high_error_is_drawn_dimmed():
	# Its 3D (from a false detection outside the cage, say) is not to trust: dimmed and dashed, its label red
	cams, truth, keypoints, scores, order = mice()
	row = row_for(1, cams, truth, keypoints, scores, order)
	row["reproj_px"][2] = 234
	c, cam = 0, cams[0]
	img = np.zeros((1024, 1280, 3), np.uint8)
	liveview.DrawCamera(img, 1.0, row, c, cam, EDGES, show2d=False, lines=False, bad_px=20)
	for a in range(3):
		px = cam.Project(truth[a])
		bright = share(near(img, p, liveview.Color(a), 1) for p in px)
		dim = share(near(img, p, liveview.Dimmed(liveview.Color(a)), 1) for p in px)
		if a == 2:
			assert bright < 0.1 and dim > 0.9
		else:
			assert bright > 0.9
	assert like(img, liveview.WARN).sum() > 50 # its label: "#2  bad 3D: 234 px"
	# Dashed: along an edge, gaps between the dashes
	u, v = (cam.Project(truth[2][i]) for i in EDGES[0])
	along = [near(img, u + (v - u) * k / 40, liveview.Dimmed(liveview.Color(2)), 0) for k in range(8, 33)]
	assert 0.2 < share(along) < 0.95
	# With --bad-px 0, none is dimmed
	img[:] = 0
	liveview.DrawCamera(img, 1.0, row, c, cam, EDGES, show2d=False, lines=False, bad_px=0)
	assert share(near(img, p, liveview.Color(2), 1) for p in cam.Project(truth[2])) > 0.9
	assert not like(img, liveview.WARN).any()
	# In the 3D tile too
	scene = liveview.Scene(cams)
	tile = np.zeros(TILE + (3,), np.uint8)
	scene.Draw(tile, row, EDGES, bad_px=20)
	assert like(tile, liveview.Color(2)).sum() < 5 < like(tile, liveview.Dimmed(liveview.Color(2))).sum()
	assert like(tile, liveview.Color(0)).sum() > 50 and like(tile, liveview.WARN).sum() > 50


def test_the_view_dims_by_the_last_half_second_not_one_row():
	# One bad row amid good ones is not dimmed, one good row amid bad ones stays dimmed: the dimming does not
	# blink (2026-10-20's recordings crossed --bad-px 100-180 times a minute, row by row)
	cams, truth, keypoints, scores, order = mice()
	viewer, frames = three_cameras(cams, None)
	viewer.tracking = liveview.livehealth.Tracking(3, 30.0, 20.0)
	def shown(n, error):
		row = row_for(n, cams, truth, keypoints, scores, order)
		row["reproj_px"][2] = error
		viewer.tracking.Add(row)
		image = viewer.Compose(frames, row)
		red = sum(like(tile_of(viewer, image, c), liveview.WARN).sum() for c in range(3))
		return row, red
	for n in range(1, 31):
		shown(n, 5.0)
	row, red = shown(31, 234.0)
	assert liveview.Bad(row, 20) == {2: 234.0} # the row alone: bad
	assert viewer.Dimmed(row) == {} and red == 0 # the last half second: good
	for n in range(32, 61):
		shown(n, 234.0)
	row, red = shown(61, 5.0)
	assert liveview.Bad(row, 20) == {}
	assert viewer.Dimmed(row) == {2: 234.0} and red > 50 # dimmed still, its label "#2  bad 3D: 234 px" in red
	assert "#2: from 3 cameras, reprojection 5.0 px; median over 0.5 s 234 px: above 20 px, drawn dimmed" in \
		" ".join(text for text, _ in viewer.PanelText(row))
	# A row the tracking did not take: the row alone; --bad-px 0: none
	other = row_for(999, cams, truth, keypoints, scores, order)
	other["reproj_px"][1] = 50
	assert viewer.Dimmed(other) == {1: 50.0}
	viewer.args.bad_px = 0
	assert viewer.Dimmed(row) == {} and viewer.Dimmed(other) == {}


def paced(writers, frames, fps, host_offset=None, skip=None, step=None):
	# Frames 1..frames into each camera's ring at fps, as campy writes them (host_offset: {camera: ns};
	# skip: (camera, frame) never written), calling step() after each. Returns how late (s) the latest frame was
	# written after its time: on a busy computer this thread can be held up, and its frames are then really late
	period = 1.0 / fps
	start = time.perf_counter()
	late = 0.0
	for n in range(1, frames + 1):
		while time.perf_counter() < start + n * period:
			time.sleep(0.0005)
		late = max(late, time.perf_counter() - (start + n * period))
		host = clock.HostNs()
		for c, w in enumerate(writers):
			if skip != (c, n):
				w.Write(np.full(w.ring.shape[:2], 60, np.uint8), n, host + (host_offset or {}).get(c, 0), n * period)
		if step:
			step()
	return late


def warmed_up(rings):
	# A viewer's first view takes 15-30 ms more than the next ones: OpenCV loads its font at the first text it
	# measures, and readies its colour conversion at the first frame it converts. campy-live-view does that in its own
	# process, but a test that calls viewer.Step from its frame-writing loop would write its next frame that much
	# late. So a throwaway viewer draws one view first, on rings of its own
	prefix = name()
	writer = rings(livefeed.RingName(prefix, 0), (64, 80), np.uint8, slots=8, frameRate=100.0, cameraName="Camera0")
	writer.Write(np.full(writer.ring.shape[:2], 60, np.uint8), 1, clock.HostNs(), 0.01)
	viewer = liveview.Viewer(view_args(prefix))
	try:
		viewer.Check()
		viewer.lastRow = time.monotonic() - 1
		assert viewer.Step() is not None
	finally:
		viewer.Close()


def tile_of(viewer, image, c):
	_, y, x, h, w = [cell for cell in viewer.cells if cell[0] == c][0]
	return image[y:y + h, x:x + w]


@pytest.mark.alone
@pytest.mark.parametrize("problem", ["ahead", "gap"])
def test_a_camera_one_frame_off_or_with_a_gap_is_warned_of_on_its_tile(rings, problem):
	# Real rings, written at 100 fps: camera 2 a frame ahead (its host times 10 ms early, as a camera
	# left grabbing after a double Ctrl+C was on 2026-10-20), or camera 1's frame 30 never in its feed
	# This test writes the frames from a loop timed to 100 fps. On a busy computer (a CI runner running other tests
	# beside it) that loop can be held up for more than a frame: its frames are then late, and the viewer rightly
	# says LATE on every tile. Such a run says nothing about what this test checks, so it is done again on fresh
	# rings (at most 3 runs); the assertions below hold on a run whose frames all came on time.
	# It runs alone (not on pytest-xdist's workers): on GitHub's Windows runner (2 cores, 4 threads) beside 3 other
	# workers, the loop was held up 10-32 ms in all 3 runs now and then (2026-11-08/09), and beside 4 busy processes
	# in every run. And the viewer draws one view before the loop starts, so that its first view's extra time doesn't
	# make the loop's second frame late (it did, by 13-17 ms on the Windows runner, in each new process's first run)
	warmed_up(rings)
	for attempt in range(3):
		prefix = name()
		writers = [rings(livefeed.RingName(prefix, c), (64, 80), np.uint8, slots=8, frameRate=100.0,
			cameraName="Camera{}".format(c)) for c in range(3)]
		viewer = liveview.Viewer(view_args(prefix))
		try:
			viewer.Check()
			viewer.lastRow = time.monotonic() - 1 # no results: the frames alone
			late = paced(writers, 60, 100.0, host_offset={2: -10_000_000} if problem == "ahead" else None,
				skip=(1, 30) if problem == "gap" else None, step=viewer.Step)
		except BaseException:
			viewer.Close()
			raise
		if late < 0.01 or attempt == 2:
			break
		viewer.Close()
	try:
		viewer.rig.Sample(viewer.readers)
		image = viewer.Compose(viewer.Read(60), None)
		warned = 2 if problem == "ahead" else 1
		said = "frames up to {:.0f} ms late; the viewer says {}".format(late * 1e3, viewer.Alerts())
		for c in range(3):
			red = like(tile_of(viewer, image, c), liveview.WARN).sum()
			assert (red > 200) if c == warned else (red == 0), said # its mark, and a red frame round it
		alerts = [text for text, color in viewer.Alerts()]
		assert len(alerts) == 1 and all(color == liveview.WARN for _, color in viewer.Alerts())
		if problem == "ahead":
			assert alerts[0].startswith("Camera2: 1 frame ahead of the other cameras")
			assert viewer.rig.Status().cameras[2].frames_off == 1
		else:
			assert alerts[0] == "Camera1: 1 frame number missing from its feed in the last 10 s"
		status = viewer.rig.Status()
		assert all(abs(s.fps - 100) < 10 for s in status.cameras)
		summary = viewer.Summary(1.0)
		assert [r["camera"] for r in summary["rig"]] == ["Camera0", "Camera1", "Camera2"]
		assert summary["rig"][1]["gaps"] == (1 if problem == "gap" else 0)
		assert summary["rig_read_ms"]["p50"] < 1
	finally:
		viewer.Close()


def test_the_tracking_strip_shows_each_identitys_last_10_s():
	cams, truth, keypoints, scores, order = mice()
	viewer, frames = three_cameras(cams, None)
	viewer.tracking = liveview.livehealth.Tracking(3, 30.0, 20.0)
	viewer.results, viewer.lastRow = object(), time.monotonic()
	for n in range(1, 301):
		row = row_for(n, cams, truth, keypoints, scores, order)
		row["reproj_px"][1] = 15 # fair
		if n > 150:
			row["reproj_px"][2] = 234 # bad, the last 5 s
		if n <= 150:
			row["n_views"][0] = 2 # from 2 of the 3 cameras, the first 5 s
		viewer.tracking.Add(row)
	strips = viewer.Strips(600)
	step = liveview.STRIP_H + 6
	sw = 600 - liveview.STRIP_LABEL
	def strip(a):
		return strips[a * step + 2:a * step + 2 + liveview.STRIP_H, liveview.STRIP_LABEL:]
	assert like(strip(0), liveview.FINE).all(0)[sw // 2:].all() # all its height: 3 cameras
	assert not like(strip(0)[:3], liveview.FINE)[:, :sw // 2 - 5].any() # lower: 2 cameras
	assert like(strip(1), liveview.FAIR).all()
	assert like(strip(2)[:, sw // 2 + 5:], liveview.WARN).all() and like(strip(2)[:, :sw // 2 - 5], liveview.FINE).all()
	# The warnings, at the top of the panel, in red
	alerts = viewer.Alerts()
	assert [text.split(":")[0] for text, _ in alerts] == ["Good 3D for 2 of 3 animals", "#2's error, 234 px, is far above the others' (8 px)"] # the median of 0.5 and 15
	image = viewer.Compose(frames, row)
	y, x, h, w = viewer.layout.panel
	assert like(image[y:y + h, x:x + w], liveview.WARN).sum() > 500
	assert "above 20 px, drawn dimmed" in " ".join(text for text, _ in viewer.PanelText(row))
	# The recording over: no strip (its last 10 s are not now's), until the next recording's feed
	viewer.ended = True
	assert viewer.Strips(600) is None


def test_campy_live_publishes_every_row_it_logs(tmp_path, monkeypatch):
	# Read as campy-live makes them, the rows in shared memory are the rows of
	# its log, with what the view needs to draw them
	args, truth, order = seeing(tmp_path, monkeypatch)
	prefix = name()
	got, description = {}, {}
	done = threading.Event()

	def Read():
		results = None
		while not done.is_set() or results is not None:
			if results is None:
				try:
					results = liveresults.Results(liveresults.RingName(prefix))
					description.update(results.description)
					after = 0
				except (OSError, ValueError): # not there, or being made
					time.sleep(0.001)
					continue
			latest = results.Latest()
			for n in range(after + 1, latest + 1):
				row = results.Read(n)
				assert row is not None, "row {} replaced before it was read".format(n)
				got[n] = row
			after = latest
			if results.Ended():
				results.Close()
				results = None
				done.set()
			time.sleep(0.0005)

	reader = threading.Thread(target=Read, daemon=True)
	reader.start()
	out = str(tmp_path / "live3d")
	try:
		assert run_live(prefix, out, args, frames=120, rate=100) == 0
	finally:
		done.set()
		reader.join(10)
	rows = np.load(out + ".npy")
	assert sorted(got) == list(range(1, len(rows) + 1))
	assert [got[n].tobytes() for n in sorted(got)] == [r.tobytes() for r in rows]
	assert description["rings"] == [livefeed.RingName(prefix, c) for c in range(3)]
	assert description["calibration"] == os.path.abspath(str(tmp_path / "calibration.toml"))
	assert description["calibration_names"] == ["top", "left", "right"] and description["animals"] == 3
	summary = json.load(open(out + ".json"))
	assert summary["results_feed"] == liveresults.RingName(prefix)


def test_campy_live_without_the_results_feed(tmp_path, monkeypatch):
	args, truth, order = seeing(tmp_path, monkeypatch)
	prefix = name()
	made = []
	publisher = liveresults.Publisher.__init__
	monkeypatch.setattr(liveresults.Publisher, "__init__", lambda *a, **k: made.append(1) or publisher(*a, **k))
	out = str(tmp_path / "live3d")
	assert run_live(prefix, out, args + ["--results-feed", "off"]) == 0
	assert made == [] and json.load(open(out + ".json"))["results_feed"] is None


def small_seeing(tmp_path, monkeypatch, s=0.25):
	# test_livefeed's seeing, with the rig's cameras at s times the size, as the
	# frames recorded by record(): the 3D falls on them
	cams = [scaled(c, s) for c in scene3d.rig()]
	names = ["top", "left", "right"]
	with open(tmp_path / "calibration.toml", "w") as f:
		for i, (cam, label) in enumerate(zip(cams, names)):
			f.write('[cam_{}]\nname = "{}"\nmatrix = {}\ndistortions = {}\nrotation = {}\ntranslation = {}\n\n'
				.format(i, label, cam.K.tolist(), cam.dist.tolist(), cam.R.tolist(), cam.t.tolist()))
	truth = scene3d.scene(1, n=3)[0]
	keypoints, scores, order = scene3d.observe(cams, truth, np.random.default_rng(0), noise=0.2, drop_node=0.0,
		instances=5)

	class Seeing(live.NoModel):
		instances, nodes, edges = 5, truth.shape[1], EDGES

		def __init__(self, args, n_frames, shape):
			pass

		def Predict(self, frames):
			return {"keypoints": keypoints, "peak_vals": scores, "centroids": keypoints[:, :, 0]}

	monkeypatch.setitem(live.MODELS, "seeing", Seeing)
	return ["--model", "seeing", "--report-sec", "0", "--wait-sec", "30", "--animals", "3", "--calibration",
		str(tmp_path / "calibration.toml"), "--calibration-names", ",".join(names)]


def record(prefix, frames, rate, delay, shape=(256, 320)):
	# 3 cameras' frames of shape, gray, into the feed: 32 slots, for a slow test runner
	time.sleep(delay)
	writers = [livefeed.RingWriter(livefeed.RingName(prefix, c), shape, np.uint8, slots=32, frameRate=rate, camera=c,
		cameraName="Camera{}".format(c)) for c in range(3)]
	try:
		start = time.perf_counter()
		for n in range(1, frames + 1):
			while time.perf_counter() < start + n / rate:
				time.sleep(0.0002)
			for w in writers:
				w.Write(np.full(shape, 60, np.uint8), n, clock.HostNs(), n / rate)
	finally:
		for w in writers:
			w.Close()


def test_the_view_of_campy_live_as_it_runs(tmp_path, monkeypatch):
	# campy-live-view beside campy-live, without a window: it ends with the
	# recording, has drawn campy-live's results on their frames, and saved
	# views in which every mouse's 3D is drawn in its identity's colour
	args = small_seeing(tmp_path, monkeypatch)
	prefix = name()
	png = tmp_path / "views"
	codes = []
	view = threading.Thread(target=lambda: codes.append(liveview.Run(view_args(prefix, "--png", str(png),
		"--png-every", "10", "--size", "800x700", "--summary", str(tmp_path / "view.json")))))
	view.start()
	feed = threading.Thread(target=record, args=(prefix, 200, 100, 1.0))
	feed.start()
	try:
		assert live.Run(live.ParseArgs(["--cameras", "3", "--name", prefix, "--out", str(tmp_path / "live3d")]
			+ args)) == 0
	finally:
		feed.join()
		view.join(30)
	assert codes == [0]
	summary = json.load(open(tmp_path / "view.json"))
	# At least 10 of campy-live's results drawn over the 2 s recording (5 a second, the newest each time): it keeps
	# following campy-live, and draws none whose frames were gone. Not more than 20: on GitHub's Windows runner
	# beside 3 other test workers a view took 63-71 ms to draw (p50), and it drew exactly 20 (2026-11-06 and 11-09)
	assert summary["results_drawn"] >= 10 and summary["results_gone"] == 0, summary
	assert summary["draw_3d_ms"]["p50"] > 0 # with the 3D tile
	saved = sorted(os.listdir(png))
	assert saved and all(f.startswith("view_") and f.endswith(".png") for f in saved)
	image = cv2.imread(str(png / saved[-1]))
	for a in range(3):
		assert like(image, liveview.Color(a)).sum() > 100


# -------------------------------------------------------------- the c key: campy-live's CPUs

def test_the_c_key_moves_campy_live_on_and_off_the_performance_cores(monkeypatch):
	from campy import cpus
	viewer = liveview.Viewer(view_args(name()))
	assert viewer.CpusOn() is None # no campy-live yet: nothing to move, no button
	viewer.Key(ord("c"))
	assert "No CPUs to move" in viewer.cpusSaid
	moves = []

	class Placement:
		on = False

		def __init__(self, live=None, campy=(), avoid=()):
			self.live, self.campy, self.cores = live, campy, {"performance": [0, 1], "efficiency": [2, 3]}
			self.avoid = avoid

		def Available(self):
			return self.live is not None

		def IsOn(self):
			return Placement.on

		def Set(self, on):
			Placement.on = on
			moves.append((self.live, on))
			return "moved"

	monkeypatch.setattr(cpus, "Placement", Placement)
	monkeypatch.setattr(cpus, "Hybrid", lambda: {"performance": [0, 1], "efficiency": [2, 3]})
	viewer.results, viewer.description = object(), {"pid": 1234}
	assert viewer.CpusOn() is False
	assert viewer.Key(ord("c")) and moves == [(1234, True)] and viewer.CpusOn() is True
	assert viewer.Key(ord("c")) and moves[-1] == (1234, False)
	# The panel says where it runs, and how fast campy-live goes
	now = time.monotonic()
	viewer.inference.extend([(now, 11.0), (now, 13.0)])
	text, color = viewer.CpusText()
	assert text.startswith("CPUs (c): campy-live and campy-acquire on any CPU")
	assert "inference p50 12.0" in text
	Placement.on = True
	assert "on the performance cores (0-1) at high priority" in viewer.CpusText()[0]
	# campy-live's results say its GPU's interrupt CPU: kept off it both ways
	viewer.description = {"pid": 1234, "gpu_interrupt_cpus": [1]}
	assert viewer.Placement().avoid == [1]
	assert "on the performance cores (0) at high priority" in viewer.CpusText()[0]
	Placement.on = False
	assert "on any CPU but CPU 1, its GPU's interrupt CPU, at normal priority" in viewer.CpusText()[0]


def test_a_trails_colour_is_luc3ds_shade_of_its_identitys():
	orange = liveview.Color(0)
	assert liveview.TrailColor(orange, liveview.TRAIL_SHADES["normal"], 0) == orange
	assert liveview.TrailColor(orange, liveview.TRAIL_SHADES["dark"], 0) == tuple(round(0.6 * v) for v in orange)
	assert liveview.TrailColor(orange, liveview.TRAIL_SHADES["dark"], 1) == tuple(round(0.6 * 0.55 * v) for v in orange)
	light = liveview.TrailColor(orange, liveview.TRAIL_SHADES["light"], 0)
	assert all(v >= o for v, o in zip(light, orange)) and light[0] > orange[0] # toward white
	assert [liveview.TrailFrames(s, 30) for s, _ in liveview.CAMERA_TRAILS] == [0, 8, 15, 30, 60]
	assert liveview.TrailFrames(0.25, None) == 8 and liveview.TrailFrames(2, 300) == 500


def test_the_cameras_tiles_have_luc3ds_node_trails():
	# The mice walking along x: on each camera's tile, each node's path over the last quarter second (8 rows at
	# 30 fps, and the one shown), in its identity's hue, darker (LUC3D's dark shade), under the skeletons
	cams, truth, keypoints, scores, order = mice()
	viewer, frames = three_cameras(cams, None)
	viewer.cameraTrails.fps = 30.0
	viewer.show2d = False # the reprojections' trails (the 2D stands still here)
	step = np.array([20.0, 0, 0]) # mm a row: 15 rows ago, well behind a mouse (about 100 mm long) and its trail
	rows = [row_for(n, cams, truth + n * step, keypoints, scores, order) for n in range(1, 21)]
	for row in rows:
		viewer.cameraTrails.Add(row)
	assert len(viewer.cameraTrails.rows) == 9
	viewer.trails = False
	plain = viewer.Compose(frames, rows[-1]).astype(int)
	viewer.trails = True
	image = viewer.Compose(frames, rows[-1]).astype(int)
	# The trails' drawing time: the median of 7 draws (one alone can be held up on a busy computer)
	for _ in range(6):
		viewer.Compose(frames, rows[-1])
	assert len(viewer.cameraTrailMs) == 7 and viewer.Summary(1.0)["camera_trails_ms"]["p50"] < 20, \
		list(viewer.cameraTrailMs)
	for c in range(3):
		tile, before = tile_of(viewer, image, c), tile_of(viewer, plain, c)
		moved = np.abs(tile - before).sum(-1) > 0
		assert moved.sum() > 100
		pixels = tile[moved].astype(float)
		assert pixels.max() <= 0.6 * 255 + 1 # dark: at most 0.6 of the identity's colour
		_, y0, x0, h, w = [cell for cell in viewer.cells if cell[0] == c][0]
		scale, origin = viewer.ZoomOf(c).Window(frames[c].image.shape, viewer.layout.tile, viewer.layout.scale)
		for a in range(3):
			# Along its path: where its nodes were 4 rows ago; not where they were 19 rows ago (too old)
			def At(n):
				p = liveview.Place(liveview.Project(cams[c], (truth + n * step)[a]), scale, origin)
				return [(int(round(x)), int(round(y))) for x, y in p if 0 <= x < w and 0 <= y < h]
			hue = np.asarray(liveview.Color(a), float)
			def Hued(points):
				near = [tile[max(0, y - 2):y + 3, max(0, x - 2):x + 3][moved[max(0, y - 2):y + 3, max(0, x - 2):x + 3]]
					for x, y in points]
				near = np.concatenate([n for n in near if len(n)] or [np.zeros((0, 3))]).astype(float)
				cos = near @ hue / (np.linalg.norm(near, axis=1) * np.linalg.norm(hue) + 1e-9)
				return int((cos > 0.97).sum())
			assert Hued(At(16)) > 5
			assert Hued(At(1)) == 0
	# The predictions' trails, with d (here without the reprojections: p off): each identity's detections
	viewer.show2d, viewer.show3d = True, False
	viewer.cameraTrails.Clear()
	walked = [row_for(n, cams, truth, keypoints + n * np.array([15.0, 0]), scores, order) for n in range(1, 21)]
	for row in walked:
		viewer.cameraTrails.Add(row)
	viewer.trails = False
	still = viewer.Compose(frames, walked[-1]).astype(int)
	viewer.trails = True
	walking = viewer.Compose(frames, walked[-1]).astype(int)
	for c in range(3):
		moved = np.abs(tile_of(viewer, walking, c) - tile_of(viewer, still, c)).sum(-1) > 0
		assert moved.sum() > 100 and tile_of(viewer, walking, c)[moved].max() <= 0.6 * 255 + 1
	viewer.show2d, viewer.show3d = False, True
	viewer.cameraTrails.Clear()
	for row in rows:
		viewer.cameraTrails.Add(row)
	# Off with t (the 3D view's trails), or at 0 s: the cameras' tiles as without
	def Tiles(image):
		return [tile_of(viewer, image, c) for c in range(3)]
	viewer.trails = False
	assert all((a == b).all() for a, b in zip(Tiles(viewer.Compose(frames, rows[-1]).astype(int)), Tiles(plain)))
	viewer.trails, viewer.cameraTrails.seconds = True, 0
	assert all((a == b).all() for a, b in zip(Tiles(viewer.Compose(frames, rows[-1]).astype(int)), Tiles(plain)))


def test_the_3d_view_starts_with_the_cage_and_every_camera_in_it():
	# Reset (and the view at first): from the cameras' side, as near as shows the cage (where the poses are) and
	# every camera's frustum, below the tile's two lines of text, its middle in the room's
	cams, truth, keypoints, scores, order = mice()
	scene = liveview.Scene(cams)
	for points in [truth + [k, 0, 0] for k in range(200)]: # walked about: the floor levelled, the view again
		scene.Learn(posed(points))
	h, w = TILE
	for _ in range(2):
		frustums = scene.Project(np.vstack([scene.Frustum(cam) for cam in cams]), TILE)
		poses = scene.Project(truth.reshape(-1, 3), TILE)
		for px in (frustums, poses):
			assert np.isfinite(px).all()
			assert (px[:, 0] >= 0.04 * w - 1).all() and (px[:, 0] <= 0.96 * w + 1).all()
			assert (px[:, 1] >= 0.12 * h - 1).all() and (px[:, 1] <= 0.95 * h + 1).all()
		# As near as that: nearer, something would be out of the room
		scene.Zoom(1)
		px = scene.Project(np.vstack([scene.Frustum(cam) for cam in cams] + [truth.reshape(-1, 3)]), TILE)
		assert ((px < [0.04 * w, 0.12 * h]) | (px > [0.96 * w, 0.95 * h])).any()
		scene.Orbit(150, -40)
		scene.Reset() # back to it


def test_frame_numbers_have_thousands_separators_and_their_time():
	# "frame 9,149  0:05:04.93": the time into the recording, as the panel's "Recording" counts it (from the first
	# frame's host time), or from the frame number at the frame rate until the rig has seen the camera's frames
	assert liveview.FrameText(9149) == "frame 9,149"
	assert liveview.FrameText(9149, 304.93) == "frame 9,149  0:05:04.93"
	assert liveview.Clock(3725.5) == "1:02:05.50"
	rig = liveview.livehealth.Rig(["Camera0", "Camera1"], 30.0)
	viewer = types.SimpleNamespace(rig=rig)
	frame = types.SimpleNamespace(frameNumber=9149, hostTime=0)
	assert liveview.Viewer.FrameTime(viewer, 0, frame) == pytest.approx(9148 / 30) # no frames seen yet
	rig.feeds[1].first = (11, 5_000_000_000) # its first frame seen: frame 11, at host 5 s
	frame = types.SimpleNamespace(frameNumber=9149, hostTime=5_000_000_000 + 304_600_000_000)
	assert liveview.Viewer.FrameTime(viewer, 1, frame) == pytest.approx(304.6 + 10 / 30)
	assert liveview.Viewer.FrameTime(types.SimpleNamespace(rig=None), 0, frame) is None
	assert liveview.MarkText({"number": 3, "time": "2026-10-21 16:46:27.532", "frame": 12444, "event": "mark",
		"note": ""}).startswith("3 at 16:46:27, frame 12,444")


# -------------------------------------------------------------- a camera unplugged

SHAPE = (240, 320) # frames large enough that a tile's corner is clear of its text


def three_feeds(rings, frames, slots=8):
	# 3 cameras' rings, frames 1..frames written; camera c's frame n all of value 10 n + c
	prefix = name()
	writers = [rings(livefeed.RingName(prefix, c), SHAPE, np.uint8, slots=slots, frameRate=30.0,
		cameraName="Camera{}".format(c)) for c in range(3)]
	def Write(n, cameras=(0, 1, 2)):
		for c in cameras:
			writers[c].Write(np.full(SHAPE, (10 * n + c) % 256, np.uint8), n, 1000 * n)
	for n in range(1, frames + 1):
		Write(n)
	return prefix, writers, Write


def frame_value(viewer, image, c):
	# The value of a pixel of camera c's frame in its tile: clear of its text and outline
	tile = tile_of(viewer, image, c)
	return int(tile[tile.shape[0] - 8, 8, 0])


def test_one_camera_unplugged_leaves_the_others_shown_and_says_so(rings, monkeypatch):
	# A camera's feed ends (unplugged: its camera process closes its ring) while the others record on. The view
	# used to call that the recording's end and stop drawing every camera (2026-11-12). Now the others are shown
	# on, the lost camera's tile says CAMERA LOST over its last frame, dimmed, and the panel says so in red
	monkeypatch.setattr(liveview, "LOST_AFTER_S", 0.0)
	prefix, writers, Write = three_feeds(rings, 10)
	viewer = liveview.Viewer(view_args(prefix))
	try:
		viewer.Check()
		viewer.lastRow = time.monotonic() - 1 # no results: the frames alone
		writers[1].Close() # camera 1 unplugged at its frame 10
		for n in range(11, 31):
			Write(n, (0, 2))
		viewer.Check()
		assert viewer.readers is not None and not viewer.ended # not the recording's end
		assert viewer.lost == {1: 10}
		viewer.lastRaw = 0
		image, frame, row = viewer.Step()
		assert frame == 30 and row is None # the newest frame of the cameras still recording
		assert frame_value(viewer, image, 0) == 300 % 256 and frame_value(viewer, image, 2) == 302 % 256
		assert frame_value(viewer, image, 1) == 101 // 3 # its last frame, dimmed: not passed off as live
		assert like(tile_of(viewer, image, 1), liveview.WARN).sum() > 200 # its mark, and a red frame round it
		# (Frames written here all at once make the others' rates differ by a few %: only the loss is checked)
		alerts = [text for text, _ in viewer.Alerts() if "camera lost" in text]
		assert len(alerts) == 1 and alerts[0].startswith("Camera1: camera lost, its live feed ended at its frame 10 "
			"while the other cameras record on")
		assert [s.problems[0][0] if s.gone else None for s in viewer.rig.Status().cameras] == [None, "CAMERA LOST", None]
		assert "Camera1 lost" in viewer.RigText()[0]
		# Frames go on coming from the others, and are drawn
		for n in range(31, 41):
			Write(n, (0, 2))
		viewer.lastRaw = 0
		image, frame, row = viewer.Step()
		assert frame == 40 and frame_value(viewer, image, 0) == 400 % 256
		# Single view of the lost camera: its last frame, said lost
		viewer.Key(ord("2"))
		viewer.lastRaw = 0
		image, frame, row = viewer.Step()
		assert viewer.Shown() == [1] and frame == 10
		# Every camera's feed ended: now that is the recording's end
		writers[0].Close()
		writers[2].Close()
		viewer.Check()
		assert viewer.ended and viewer.readers is None and viewer.lost == {}
	finally:
		viewer.Close()


def test_feeds_ending_together_are_the_recordings_end_not_a_camera_lost(rings):
	# As a recording stops, the cameras' feeds end a few ms apart: none is called lost meanwhile
	prefix, writers, Write = three_feeds(rings, 10)
	viewer = liveview.Viewer(view_args(prefix))
	try:
		viewer.Check()
		writers[0].Close()
		viewer.Check() # within LOST_AFTER_S of its end
		assert viewer.lost == {} and not viewer.ended
		writers[1].Close()
		writers[2].Close()
		viewer.Check()
		assert viewer.ended and viewer.lost == {}
	finally:
		viewer.Close()


def test_a_stalled_camera_does_not_hold_the_others_frames_back(rings):
	# Camera 2 stops sending (its trigger cable out, say) but its feed hasn't ended: the frames alone used to be
	# frame min(newest) of every camera, gone from the others' rings once camera 2 was a ring's length behind,
	# so nothing was drawn. Now the others show their newest, and camera 2 its own
	prefix, writers, Write = three_feeds(rings, 10)
	viewer = liveview.Viewer(view_args(prefix))
	try:
		viewer.Check()
		viewer.lastRow = time.monotonic() - 1
		for n in range(11, 31):
			Write(n, (0, 1))
		viewer.lastRaw = 0
		image, frame, row = viewer.Step()
		assert frame == 30
		assert [frame_value(viewer, image, c) for c in range(3)] == [300 % 256, 301 % 256, 102]
		assert viewer.lost == {} # stalled, not lost: its badge says NO FRAMES once it lasts
		# Within a ring's length of the others: the same frame number on every camera, as before
		Write(31)
		viewer.lastRaw = 0
		image, frame, row = viewer.Step()
		assert frame == 31 and [frame_value(viewer, image, c) for c in range(3)] == [310 % 256, 311 % 256, 312 % 256]
	finally:
		viewer.Close()


def test_campy_lives_rows_without_the_lost_camera_are_drawn_on_the_others(rings, monkeypatch):
	# campy-live tracks on with the cameras left: its rows give the lost camera's frame as -1 (left out of the set)
	monkeypatch.setattr(liveview, "LOST_AFTER_S", 0.0)
	cams, truth, keypoints, scores, order = mice()
	prefix, writers, Write = three_feeds(rings, 10)
	publisher = liveresults.Publisher(liveresults.RingName(prefix), live.RowType(3, 3, truth.shape[1], 3),
		cameras=["Camera0", "Camera1", "Camera2"], rings=[livefeed.RingName(prefix, c) for c in range(3)],
		edges=EDGES, animals=3)
	try:
		viewer = liveview.Viewer(view_args(prefix))
		viewer.Check()
		writers[2].Close()
		for n in range(11, 21):
			Write(n, (0, 1))
		viewer.Check()
		assert viewer.lost == {2: 10} and viewer.readers is not None
		row = row_for(20, cams, truth, keypoints / 16, scores, order)
		row["cam_frame"] = [20, 20, -1]
		publisher.Write(row)
		image, frame, got = viewer.Step()
		assert frame == 20 and got is not None
		assert frame_value(viewer, image, 0) == 200 and frame_value(viewer, image, 2) == 102 // 3
		viewer.Close()
	finally:
		publisher.Close()


def test_a_view_opened_after_a_camera_was_unplugged_shows_the_others(rings, monkeypatch):
	# The view (re)opened mid-recording, camera 1's ring gone: it used to wait for it for ever. Once the others
	# have had frames for MISSING_S, it shows them, and camera 1 as lost (a black tile)
	monkeypatch.setattr(liveview, "MISSING_S", 0.0)
	prefix, writers, Write = three_feeds(rings, 10)
	writers[1].Close()
	viewer = liveview.Viewer(view_args(prefix))
	try:
		viewer.Check()
		viewer.Check()
		assert viewer.readers is not None and isinstance(viewer.readers[1], liveview.GoneReader)
		assert viewer.lost == {1: 0}
		viewer.lastRow = time.monotonic() - 1
		viewer.lastRaw = 0
		image, frame, row = viewer.Step()
		assert frame == 10 and frame_value(viewer, image, 0) == 100 and frame_value(viewer, image, 1) == 0
		assert any(text.startswith("{}: camera lost".format(livefeed.RingName(prefix, 1))) for text, _ in viewer.Alerts())
	finally:
		viewer.Close()


def test_a_view_waits_for_cameras_still_starting(rings):
	# As a recording starts, the cameras' rings come one by one: within MISSING_S the view waits for every one
	prefix = name()
	writer = rings(livefeed.RingName(prefix, 0), (64, 80), np.uint8, slots=8)
	writer.Write(np.zeros((64, 80), np.uint8), 1, 1000)
	viewer = liveview.Viewer(view_args(prefix))
	try:
		viewer.Check()
		assert viewer.readers is None and viewer.missingSince is not None
	finally:
		viewer.Close()


def test_a_camera_campy_waits_for_is_lost_at_once_and_shown_again_when_back(rings):
	# cameraReconnect: the camera process marks its ring LOST (not ended) while it waits for the camera; the view says
	# CAMERA LOST at once, and shows its frames again when it is plugged back in and they come
	prefix, writers, Write = three_feeds(rings, 10)
	viewer = liveview.Viewer(view_args(prefix))
	try:
		viewer.Check()
		viewer.lastRow = time.monotonic() - 1
		writers[1].Lost()
		for n in range(11, 21):
			Write(n, (0, 2))
		viewer.Check()
		assert viewer.lost == {1: 10} and not viewer.ended
		assert "campy waits for it" in viewer.rig.gone[1]
		viewer.lastRaw = 0
		image, frame, row = viewer.Step()
		assert frame == 20 and frame_value(viewer, image, 1) == 101 // 3
		# Plugged back in: its frames go on, numbered as the others'
		for n in range(21, 31):
			Write(n)
		assert writers[1].ring.Get("state") == livefeed.RECORDING
		viewer.Check()
		assert viewer.lost == {} and viewer.rig.gone == {}
		viewer.lastRaw = 0
		image, frame, row = viewer.Step()
		assert frame == 30 and [frame_value(viewer, image, c) for c in range(3)] == [300 % 256, 301 % 256, 302 % 256]
	finally:
		viewer.Close()
