"""
campy-live-view's cage: drawn by clicking a box's floor corners in the cameras, moved, removed, and found where
campy-live says it is. Moved from campy's tests/test_cage.py, whose 3D cage tests stay in campy.
"""

import json, os, time, types
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from campy import defaults, pose3d
import test_pose3d as scene3d
from test_cage import BOX, clicks_of, write_calibration # campy's tests (tests/conftest.py)


def drawn_view(tmp_path):
	from test_liveview import mice, row_for, three_cameras, cv2 # noqa: F401 (cv2: skips without OpenCV)
	cams, truth, keypoints, scores, order = mice()
	row = row_for(5, cams, truth, keypoints, scores, order)
	viewer, frames = three_cameras(cams, row)
	viewer.cagePath, viewer.cageUsed = str(tmp_path / "calibration.cage.json"), True
	viewer.Compose(frames, row) # the tiles' places, for the clicks
	return viewer, frames, row, cams


def click(viewer, c, X, button="left", release=True):
	# A click on camera c's tile where it shows the world point X (release False: the button held)
	from luc3d_live import liveview
	cell = [cell for cell in viewer.cells if cell[0] == c][0]
	scale, origin = viewer.Window(c)
	x, y = liveview.Place(viewer.calibration[c].Project(np.asarray(X, float)), scale, origin)
	key = viewer.Press(int(round(cell[2] + x)), int(round(cell[1] + y)), button)
	if release:
		viewer.Release()
	return key


def test_the_cage_is_made_from_its_floors_corners_clicked_in_the_cameras(tmp_path):
	viewer, frames, row, cams = drawn_view(tmp_path)
	from luc3d_live import liveview
	from test_liveview import like
	assert viewer.Key(ord("k")) and viewer.drawing == {}
	assert viewer.CageText()[0][0].startswith("Drawing the cage")
	assert viewer.Key(ord("]")) and viewer.cageHeight == 210
	for c in range(3):
		for k, X in enumerate(BOX):
			if (c, k) == (2, 2):
				click(viewer, c, X, "right") # camera 2 does not see corner 3
			else:
				click(viewer, c, X)
	assert len(viewer.draft[0]) == 4 and viewer.draft[2] is not None and viewer.scene.cageDraft is not None
	assert "cage: click corner 5" in viewer.Header(0, frames[0], row, ["a", "b", "c"], ["a", "b", "c"],
		viewer.ZoomOf(0))
	image = viewer.Compose(frames, row)
	c, y, x, h, w = viewer.cells[0]
	assert like(image[y:y + h, x:x + w], liveview.CAGE_DRAFT).sum() > 500
	assert viewer.Key(13) and viewer.drawing is None # Enter: saved
	cage = pose3d.Cage.Load(viewer.cagePath)
	assert np.allclose(cage.corners, BOX, atol=8) and cage.height == 210 # clicked to the tile's pixel
	assert viewer.cage is not None and viewer.scene.cage is not None
	image = viewer.Compose(frames, row)
	for c, y, x, h, w in viewer.cells: # on each camera's tile
		assert like(image[y:y + h, x:x + w], liveview.CAGE).sum() > 500
	y, x, h, w = viewer.sceneCell # and in 3D
	assert like(image[y:y + h, x:x + w], liveview.CAGE).sum() > 200
	assert viewer.CageText()[0][0].startswith("Cage: Cage(4 corners")


def test_corners_clicked_out_of_order_are_not_saved_and_esc_only_stops_drawing(tmp_path):
	viewer, frames, row, cams = drawn_view(tmp_path)
	viewer.Key(ord("k"))
	for c in range(3):
		for X in (BOX if c != 1 else BOX[::-1]):
			click(viewer, c, X)
	assert viewer.Key(13) and viewer.drawing is not None and not os.path.exists(viewer.cagePath)
	assert viewer.Key(8) and len(viewer.drawing[2]) == 3 # Backspace: the last camera clicked's last corner
	assert viewer.Key(27) and viewer.drawing is None # Esc stops drawing; the view goes on
	assert not viewer.Key(27) # and again: quits


@pytest.mark.parametrize("how", ["esc", "k", "recording ends", "view closes"])
def test_a_ready_cage_is_saved_when_drawing_stops_without_enter(tmp_path, how):
	# Drawn once for its calibration: stopping, the recording's end or the view closing keep a cage that is ready
	viewer, frames, row, cams = drawn_view(tmp_path)
	viewer.Key(ord("k"))
	for c in range(3):
		for X in BOX:
			click(viewer, c, X)
	assert viewer.CageStatus()[0][0].startswith("Ready: Enter saves the cage")
	if how == "esc":
		assert viewer.Key(27)
	elif how == "k":
		assert viewer.Key(ord("k"))
	elif how == "recording ends":
		viewer.FinishCage("the recording ended")
	else:
		viewer.Close()
	assert viewer.drawing is None and os.path.exists(viewer.cagePath)
	assert np.allclose(pose3d.Cage.Load(viewer.cagePath).corners, BOX, atol=8)


def test_a_cage_not_ready_is_not_saved_when_drawing_stops(tmp_path):
	viewer, frames, row, cams = drawn_view(tmp_path)
	viewer.Key(ord("k"))
	click(viewer, 0, BOX[0])
	viewer.FinishCage("the recording ended")
	assert viewer.drawing is None and not os.path.exists(viewer.cagePath)
	viewer.Key(ord("k"))
	viewer.Key(ord("k")) # nothing clicked: nothing to save
	assert viewer.drawing is None and not os.path.exists(viewer.cagePath)


def test_x_removes_the_cage(tmp_path):
	viewer, frames, row, cams = drawn_view(tmp_path)
	pose3d.Cage.FromClicks(clicks_of(cams, BOX), cams)[0].Save(viewer.cagePath)
	viewer.cageAt = None
	viewer.WatchCage()
	assert viewer.cage is not None
	viewer.Key(ord("k"))
	assert viewer.cageHeight == viewer.cage.height
	viewer.Key(ord("x"))
	assert viewer.drawing is None and viewer.cage is None and viewer.scene.cage is None
	assert not os.path.exists(viewer.cagePath) and os.path.exists(viewer.cagePath + ".old")


def tilted(degrees=12.0, turn=25.0, lift=40.0):
	# BOX tilted degrees about x (against the floor the mice walk on, z = 0), turned turn degrees about z (its sides
	# across the cameras' side) and lifted lift mm: (its corners, its up)
	R = Rotation.from_euler("zx", [turn, degrees], degrees=True).as_matrix()
	return np.asarray(BOX, float) @ R.T + [0, 0, lift], R @ [0, 0, 1]


def test_the_3d_view_stands_on_the_cages_floor_ahead_of_the_animals():
	# Owner, 10 December 2026: "the 3d grid doesn't automatically rotate its orientation to match the cage floor".
	# With a cage, up is its floor's normal (towards its top), the grid is on its floor, along its sides, and the view
	# is on it; mice going about on another plane don't move it. --up keeps up. Without the cage, the mice level it
	from test_liveview import TILE, posed, cv2 # noqa: F401 (cv2: skips without OpenCV)
	from luc3d_live import liveview
	cams = scene3d.rig()
	corners, up = tilted()
	cage = pose3d.Cage(corners, up, 150)
	truth = scene3d.scene(900, n=3) # on the floor z = 0, not the cage's
	scene = liveview.Scene(cams)
	for points in truth[:300]:
		scene.Learn(posed(points))
	assert np.degrees(np.arccos(scene.up @ [0, 0, 1])) < 1 # levelled with the mice
	mice = scene.up.copy()
	def on_the_cage(scene, up):
		assert scene.up == pytest.approx(up)
		assert np.cross(scene.e1, scene.e2) @ scene.up == pytest.approx(1) # right-handed
		assert scene.Ground() == pytest.approx(cage.origin) # the grid's middle: the cage floor's
		e = np.stack([scene.e1, scene.e2])
		assert np.abs((cage.corners - cage.origin) @ scene.up).max() < 1e-6 or up is not cage.up # on its floor
		sides = np.diff(np.vstack([cage.corners, cage.corners[:1]]), axis=0)
		sides = sides - np.outer(sides @ scene.up, scene.up)
		assert np.abs(liveview.Unit(sides[0]) @ e.T).max() == pytest.approx(1) # the grid along its sides
		side = scene.side - (scene.side @ scene.up) * scene.up # e1: the side nearest the cameras' side
		assert scene.e1 @ liveview.Unit(side) >= np.cos(np.radians(45)) - 1e-9
		assert scene.occupancy.basis[0] == pytest.approx(scene.target + scene.floor * scene.up)
		assert scene.occupancy.basis[1] == pytest.approx(scene.e1)
		px = scene.Project(cage.corners, TILE) # the view on it
		assert np.isfinite(px).all() and (px >= 0).all() and (px < TILE[::-1]).all()
	scene.SetCage(cage)
	assert scene.cage == pytest.approx(cage.Edges()) # drawn
	on_the_cage(scene, cage.up)
	assert np.degrees(np.arccos(scene.up @ mice)) > 11 # the cage's tilt, not the mice's floor
	for points in truth[300:600]:
		scene.Learn(posed(points))
	on_the_cage(scene, cage.up) # the mice don't move it
	assert len(scene.trails) == 3 and scene.occupancy.total.sum() > 0 # though their trails and occupancy are kept
	# Told up: it stays; the floor and grid are still the cage's
	told = liveview.Scene(cams, up=(0, 0.2, 1))
	told.SetCage(cage)
	on_the_cage(told, liveview.Unit((0, 0.2, 1)))
	# Without the cage, the mice level it again
	scene.SetCage(None)
	assert scene.cage is None
	for points in truth[600:]:
		scene.Learn(posed(points))
	assert np.degrees(np.arccos(scene.up @ [0, 0, 1])) < 1 and 0 <= scene.Ground()[2] <= 10


def test_a_cage_file_levels_the_views_floor_and_x_gives_it_back_to_the_mice(tmp_path):
	# The cage as the view reads it (drawn with k, or campy-cage's from the box's grid): its floor is the 3D view's
	viewer, frames, row, cams = drawn_view(tmp_path)
	corners, _ = tilted()
	pose3d.Cage.FromClicks(clicks_of(cams, corners), cams, 150)[0].Save(viewer.cagePath)
	viewer.cageAt = None
	viewer.WatchCage()
	cage = viewer.cage
	assert cage is not None and np.degrees(np.arccos(cage.up @ [0, 0, 1])) == pytest.approx(12, abs=0.5)
	assert viewer.scene.up == pytest.approx(cage.up) and viewer.scene.Ground() == pytest.approx(cage.origin)
	viewer.Compose(frames, row) # drawn on it
	viewer.Key(ord("k"))
	viewer.Key(ord("x")) # removed: the floor is the mice's again (what it was, until they level it)
	assert viewer.scene.cage is None and viewer.scene.cageFloor is None




def test_the_view_finds_the_cage_where_campy_live_says(tmp_path):
	from test_liveview import view_args, name, cv2 # noqa: F401
	from luc3d_live import liveview
	cams = scene3d.rig()
	calibration = str(tmp_path / "calibration.toml")
	write_calibration(calibration, cams)
	viewer = liveview.Viewer(view_args(name()))
	d = {"rings": viewer.ringNames, "cameras": ["a", "b", "c"], "calibration": calibration,
		"calibration_names": [c.name for c in cams], "animals": 3}
	viewer.Describe(dict(d))
	assert viewer.cagePath == pose3d.CagePath(calibration) and viewer.cageUsed is None # an older campy-live
	viewer.Describe(dict(d, cage=str(tmp_path / "mine.cage.json")))
	assert viewer.cagePath == str(tmp_path / "mine.cage.json") and viewer.cageUsed
	viewer.Describe(dict(d, cage=None)) # its --cage off: drawn beside the calibration, not used
	assert viewer.cagePath == pose3d.CagePath(calibration) and viewer.cageUsed is False


def test_a_corner_clicked_can_be_dragged_where_it_should_be(tmp_path):
	pytest.importorskip("cv2") # before luc3d_live.liveview, which needs it
	from luc3d_live import liveview
	viewer, frames, row, cams = drawn_view(tmp_path)
	viewer.Key(ord("k"))
	off = np.array(BOX[1], float) + [40, 30, 0] # corner 2 clicked off, in camera 0
	for c in range(3):
		for k, X in enumerate(BOX):
			click(viewer, c, off if (c, k) == (0, 1) else X)
	assert viewer.draft[1][1] > 20 # its cameras disagree
	# Pressed on it, it is picked up (no new corner), and moves with the mouse
	assert click(viewer, 0, off, release=False) is None and viewer.drag[:2] == ("corner", 0)
	assert len(viewer.drawing[0]) == 4
	cell = [cell for cell in viewer.cells if cell[0] == 0][0]
	scale, origin = viewer.Window(0)
	x, y = liveview.Place(cams[0].Project(np.array(BOX[1], float)), scale, origin)
	viewer.Move(int(round(cell[2] + x)), int(round(cell[1] + y)))
	viewer.Release()
	assert viewer.drag is None and len(viewer.drawing[0]) == 4 and viewer.draft[1][1] < 5
	# Or by its number, beside it: it keeps where it was from the mouse
	before = viewer.drawing[0][1]
	p = liveview.Place(np.asarray(before, float), scale, origin) + [cell[2], cell[1]]
	(tw, th), _ = liveview.cv2.getTextSize("2", liveview.FONT, 0.5, 1)
	label = np.round(p + [7 + tw / 2, -7 - th / 2]).astype(int)
	assert viewer.Press(*label) is None and viewer.drag[:3] == ("corner", 0, 1)
	viewer.Move(*(label + [20, 10]))
	viewer.Release()
	assert np.allclose(viewer.drawing[0][1], np.asarray(before) + np.array([20, 10]) / scale, atol=2 / scale.min())
	assert len(viewer.drawing[0]) == 4
	# A press away from any corner still adds one
	click(viewer, 0, (0, 0, 0))
	assert len(viewer.drawing[0]) == 5


def test_zoomed_a_drag_while_drawing_moves_the_picture_and_drops_no_corner(tmp_path):
	viewer, frames, row, cams = drawn_view(tmp_path)
	viewer.Key(ord("k"))
	c, y0, x0, h, w = viewer.cells[0]
	viewer.ZoomCamera(0, 3.0)
	before = viewer.ZoomOf(0).centre.copy()
	viewer.Press(x0 + w // 2, y0 + h // 2)
	viewer.Move(x0 + w // 2 + 2, y0 + h // 2 + 1) # a hand's tremble: still a click
	assert viewer.drag[0] == "press"
	viewer.Move(x0 + w // 2 + 60, y0 + h // 2 + 40)
	viewer.Release()
	assert viewer.drawing == {} and not np.allclose(viewer.ZoomOf(0).centre, before) # moved, no corner
	viewer.Press(x0 + w // 2, y0 + h // 2)
	viewer.Move(x0 + w // 2 + 2, y0 + h // 2 + 1)
	viewer.Release()
	assert len(viewer.drawing[0]) == 1 # released where pressed: a corner


def test_a_corners_cross_dragged_in_a_camera_is_that_corner_there(tmp_path):
	pytest.importorskip("cv2") # before luc3d_live.liveview, which needs it
	from luc3d_live import liveview
	viewer, frames, row, cams = drawn_view(tmp_path)
	viewer.Key(ord("k"))
	for c in (0, 1):
		for X in BOX:
			click(viewer, c, X)
	# Camera 2 has no corner: its crosses are where cameras 0 and 1 put them. Corner 3's, dragged a little
	c, y0, x0, h, w = viewer.cells[2]
	scale, origin = viewer.Window(2)
	x, y = np.round(liveview.Place(cams[2].Project(np.array(BOX[2], float)), scale, origin) + [x0, y0]).astype(int)
	viewer.Press(x, y)
	assert viewer.drag[:3] == ("corner", 2, 2) and 2 not in viewer.drawing # nothing yet
	viewer.Move(x + 6, y)
	viewer.Release()
	assert viewer.drawing[2][:2] == [None, None] and len(viewer.drawing[2]) == 3
	assert np.allclose(viewer.drawing[2][2], cams[2].Project(np.array(BOX[2], float)) + [6 / scale[0], 0], atol=2 / scale.min())
	# Clicked on a cross: that corner, where it was clicked
	x, y = np.round(liveview.Place(cams[2].Project(np.array(BOX[3], float)), scale, origin) + [x0, y0]).astype(int)
	viewer.Press(x, y)
	viewer.Release()
	assert len(viewer.drawing[2]) == 4
	assert np.allclose(viewer.drawing[2][3], cams[2].Project(np.array(BOX[3], float)), atol=2 / scale.min())


def test_while_drawing_the_view_says_what_is_missing_and_marks_the_camera_that_is_off(tmp_path):
	pytest.importorskip("cv2") # before luc3d_live.liveview, which needs it
	from luc3d_live import liveview
	from test_liveview import like
	viewer, frames, row, cams = drawn_view(tmp_path)
	viewer.Key(ord("k"))
	status = lambda: viewer.CageStatus()[0]
	assert status()[1] == liveview.WARN and "a cage needs 3" in status()[0]
	for c in range(3):
		for k, X in enumerate(BOX):
			click(viewer, c, np.array(X, float) + ([60, 0, 0] if (c, k) == (2, 0) else 0)) # camera 2's corner 1 off
	assert status()[1] == liveview.WARN and "Corner 1: Camera2 is" in status()[0] and "where the others put it" in status()[0]
	camera, X, px = viewer.draft[3][0]
	assert camera == 2 and np.allclose(X, BOX[0], atol=3) and px > 20
	lines = viewer.CageStatus()
	assert [color for _, color in lines[1:5]] == [liveview.WARN, liveview.FINE, liveview.FINE, liveview.FINE]
	# On camera 2's tile, its corner 1 in red, with a line to where the others put it
	image = viewer.Compose(frames, row)
	c, y, x, h, w = viewer.cells[2]
	assert like(image[y:y + h, x:x + w], liveview.WARN).sum() > 30
	c, y, x, h, w = viewer.cells[1]
	assert like(image[y:y + h, x:x + w], liveview.WARN).sum() > 30 # red in every camera
	# Enter: not saved, and why, in red, until the next change
	assert viewer.Key(13) and not os.path.exists(viewer.cagePath)
	assert viewer.CageStatus()[-1][1] == liveview.WARN and viewer.CageStatus()[-1][0].startswith("Not saved: corner 1")
	viewer.Key(8) # camera 2's last corner (4) taken back: the message goes
	assert not any(text.startswith("Not saved") for text, _ in viewer.CageStatus())
	viewer.drawing[2] = viewer.drawing[2][:0] # camera 2's clicks all gone: the others agree
	viewer.Draft()
	assert status() == ("Ready: Enter saves the cage (4 corners, 200 mm high); stopping (k, Esc), the recording's end "
		"or closing the view saves it too", liveview.FINE)
