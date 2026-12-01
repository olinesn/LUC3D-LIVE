"""
campy-live-view checks the cameras' names against the cage's grid at the start of a recording. Moved from campy's
tests/test_cagegrid.py.
"""

import pytest
from campy import cagegrid, pose3d, videoread
from test_cagegrid import Feed, scene # noqa: F401 (scene: a fixture; campy's tests, tests/conftest.py)

pytestmark = pytest.mark.heavy # OpenCV's cage pictures, as in campy's tests/test_cagegrid.py


def test_the_view_checks_the_cameras_names_at_the_start_of_a_recording(scene, tmp_path):
	pytest.importorskip("cv2")
	import time
	from luc3d_live import liveview
	from test_liveview import view_args, name
	cams, images, maps, fit = scene
	viewer = liveview.Viewer(view_args(name()))
	viewer.calibration = cams
	viewer.cagePath = str(tmp_path / "calibration.cage.json")
	cagegrid.MakeCage(fit, cams).Save(viewer.cagePath, made="grid", grid=fit["grid"])
	viewer.WatchCage()
	assert viewer.cage is not None and viewer.cageGrid is not None

	def checked(readers):
		viewer.readers, viewer.buffers, viewer.pixelFormats = readers, [None] * len(readers), [""] * len(readers)
		viewer.namesTried = 0.0
		viewer.names = None
		viewer.CheckNames()
		until = time.monotonic() + 60
		while viewer.names is None and time.monotonic() < until:
			time.sleep(0.05)
		return viewer.names
	names = checked([Feed(im) for im in images])
	assert names["swaps"] == {} and viewer.NamesText() is None
	assert not any("swapped" in text for text, _ in viewer.Alerts())
	# Once a recording: not again for the same feeds
	viewer.namesTried = 0.0
	viewer.CheckNames()
	assert viewer.names is names
	# A new recording whose cameras came up in another order: said in red at the top of the panel
	swapped = [Feed(im) for im in images]
	swapped[1], swapped[2] = swapped[2], swapped[1]
	names = checked(swapped)
	assert names["swaps"] == {"frontL": "frontR", "frontR": "frontL"}
	text, color = viewer.Alerts()[0]
	assert "Camera names swapped?" in text and "frontL -> frontR" in text and color == liveview.WARN
	# A cage clicked by hand has no grid: nothing checked
	pose3d.Cage(fit["corners"], fit["up"]).Save(viewer.cagePath)
	viewer.cageAt = None
	viewer.WatchCage()
	assert viewer.cageGrid is None and viewer.names is None
