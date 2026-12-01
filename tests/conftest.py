"""
LUC3D-LIVE's tests run with campy's test set-up: its fixtures (each test's own
camera-names file, no real alerts, Ctrl-C and the process's priority put back,
the alone and heavy markers) and its test helpers (test_pose3d's 3D scene,
test_livefeed's feeds, test_emu's clips, campy's stand-in SpikeGLX). They come
from campy's tests folder: the checkout campy is installed from (pip install -e),
or CAMPY_TESTS when campy's tests are somewhere else.
"""

import importlib.util, os, sys

import campy

CAMPY_TESTS = os.environ.get("CAMPY_TESTS") or os.path.join(
	os.path.dirname(os.path.dirname(os.path.abspath(campy.__file__))), "tests")
if not os.path.isfile(os.path.join(CAMPY_TESTS, "conftest.py")):
	raise RuntimeError("LUC3D-LIVE's tests need campy's tests folder, and found none at {}: install campy from a "
		"checkout of its repository (pip install -e <campy folder>), or set CAMPY_TESTS to its tests "
		"folder".format(CAMPY_TESTS))
os.environ["CAMPY_TESTS"] = CAMPY_TESTS # for the tests, and the programs they start
sys.path.append(CAMPY_TESTS) # after this folder: a test file here is found before campy's of the same name

_spec = importlib.util.spec_from_file_location("campy_conftest", os.path.join(CAMPY_TESTS, "conftest.py"))
campy_conftest = importlib.util.module_from_spec(_spec)
sys.modules["campy_conftest"] = campy_conftest
_spec.loader.exec_module(campy_conftest)
from campy_conftest import * # noqa: E402,F401,F403 (campy's fixtures and hooks, as if written here)
