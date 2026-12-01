"""
The contract package (packages/feeds, luc3d_feeds) and the modules' registry: the
contract version against the rings' layout versions, the modules found through
their entry points, and `luc3d-live check` / `modules` / `register`.
"""

import json, os, subprocess, sys

import luc3d_feeds
from luc3d_feeds import Compatible, CONTRACT_VERSION, livefeed, liveresults, modules


def test_the_contract_major_version_is_the_rings_layout_version():
	# A ring's header carries its layout version, and readers refuse another: the contract's major number is that one
	assert CONTRACT_VERSION[0] == livefeed.VERSION == liveresults.VERSION
	assert Compatible(CONTRACT_VERSION) and Compatible([CONTRACT_VERSION[0], CONTRACT_VERSION[1] + 3])
	assert not Compatible([CONTRACT_VERSION[0] + 1, 0])
	assert not Compatible(None) and not Compatible([]) and not Compatible(["x"])


def test_the_pose_and_ephys_modules_are_found_through_their_entry_points():
	found, broken = modules.Installed()
	assert not broken
	assert found["pose"].package == "luc3d_live_pose.live" and found["pose"].kind == "pose"
	assert found["ephys"].package == "luc3d_live_ephys.ephyslive" and found["ephys"].kind == "ephys"
	rings = found["pose"].Rings("rig", 3)
	assert rings["reads"] == ["rig-0", "rig-1", "rig-2"] and rings["publishes"] == ["rig-results"]
	assert found["pose"].Command(["--cameras", "3"]) == ["luc3d_live_pose.live", "--cameras", "3"]


def test_a_module_that_wont_load_is_reported_and_the_others_still_listed(monkeypatch):
	class Point:
		def __init__(self, name, load):
			self.name, self.load = name, load
	def Broken():
		raise ImportError("no torch")
	good = modules.Module()
	good.name, good.kind, good.package = "good", "test", "x.y"
	monkeypatch.setattr(modules, "_EntryPoints", lambda: [Point("bad", Broken), Point("good", lambda: good)])
	found, broken = modules.Installed()
	assert list(found) == ["good"] and "no torch" in broken["bad"]
	described = modules.Describe()
	assert described["contract"] == list(CONTRACT_VERSION)
	assert described["modules"]["good"]["problem"] is None
	assert described["modules"]["bad"]["problem"].startswith("won't load: ImportError")


def test_a_check_that_fails_is_the_modules_problem(monkeypatch):
	class Bad(modules.Module):
		name, kind, package = "bad", "test", "x"
		def Check(self):
			raise RuntimeError("boom")
	monkeypatch.setattr(modules, "Installed", lambda: ({"bad": Bad()}, {}))
	assert "its check failed: RuntimeError: boom" == modules.Describe()["modules"]["bad"]["problem"]


def test_luc3d_live_check_says_it_as_json():
	out = subprocess.run([sys.executable, "-m", "luc3d_live", "check", "--json"], capture_output=True, text=True,
		timeout=120)
	assert out.returncode == 0, out.stderr
	found = json.loads(out.stdout.strip().splitlines()[-1])
	assert found["contract"] == list(CONTRACT_VERSION) and {"pose", "ephys"} <= set(found["modules"])
	assert found["python"] == sys.executable


def test_register_records_each_module_with_this_python(tmp_path, monkeypatch, capsys):
	from campy import session
	from luc3d_live import cli
	monkeypatch.setattr(session, "CampyFolder", lambda: str(tmp_path))
	assert cli.Register([]) == 0
	with open(tmp_path / "envs.json") as f:
		envs = json.load(f)
	assert envs["live"]["python"] == sys.executable and envs["live"]["contract"] == list(CONTRACT_VERSION)
	assert envs["modules"]["pose"] == {"python": sys.executable, "package": "luc3d_live_pose.live",
		"contract": list(CONTRACT_VERSION)}
	assert envs["modules"]["ephys"]["package"] == "luc3d_live_ephys.ephyslive"
	assert "Module pose: " in capsys.readouterr().out


def test_the_ephys_package_imports_without_the_contract_package(tmp_path):
	# campy-ephys templates runs luc3d_live_ephys.ephystemplates in Kilosort's own environment, with only the ephys
	# package's folder on PYTHONPATH: importing the package (its __init__) needs nothing else
	import luc3d_live_ephys
	here = os.path.dirname(os.path.dirname(os.path.abspath(luc3d_live_ephys.__file__)))
	code = "import sys; sys.modules['luc3d_feeds'] = None; import luc3d_live_ephys; print(luc3d_live_ephys.__version__)"
	out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
		env=dict(os.environ, PYTHONPATH=here), cwd=str(tmp_path))
	assert out.returncode == 0, out.stderr
	assert out.stdout.strip() == luc3d_live_ephys.__version__


def test_the_contract_package_needs_only_numpy():
	# What every module's environment installs: nothing of campy's, nothing of LUC3D-LIVE's core
	import ast, pathlib
	allowed = set(sys.stdlib_module_names) | {"luc3d_feeds", "numpy"}
	for path in pathlib.Path(luc3d_feeds.__file__).parent.glob("*.py"):
		for node in ast.walk(ast.parse(path.read_text())):
			names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
				[node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level else []
			for name in names:
				assert name.split(".")[0] in allowed, "{} imports {}".format(path.name, name)
