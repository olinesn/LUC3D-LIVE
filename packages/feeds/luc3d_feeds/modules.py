"""
A live module, as LUC3D-LIVE sees it: a package of its own, in an environment
of its own, run as a separate program that talks to the rest only through the
rings (livefeed's cameras in, liveresults' rows out). One crashing stops
nothing else.

A module says what it is with an entry point in the "luc3d_live.modules"
group, naming an object with:

  name          short and unique: "pose", "ephys"
  kind          what it measures: "pose", "ephys", "usv", "photometry"
  package       what `python -m <package>` runs (its program)
  description   one line, for `luc3d-live modules`
  Command(args)   the arguments after `python -m`: [package] + args by default
  Check()         what its environment lacks to run (text), or None. Run in that
                  environment: `luc3d-live check` there reports it
  Rings(feed, cameras)  {"reads": [...], "publishes": [...]}: the rings it reads
                  and writes, so the supervisor and the view know what to wait
                  for and what to draw

Module (below) is a base with those defaults. In a module's setup.py:

  entry_points={"luc3d_live.modules": ["pose = luc3d_live_pose:MODULE"]}
"""

import importlib.metadata

GROUP = "luc3d_live.modules"


class Module:
	name = ""
	kind = ""
	package = ""
	description = ""

	def Command(self, args=()):
		return [self.package] + list(args)

	def Check(self):
		return None

	def Rings(self, feed, cameras):
		from luc3d_feeds import livefeed
		return {"reads": [livefeed.RingName(feed, c) for c in range(cameras)], "publishes": []}

	def __repr__(self):
		return "<{} module {!r}: {}>".format(self.kind or "live", self.name, self.package)


def _EntryPoints():
	found = importlib.metadata.entry_points()
	if hasattr(found, "select"):
		return list(found.select(group=GROUP))
	return list(found.get(GROUP, [])) # Python before 3.10


def Installed():
	"""
	({name: module}, {name: why}) for every module installed in this
	environment: the ones that loaded, and the ones whose entry point failed
	(with the error). Sorted by name.
	"""
	modules, broken = {}, {}
	for point in sorted(_EntryPoints(), key=lambda p: p.name):
		try:
			module = point.load()
		except Exception as e: # a module that can't even import: say why, list the others
			broken[point.name] = "{}: {}".format(type(e).__name__, e)
			continue
		modules[getattr(module, "name", "") or point.name] = module
	return modules, broken


def Describe():
	"""
	What this environment offers, as JSON-ready data: the contract version, the
	modules installed and what each one's environment lacks (`luc3d-live check`
	prints it; campy-session and the supervisor read it from each environment).
	"""
	import sys
	from luc3d_feeds import CONTRACT_VERSION
	modules, broken = Installed()
	out = {"python": sys.executable, "contract": list(CONTRACT_VERSION), "modules": {}}
	for name, module in modules.items():
		try:
			problem = module.Check()
		except Exception as e:
			problem = "its check failed: {}: {}".format(type(e).__name__, e)
		out["modules"][name] = {"kind": module.kind, "package": module.package, "description": module.description,
			"problem": problem}
	for name, why in broken.items():
		out["modules"][name] = {"kind": "", "package": "", "description": "", "problem": "won't load: " + why}
	return out
