"""
LUC3D-LIVE's contract: the shared-memory rings that campy, LUC3D-LIVE and every
live module talk through, and nothing else. numpy only.

  livefeed      each camera's frames, as campy-acquire grabs them (campy writes them)
  liveresults   a module's results, one row per set, as it makes them (campy-live writes
                its keypoints and 3D poses; campy-box, campy-rules, the panel and the view read them)
  livehealth    the checks on the cameras' rings (and campy-live's tracking) that the
                view, the panel and campy-watch show
  clock         the host clock every ring's stamps are on
  strictjson    JSON without NaN, for the rings' descriptions
  modules       how a live module tells LUC3D-LIVE what it is, how to start it and
                what its environment lacks

CONTRACT_VERSION is (major, minor). The major number is the rings' layout
version (livefeed.VERSION, liveresults.VERSION, the same number): a reader
refuses a ring of another major version, and LUC3D-LIVE's supervisor refuses to
start a module whose environment has another. The minor number counts additions
an older reader can ignore.

Kept to Python 3.11 syntax and the standard library plus numpy: a module may
run in an older environment of its own (Kilosort's, SpikeGLX's).
"""

__version__ = "1.1.0"
# 1.1: livefeed.RingReader.Region (campy-rules' light conditions); a feed's description says whether its camera is
# triggered (livefeed.Triggered), and livehealth.Slower and TriggerRate (the slow-camera checks of campy and campy-watch)
CONTRACT_VERSION = (1, 1)


def Compatible(other):
	"""Whether a CONTRACT_VERSION another environment reports (a tuple or list) reads the same rings as this one."""
	try:
		return int(other[0]) == CONTRACT_VERSION[0]
	except (TypeError, ValueError, IndexError):
		return False
