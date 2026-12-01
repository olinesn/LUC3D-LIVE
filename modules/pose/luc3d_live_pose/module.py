"""What the pose module tells LUC3D-LIVE (luc3d_feeds/modules.py): its entry point names MODULE. Apart from
__init__.py, so that importing the package needs nothing but itself."""

from luc3d_feeds.modules import Module


class Pose(Module):
	name = "pose"
	kind = "pose"
	package = "luc3d_live_pose.live"
	description = "campy-live: SLEAP poses in 2D and 3D, live, from campy's cameras"

	def Check(self):
		import importlib.metadata, importlib.util
		missing = [m for m in ("torch", "sleap_nn") if importlib.util.find_spec(m) is None]
		if missing:
			return "no {} in this environment: campy-live can run only --model none here".format(" or ".join(missing))
		from luc3d_live_pose.live import SLEAP_NN
		try:
			version = importlib.metadata.version("sleap-nn")
		except importlib.metadata.PackageNotFoundError:
			return None
		if _Release(version) < _Release(SLEAP_NN):
			return "sleap-nn {} here; campy-live needs {} or later (pip install -U 'sleap-nn>={}')".format(
				version, SLEAP_NN, SLEAP_NN)
		return None

	def Rings(self, feed, cameras):
		from luc3d_feeds import livefeed, liveresults
		return {"reads": [livefeed.RingName(feed, c) for c in range(cameras)],
			"publishes": [liveresults.RingName(feed)]}


def _Release(version):
	# "0.3.5", "0.3.6.dev1+g123", "0.4.0a1" -> (0, 3, 5), (0, 3, 6), (0, 4, 0)
	parts = []
	for part in version.split(".")[:3]:
		digits = ""
		for ch in part:
			if not ch.isdigit():
				break
			digits += ch
		parts.append(int(digits or 0))
	return tuple(parts + [0] * (3 - len(parts)))


MODULE = Pose()
