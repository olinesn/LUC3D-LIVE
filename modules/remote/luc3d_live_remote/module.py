"""What the remote module tells LUC3D-LIVE (luc3d_feeds/modules.py)."""

from luc3d_feeds.modules import Module


class Remote(Module):
	name = "remote"
	kind = "pose"
	package = "luc3d_live_remote"
	description = "campy-live on a remote GPU (a cluster job): the rig side, publishing its rows here"

	def Command(self, args=()):
		return [self.package, "rig"] + list(args)

	def Check(self):
		import importlib.util
		if importlib.util.find_spec("cv2") is None:
			return "no OpenCV (cv2) in this environment: only --codec raw works here"
		return None

	def Rings(self, feed, cameras):
		from luc3d_feeds import livefeed, liveresults
		return {"reads": [livefeed.RingName(feed, c) for c in range(cameras)],
			"publishes": [liveresults.RingName(feed)]}


MODULE = Remote()
