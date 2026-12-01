"""What the ephys module tells LUC3D-LIVE (luc3d_feeds/modules.py): its entry point names MODULE. Apart from
__init__.py, so that importing the package needs nothing but itself."""

from luc3d_feeds.modules import Module


class Ephys(Module):
	name = "ephys"
	kind = "ephys"
	package = "luc3d_live_ephys.ephyslive"
	description = "campy-ephys: a Neuropixels probe from SpikeGLX, live: its spikes and a live sorter"

	def Rings(self, feed, cameras):
		return {"reads": [], "publishes": []} # SpikeGLX in, HTTP out (for now)


MODULE = Ephys()
