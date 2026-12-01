"""
LUC3D-LIVE's pose module: campy-live. SLEAP top-down models (sleap-nn) on each
set of the cameras' frames as campy records them, then the animals matched
across cameras, their identities kept, and their 3D poses (live.py says how).

It reads the cameras' rings (luc3d_feeds.livefeed) and publishes one row per
set into its results ring, <feed>-results (luc3d_feeds.liveresults), which the
view, campy-box, campy-rules and the panel read. It runs in the environment
with torch and sleap-nn.
"""

__version__ = "1.0.0"
