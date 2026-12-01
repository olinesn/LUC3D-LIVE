"""
LUC3D-LIVE's ephys module: campy-ephys. A Neuropixels probe read live from
SpikeGLX (read-only), filtered, its spikes found, and sorted live against
templates trained on a Kilosort 4 sort (ephyslive.py, ephyssort.py,
ephystemplates.py).

Today campy-ephys serve answers the campy-session panel's Live ephys card over
HTTP; a results ring of its own (spikes and units, luc3d_feeds.liveresults) is a
later step. Kept to Python 3.11 syntax: campy-ephys templates runs
ephystemplates.py in Kilosort 4's own environment.
"""

__version__ = "1.0.0"
