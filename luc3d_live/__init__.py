"""
LUC3D-LIVE: live, closed-loop behavioral neuroscience. The live companion to
LUC3D: campy's cameras, and the animals tracked in 3D, as they record.

This is the core: the supervisor (supervisor.py, `luc3d-live run`), the
modules' registry (cli.py: `luc3d-live modules`, `check`, `register`), and the
live view (liveview.py, campy-live-view) with its alerts (livewatch.py,
campy-watch) and the frames to label next (liveflag.py, campy-live-flag).
The modules are packages of their own (modules/pose, modules/ephys), and the
rings they all talk through are the contract package (packages/feeds,
luc3d_feeds).
"""

__version__ = "1.0.0"
