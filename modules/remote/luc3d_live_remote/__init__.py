"""
LUC3D-LIVE's remote module: campy-live on a GPU elsewhere (a cluster's), its
results back on the rig as if it ran there.

  rig     beside campy: reads the camera rings, sends each set, publishes the
          rows that come back as <feed>-results (and a local fallback's when
          the remote ones are late or the link is down)
  gpu     on the GPU (a Slurm job, a lab server): rebuilds the rings, runs
          campy-live unchanged, sends its rows back; dials out to the rig,
          through ssh where a firewall lets only SSH through, or to several
          camera units (--unit), each with its own cameras and clock
  relay   on the rig, run by sshd as the GPU job's key's forced command:
          joins the ssh session to the rig side (tunnel.py)
  replay  recorded videos into camera rings at their frame rate, for tests

A camera unit runs the rig side on its own cameras with a video stream codec
(--codec hevc: stream.py, campy's encoder settings made low-latency).
wire.py says the protocol.
"""

__version__ = "0.1.0"
