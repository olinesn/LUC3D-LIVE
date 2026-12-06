"""A stand-in for campy-live in the remote module's tests: reads the rings as campy-live does (the newest set every
camera has), and publishes one row per set into <name>-results with each camera's mean pixel, so a test can check the
frames crossed intact. Takes campy-live's arguments that gpu.py passes, ignores the rest."""

import argparse, os, sys, time

import numpy as np

from luc3d_feeds import livefeed, liveresults


def Main():
	p = argparse.ArgumentParser()
	p.add_argument("--rings")
	p.add_argument("--cameras", type=int)
	p.add_argument("--name")
	p.add_argument("--ready-file")
	p.add_argument("--stop-file")
	p.add_argument("--out")
	p.add_argument("--wait-sec")
	p.add_argument("--delay-ms", type=float, default=2.0)
	a, _ = p.parse_known_args()
	open(a.ready_file, "w").close()
	names = a.rings.split(",")
	while True:
		if os.path.exists(a.stop_file):
			return
		try:
			readers = [livefeed.RingReader(n) for n in names]
			break
		except (FileNotFoundError, ValueError):
			time.sleep(0.02)
	k = len(readers)
	row_type = np.dtype([("frame", "<i8"), ("host_ns", "<i8", (k,)), ("mean", "<f8", (k,))])
	pub = liveresults.Publisher(liveresults.RingName(a.name), row_type, say=print, cameras=[r.cameraName for r in readers],
		rings=names, nodes=None, edges=None, calibration=None, calibration_names=None, frame_rate=60.0)
	last = 0
	while not os.path.exists(a.stop_file) and not all(r.Ended() for r in readers):
		n = min(r.Latest() for r in readers)
		if n <= last:
			time.sleep(0.0005)
			continue
		frames = [r.Read(n) for r in readers]
		if any(f is None for f in frames):
			last = n
			continue
		time.sleep(a.delay_ms / 1000) # the model
		row = np.zeros((), row_type)
		row["frame"] = n
		row["host_ns"] = [f.hostTime for f in frames]
		row["mean"] = [float(f.image.mean()) for f in frames]
		pub.Write(row)
		last = n
	pub.Close()


if __name__ == "__main__":
	Main()
