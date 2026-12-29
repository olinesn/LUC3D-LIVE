"""A stand-in for campy-live in the remote module's tests: reads the rings as campy-live does (the newest set every
camera has), and publishes one row per set into <name>-results with each camera's mean pixel, so a test can check the
frames crossed intact. Takes campy-live's arguments that gpu.py passes, ignores the rest.

--pair host pairs the cameras' frames by host time instead of frame number, as campy-live does when camera units
number their frames each their own way: each camera's frame within half a frame of the first camera's newest. So
a set is whole only if every unit's host times are on this computer's clock. Its counts go to <--out>.fake.json."""

import argparse, json, os, time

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
	p.add_argument("--pair", default="number", choices=["number", "host"])
	p.add_argument("--leave-out-every", type=int, default=0, help="Every so many rows, one without the last camera "
		"(host_ns 0, cam_frame -1), as campy-live's when a camera is left out")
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
	row_type = np.dtype([("frame", "<i8"), ("host_ns", "<i8", (k,)), ("mean", "<f8", (k,)), ("cam_frame", "<i8", (k,))])
	pub = liveresults.Publisher(liveresults.RingName(a.name), row_type, say=print, cameras=[r.cameraName for r in readers],
		rings=names, nodes=None, edges=None, calibration=None, calibration_names=None, frame_rate=60.0)
	counts = dict(rows=0, unpaired=0, worst_pair_ms=0.0)
	last = 0
	while not os.path.exists(a.stop_file) and not all(r.Ended() for r in readers):
		if a.pair == "host":
			n = readers[0].Latest()
			if n <= last:
				time.sleep(0.0005)
				continue
			frames = Pair(readers, n, a.stop_file)
			if frames is None:
				counts["unpaired"] += 1
				last = n
				continue
		else:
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
		row["cam_frame"] = [f.frameNumber for f in frames]
		if a.leave_out_every and (counts["rows"] + 1) % a.leave_out_every == 0:
			row["host_ns"][-1], row["cam_frame"][-1] = 0, -1
		spread = (max(f.hostTime for f in frames) - min(f.hostTime for f in frames)) / 1e6
		counts["worst_pair_ms"] = max(counts["worst_pair_ms"], spread)
		counts["rows"] += 1
		pub.Write(row)
		last = n
	pub.Close()
	if a.out:
		with open(a.out + ".fake.json", "w") as f:
			json.dump(counts, f)


def Pair(readers, n, stop_file, wait_s=0.5):
	"""Frame n of the first camera, and each other camera's frame within half a frame of its host time (waiting for
	it up to wait_s, or until a later frame of that camera is there: they come in order, so its own was skipped); None
	if one has none."""
	f0 = readers[0].Read(n)
	if f0 is None:
		return None
	half = 0.5e9 / (readers[0].Info("frameRate") or 60.0)
	out = [f0]
	for r in readers[1:]:
		found = None
		t_end = time.monotonic() + wait_s
		while found is None and time.monotonic() < t_end and not os.path.exists(stop_file):
			latest = r.Latest()
			passed = False
			for m in range(latest, max(0, latest - r.slots + 2), -1):
				f = r.Read(m)
				if f is None:
					continue
				passed = passed or f.hostTime > f0.hostTime + half
				if abs(f.hostTime - f0.hostTime) <= half:
					found = f
					break
				if f.hostTime < f0.hostTime - half:
					break # older still: not written yet
			if found is None:
				if passed or r.Ended():
					return None
				time.sleep(0.001)
		if found is None:
			return None
		out.append(found)
	return out


if __name__ == "__main__":
	Main()
