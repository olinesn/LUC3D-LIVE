"""
Encodes the replay's frames as a camera unit's live streams would be (not a
test: run it by hand, under the computer's rig lock): every camera at once,
one encoder each (stream.py, campy's settings made low-latency), a set every
1/--fps s, at each --quality. Writes each camera's stream as an Annex-B file
(<out>/<codec>-<encoder>-q<quality>/<camera>.hevc, which the replay plays:
replay --videos) and the times: how long each set took to encode, every
camera together, and each frame's size.

  python tests/remote/encode_replay.py cache/Camera*.npy --gpu-make vaapi --quality 22,26,30 --out encoded
  python tests/remote/encode_replay.py cache/Camera6*.npy cache/Camera7*.npy --encoder gst --quality 26 --out encoded
"""

import argparse, json, os, re, socket, sys, time

import numpy as np

from luc3d_live_remote import codec, stats


def Name(path):
	# The camera's name from the replay cache's file name (<camera folder>_<video>.<frames>.npy)
	base = os.path.basename(path)
	m = re.match(r"(Camera\d+_[A-Za-z0-9]+)_", base)
	return m.group(1) if m else os.path.splitext(base)[0]


def Main(argv=None):
	p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
	p.add_argument("npy", nargs="+", help="one camera's frames each (frames x height x width [x 1])")
	p.add_argument("--frames", type=int, default=600)
	p.add_argument("--fps", type=float, default=60)
	p.add_argument("--codec", default="hevc", choices=["hevc", "h264"])
	p.add_argument("--quality", default="26", help="comma-separated")
	p.add_argument("--encoder", default="ffmpeg", choices=["ffmpeg", "gst"])
	p.add_argument("--gpu-make", default="", help="campy's gpuMake for ffmpeg (vaapi, nvidia, intel, amd; default CPU)")
	p.add_argument("--keyint", type=int, default=3600)
	p.add_argument("--out", required=True)
	a = p.parse_args(argv)
	clips = [np.load(f, mmap_mode="r")[:a.frames] for f in a.npy]
	names = [Name(f) for f in a.npy]
	n = min(len(c) for c in clips)
	clips = [np.ascontiguousarray(c[:n]).reshape((n,) + c.shape[1:3] + (1,)) for c in clips]
	shapes = [c.shape[1:] for c in clips]
	print("{} cameras x {} frames loaded".format(len(clips), n), flush=True)
	summary = []
	for q in [int(x) for x in a.quality.split(",")]:
		enc = codec.Codec(a.codec, q, stream_options=dict(encoder=a.encoder, gpu_make=a.gpu_make, keyint=a.keyint))
		label = "{}-{}-q{}".format(a.codec, a.gpu_make or ("jetson" if a.encoder == "gst" else "cpu"), q)
		folder = os.path.join(a.out, label)
		os.makedirs(folder, exist_ok=True)
		files = [open(os.path.join(folder, nm + "." + a.codec), "wb") for nm in names]
		setMs, sizes = [], [[] for _ in clips]
		late = 0
		try:
			cmd = enc.Start(shapes, a.fps, names)
			t0 = time.monotonic() + 0.5
			for k in range(n):
				due = t0 + k / a.fps
				while time.monotonic() < due:
					time.sleep(0.0003)
				if time.monotonic() - due > 1 / a.fps:
					late += 1
				t = time.perf_counter_ns()
				packets = enc.Encode([c[k] for c in clips], [k + 1] * len(clips), timeout=30)
				setMs.append((time.perf_counter_ns() - t) / 1e6)
				for i, pk in enumerate(packets):
					files[i].write(pk)
					sizes[i].append(len(pk))
		finally:
			enc.Reset()
			for f in files:
				f.close()
		r = dict(label=label, quality=q, cameras=len(clips), frames=n, fps=a.fps, sets_late=late,
			set_encode_ms=stats.Percentiles(setMs[30:], (50, 90, 99)),
			kbit_s_a_camera=round(float(np.mean([sum(s) for s in sizes])) * 8 / (n / a.fps) / 1e3, 1),
			keyframe_kb=round(float(np.mean([s[0] for s in sizes])) / 1e3, 1),
			frame_kb_p50=round(float(np.median([x for s in sizes for x in s[1:]])) / 1e3, 2), command=cmd[:800])
		summary.append(r)
		print("{}: set encode {} ms (p50/p90/p99), {} kbit/s a camera, {} late".format(label,
			"/".join(str(r["set_encode_ms"].get(k)) for k in ("p50", "p90", "p99")), r["kbit_s_a_camera"], late),
			flush=True)
		with open(os.path.join(folder, "sizes.json"), "w") as f:
			json.dump(dict(names=names, sizes=sizes), f)
	with open(os.path.join(a.out, "encode-{}-{}.json".format(socket.gethostname(), int(time.time()))), "w") as f:
		json.dump(dict(host=socket.gethostname(), python=sys.version.split()[0], runs=summary), f, indent=1)


if __name__ == "__main__":
	Main()
