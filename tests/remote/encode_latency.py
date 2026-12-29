"""
Not a test: run it by hand, under the computer's rig lock. How long a unit's
stream encoders take, frame in to packet out, and how much
they change the frames: real frames (a .npy of gray frames per camera, as
replay caches them) put into the encoders at the cameras' rate, pipelined as
rig.py does (up to --depth sets in them at once), for each encoder setting
given. Each set's time runs from putting its frames in to having every
camera's packet. Once the run is over (so decoding takes no time from it),
each frame is decoded (PyAV) and compared with the original.

  python tests/remote/encode_latency.py --npy a.npy,b.npy --settings gst/nv12/26,gst/nv12/26/256,ffmpeg/vaapi/26

encode_replay.py writes a unit's streams for the replay; this one times them as rig.py feeds them.
"""

import argparse, json, time

import numpy as np

from luc3d_live_remote import codec, wire


def Pct(v):
	v = np.asarray(v, float)
	return {k: round(float(np.percentile(v, q)), 2) for k, q in (("p50", 50), ("p90", 90), ("p99", 99))} | {
		"max": round(float(v.max()), 2), "n": int(v.size)}


def Run(frames, fps, opts, quality, depth):
	n, cams = len(frames[0]), len(frames)
	shape = frames[0].shape[1:] + (1,)
	c = codec.Codec("hevc", quality, stream_options=opts)
	c.Start([shape] * cams, fps, ["cam{}".format(i) for i in range(cams)])
	times, err, big, sizes, skipped = [], [], [], [], 0
	inside = [] # (k, put time)
	kept = [] # (k, each camera's packet): decoded after the run
	t0 = time.monotonic()
	k = 0

	def TakeOne():
		kk, tp = inside.pop(0)
		packets = c.Take([kk] * cams, timeout=10)
		times.append((time.perf_counter() - tp) * 1e3)
		kept.append((kk, [bytes(p) for p in packets]))
	try:
		while k < n:
			due = t0 + k / fps
			while time.monotonic() < due:
				if inside and c.Ready():
					TakeOne()
				else:
					time.sleep(0.0002)
			if len(inside) >= depth: # as rig.py: no room, this set is skipped
				skipped += 1
				k += 1
				continue
			c.Put([f[k][:, :, None] for f in frames], [k] * cams)
			inside.append((k, time.perf_counter()))
			k += 1
		while inside:
			TakeOne()
	finally:
		c.Reset()
	d = codec.Decoder(threads=1)
	for kk, packets in kept:
		for i, p in enumerate(packets):
			sizes.append(len(p))
			got = d._Decode((wire.CODECS["hevc"], p, shape, np.uint8, i))
			if got is not None:
				diff = np.abs(got[:, :, 0].astype(np.int16) - frames[i][kk])
				err.append(float(diff.mean()))
				big.append(float((diff > 8).mean()))
	return {"set_encode_ms": Pct(times), "skipped": skipped, "mean_abs_error": round(float(np.mean(err)), 3),
		"frac_px_over_8_levels": round(float(np.mean(big)), 5), "kbit_per_frame": round(8 * float(np.mean(sizes)) / 1e3, 1),
		"mbit_s_per_camera": round(8 * float(np.mean(sizes)) * fps / 1e6, 2)}


def Main(argv=None):
	p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
	p.add_argument("--npy", required=True, help="Comma-separated: one .npy of gray frames (n, h, w) a camera")
	p.add_argument("--frames", type=int, default=600)
	p.add_argument("--fps", type=float, default=60)
	p.add_argument("--depth", type=int, default=3)
	p.add_argument("--settings", default="gst/nv12/26,gst/campy/26", help="Comma-separated encoder/how/quality: "
		"gst/nv12 or gst/campy (rig --gst-path), with /<side> after the quality for rig --gst-awake, or "
		"ffmpeg/<campy gpuMake, or cpu>")
	p.add_argument("--repeat", type=int, default=2, help="Each setting this many times, alternating")
	p.add_argument("--out", default="")
	a = p.parse_args(argv)
	frames = [np.array(np.load(f, mmap_mode="r")[:a.frames]) for f in a.npy.split(",")]
	frames = [f[..., 0] if f.ndim == 4 else f for f in frames]
	settings = []
	for spec in a.settings.split(","):
		enc, how, q, *awake = spec.split("/")
		opts = dict(encoder="gst", gst_path=how, gst_awake=int(awake[0]) if awake else 0) if enc == "gst" else dict(encoder="ffmpeg",
			gpu_make="" if how == "cpu" else how)
		settings.append((spec, opts, int(q)))
	results = []
	for r in range(a.repeat):
		for spec, opts, q in settings:
			out = Run(frames, a.fps, opts, q, a.depth)
			out.update(setting=spec, run=r, cameras=len(frames), shape=list(frames[0].shape[1:]), quality=q)
			print(json.dumps(out), flush=True)
			results.append(out)
	if a.out:
		with open(a.out, "w") as f:
			json.dump(results, f, indent=1)


if __name__ == "__main__":
	Main()
