"""
Times the GPU side's stream decoders (not a test: run it by hand, under the
computer's rig lock). Each camera's frames (a cached .npy of the replay: frames
x height x width) are encoded once with campy's settings (stream.py), then
decoded:
- one camera through one decoder, alone;
- every camera at once, set by set, one decoder a camera in a thread pool, as
  gpu.py decodes a set (codec.Decoder).
for each number of slice threads a decoder is given (--stream-threads). Writes
the times (ms a frame, ms a set) as JSON.

  python tests/remote/bench_decoders.py cache/Camera*.npy --frames 300 --out decode-bench.json
"""

import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from luc3d_live_remote import stats, stream, wire


def Encode(frames, fps, codec, quality, gpu_make):
	shape = frames.shape[1:3] + (1,)
	cmd, env = stream.EncoderCommand(stream.Ffmpeg(), shape, fps, codec, quality, gpu_make)
	enc = stream.Encoder(cmd, env, name="bench")
	packets = []
	try:
		for k in range(len(frames)):
			enc.Put(np.ascontiguousarray(frames[k]).reshape(shape), k)
			item = enc.Get(60)
			if item is None:
				raise RuntimeError("encoder: " + enc.Why())
			packets.append(item[1])
	finally:
		enc.Close()
	return packets, shape


def Main(argv=None):
	p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
	p.add_argument("npy", nargs="+", help="one camera's frames each")
	p.add_argument("--frames", type=int, default=300)
	p.add_argument("--fps", type=float, default=60)
	p.add_argument("--codec", default="hevc", choices=["hevc", "h264"])
	p.add_argument("--quality", type=int, default=26)
	p.add_argument("--gpu-make", default="", help="campy's gpuMake for the encoding (default the CPU)")
	p.add_argument("--stream-threads", default="1,2,0", help="each decoder's slice threads to try (0: its choice)")
	p.add_argument("--out", default="")
	a = p.parse_args(argv)
	code = wire.CODECS[a.codec]
	cams = []
	t = time.monotonic()
	for f in a.npy:
		frames = np.load(f, mmap_mode="r")[:a.frames]
		packets, shape = Encode(frames, a.fps, a.codec, a.quality, a.gpu_make)
		cams.append((packets, shape))
		print("{}: {} frames {}x{}, {:.1f} kB a frame".format(os.path.basename(f), len(packets), shape[1], shape[0],
			np.mean([len(x) for x in packets]) / 1e3), flush=True)
	encodeS = time.monotonic() - t
	n = min(len(c[0]) for c in cams)
	results = []
	for threads in [int(x) for x in a.stream_threads.split(",")]:
		# One decoder alone
		d = stream.Decoder(code, cams[0][1], threads)
		alone = []
		for k in range(n):
			t0 = time.perf_counter_ns()
			if d.Decode(cams[0][0][k]) is None:
				raise RuntimeError("frame {} gave no picture".format(k))
			alone.append((time.perf_counter_ns() - t0) / 1e6)
		# Every camera at once, set by set
		decs = [stream.Decoder(code, shape, threads) for _, shape in cams]
		pool = ThreadPoolExecutor(max_workers=len(cams))
		perFrame, perSet = [], []

		def One(c, k):
			t0 = time.perf_counter_ns()
			decs[c].Decode(cams[c][0][k])
			return (time.perf_counter_ns() - t0) / 1e6
		for k in range(n):
			t0 = time.perf_counter_ns()
			perFrame += list(pool.map(lambda c: One(c, k), range(len(cams))))
			perSet.append((time.perf_counter_ns() - t0) / 1e6)
		pool.shutdown()
		r = dict(stream_threads=threads, alone_ms=stats.Percentiles(alone[10:]),
			at_once_frame_ms=stats.Percentiles(perFrame[10 * len(cams):]), at_once_set_ms=stats.Percentiles(perSet[10:]))
		results.append(r)
		print("slice threads {}: one alone {} ms a frame; {} at once {} ms a frame, {} ms a set (p50, p99)".format(
			threads, Pair(r["alone_ms"]), len(cams), Pair(r["at_once_frame_ms"]), Pair(r["at_once_set_ms"])), flush=True)
	out = dict(cameras=len(cams), frames=n, codec=a.codec, quality=a.quality, gpu_make=a.gpu_make or "cpu",
		bytes_a_frame=round(float(np.mean([len(x) for c in cams for x in c[0]])), 1), encode_s=round(encodeS, 1),
		cpus=os.cpu_count(), python=sys.version.split()[0], results=results)
	if a.out:
		with open(a.out, "w") as f:
			json.dump(out, f, indent=1)
	return out


def Pair(p):
	return "{} / {}".format(p.get("p50"), p.get("p99"))


if __name__ == "__main__":
	Main()
