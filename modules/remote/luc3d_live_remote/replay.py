"""
Plays recorded videos into campy-style camera rings at the recording's frame
rate, as campy-acquire would with liveFeed on: a test feed for the rig side
(and for campy-live itself) before any live animal session.

Each camera's first --load-seconds are decoded into memory first (OpenCV's
FFmpeg reads HEVC, H.264, AV1), optionally kept as .npy beside --cache, and
then played on a loop for --seconds: frame k of every camera is written at
start + k / fps (+ c * --spread-ms / (cameras - 1) for camera c: 8 real FLIR
cameras on one USB controller arrive spread over about 5 ms), stamped with
campy's host clock as it is written. Frame numbers count from 1 and never
repeat, so a loop is just more frames to the readers.
"""

import argparse, os, time

import numpy as np

from luc3d_feeds import clock, livefeed, strictjson


def Decode(path, n, cache=""):
	if cache:
		npy = os.path.join(cache, os.path.basename(os.path.dirname(path)) + "_" + os.path.basename(path) +
			".{}.npy".format(n))
		if os.path.exists(npy):
			return np.load(npy) # into memory: mapped from a network disk, playing reads it at the feed's rate
	import cv2
	cap = cv2.VideoCapture(path)
	if not cap.isOpened():
		raise SystemExit("can't open {}".format(path))
	frames = None
	k = 0
	while k < n:
		ok, img = cap.read()
		if not ok:
			break
		g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
		if frames is None:
			frames = np.empty((n,) + g.shape + (1,), np.uint8)
		frames[k, :, :, 0] = g
		k += 1
	cap.release()
	if not k:
		raise SystemExit("no frames in {}".format(path))
	frames = frames[:k]
	if cache:
		os.makedirs(cache, exist_ok=True)
		np.save(npy, frames)
	return frames


def SleepUntil(t_ns):
	while True:
		left = t_ns - clock.HostNs()
		if left <= 0:
			return
		if left > 2_000_000:
			time.sleep((left - 1_500_000) / 1e9)


def Main(argv=None):
	p = argparse.ArgumentParser(prog="luc3d-live-remote replay", description=__doc__.strip().split("\n\n")[0])
	p.add_argument("--videos", required=True, help="One video per camera, comma-separated, in camera order")
	p.add_argument("--names", default="", help="The cameras' names, comma-separated (default: each video's folder)")
	p.add_argument("--feed", default=livefeed.DEFAULT_NAME)
	p.add_argument("--fps", type=float, default=60)
	p.add_argument("--load-seconds", type=float, default=10, help="How much of each video to hold in memory")
	p.add_argument("--seconds", type=float, default=60, help="How long to play (looping)")
	p.add_argument("--spread-ms", type=float, default=5.0, help="First to last camera's frame of a set")
	p.add_argument("--cache", default="", help="Keep the decoded frames here as .npy (and use them next time)")
	p.add_argument("--start-delay", type=float, default=2.0, help="Seconds between making the rings and frame 1")
	a = p.parse_args(argv)
	paths = a.videos.split(",")
	names = a.names.split(",") if a.names else [os.path.basename(os.path.dirname(x)) for x in paths]
	n = int(round(a.load_seconds * a.fps))
	t0 = time.monotonic()
	clips = [Decode(x, n, a.cache) for x in paths]
	n = min(len(c) for c in clips)
	print("decoded {} frames x {} cameras in {:.1f} s".format(n, len(clips), time.monotonic() - t0), flush=True)
	writers = []
	for i, (c, name) in enumerate(zip(clips, names)):
		desc = strictjson.dumps({"kind": livefeed.CAMERA_KIND, "replay": paths[i], "pid": os.getpid()},
			separators=(",", ":"))
		writers.append(livefeed.RingWriter(livefeed.RingName(a.feed, i), c.shape[1:], np.uint8, frameRate=a.fps,
			camera=i, cameraName=name, description=desc))
	period = 1e9 / a.fps
	spread = a.spread_ms * 1e6 / max(1, len(clips) - 1)
	total = int(round(a.seconds * a.fps))
	late = 0
	start = clock.HostNs() + int(a.start_delay * 1e9)
	try:
		for k in range(total):
			base = start + int(k * period)
			for i, w in enumerate(writers):
				SleepUntil(base + int(i * spread))
				w.Write(clips[i][k % n], k + 1, clock.HostNs(), k / a.fps)
			if (clock.HostNs() - base) / 1e6 > period / 1e6 + a.spread_ms:
				late += 1
	finally:
		for w in writers:
			w.Close()
	print("played {} sets at {} fps ({} late)".format(total, a.fps, late), flush=True)
