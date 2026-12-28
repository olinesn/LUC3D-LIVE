"""
A camera's encoder through GStreamer, for units whose hardware encoder ffmpeg
can't drive (the Jetson's nvv4l2h265enc: its ffmpeg's hevc_nvenc and
hevc_v4l2m2m don't open). Keeps stream.py's contract: gray frames in on
stdin, the encoded stream out on stdout, and a line "LIVEPKT <n> <bytes>" on
stderr for each packet, before it is written.

Without --chain (the default, rig --gst-path nv12), each gray frame becomes
NV12 here (its gray levels as Y, chroma 128), so no converter rescales the
levels, and goes to --encoder (on a Jetson the same stream as campy's
chain gives, ~6 ms sooner): no B-frames, a keyframe every --keyint frames and with the stream's
parameter sets, constant quantizer (--quality) when the encoder has one.
With --chain (rig --gst-path campy, stream.JetsonChain: campy's own chain
for a Jetson camera, as a recording encodes, made low-latency), the gray
frames go into it as they are. Either way the decoder's Y plane is the
camera's own gray levels.

Run by a Python with GStreamer's bindings (gi): usually the system's python3,
not a virtual environment's. Needs nothing else, not even numpy.
"""

import argparse, os, sys, threading

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

TAG = b"LIVEPKT "


def Pipeline(a):
	out = "video/x-{},stream-format=byte-stream,alignment=au".format("h265" if a.codec == "hevc" else "h264")
	sink = "appsink name=sink sync=false emit-signals=false max-buffers=64"
	if a.chain:
		# campy's chain parses the frames itself (rawvideoparse): bytes in, one frame a buffer
		return "appsrc name=src is-live=true block=true do-timestamp=false ! {} ! {} ! {}".format(a.chain, out, sink)
	enc = a.encoder or ("nvv4l2h265enc" if a.codec == "hevc" else "nvv4l2h264enc")
	caps = "video/x-raw,format=NV12,width={},height={},framerate={}/1".format(a.width, a.height, int(round(a.fps)))
	parse = "h265parse" if a.codec == "hevc" else "h264parse"
	if enc.startswith("nvv4l2"):
		# Jetson: into NVMM memory unchanged (NV12 to NV12), then the encoder at one quantizer, set as campy's chain
		# sets it (a quantizer range of that one value, with a bit rate no frame reaches): its ratecontrol-enable=false
		# with quant-i-frames / quant-p-frames was ignored on JetPack 7 (7.2.1: every quality gave the same stream)
		conv = "nvvidconv ! video/x-raw(memory:NVMM),format=NV12"
		props = ("maxperf-enable=true preset-level=1 num-B-Frames=0 control-rate=variable_bitrate bitrate=4000000000 "
			"qp-range={q},{q}:{q},{q}:{q},{q} iframeinterval={k} idrinterval={k} insert-sps-pps=true").format(
			q=a.quality, k=a.keyint)
	elif enc == "x265enc":
		conv = "videoconvert"
		props = "speed-preset=ultrafast tune=zerolatency key-int-max={} option-string=qp={}".format(a.keyint, a.quality)
	else:
		conv = "videoconvert"
		props = ""
	return ("appsrc name=src is-live=true format=time do-timestamp=false block=true caps={caps} ! {conv} ! "
		"{enc} {props} ! {parse} config-interval=-1 ! {out} ! {sink}").format(caps=caps, conv=conv, enc=enc,
		props=props, parse=parse, out=out, sink=sink)


def Main(argv=None):
	p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
	p.add_argument("--width", type=int, required=True)
	p.add_argument("--height", type=int, required=True)
	p.add_argument("--fps", type=float, default=60)
	p.add_argument("--codec", default="hevc", choices=["hevc", "h264"])
	p.add_argument("--quality", type=int, default=26)
	p.add_argument("--keyint", type=int, default=3600)
	p.add_argument("--encoder", default="", help="default nvv4l2h265enc / nvv4l2h264enc")
	p.add_argument("--chain", default="", help="campy's GStreamer chain, from its frame parser to its stream parser")
	a = p.parse_args(argv)
	Gst.init(None)
	pipe = Gst.parse_launch(Pipeline(a))
	src, sink = pipe.get_by_name("src"), pipe.get_by_name("sink")
	pipe.set_state(Gst.State.PLAYING)
	out, err = sys.stdout.buffer, sys.stderr.buffer
	w, h = a.width, a.height
	ysize = w * h
	period = int(round(Gst.SECOND / a.fps))
	done = threading.Event()

	def Pull():
		n = 0
		while True:
			sample = sink.emit("pull-sample")
			if sample is None:
				break
			buf = sample.get_buffer()
			ok, info = buf.map(Gst.MapFlags.READ)
			if not ok:
				continue
			try:
				# The size's line first, as ffmpeg's -stats_mux_pre: the reader knows what is coming
				err.write(TAG + "{} {}\n".format(n, info.size).encode())
				err.flush()
				out.write(info.data)
				out.flush()
			finally:
				buf.unmap(info)
			n += 1
		done.set()

	threading.Thread(target=Pull, daemon=True).start()
	chroma = b"" if a.chain else bytes([128]) * (ysize // 2)
	inp = sys.stdin.buffer
	k = 0
	while True:
		y = inp.read(ysize)
		if not y or len(y) < ysize:
			break
		buf = Gst.Buffer.new_wrapped(y + chroma)
		buf.pts = k * period
		buf.duration = period
		if src.emit("push-buffer", buf) != Gst.FlowReturn.OK:
			break
		k += 1
	src.emit("end-of-stream")
	done.wait(5)
	pipe.set_state(Gst.State.NULL)


if __name__ == "__main__":
	Main()
