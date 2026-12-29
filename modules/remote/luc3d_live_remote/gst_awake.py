"""
Keeps a Jetson's video encoder awake: blank pictures into an encoder of their
own, as fast as it takes them, their stream thrown away (rig --gst-awake).

A Jetson clocks its encoder by how busy it is. Two cameras at 60 fps are so
little work that a Jetson AGX Orin's runs at a fifth of its speed, and each
frame waits for it. Work beside the cameras' brings the clock up, with no
change to the computer's settings. Side is the pictures' width and height:
the larger, the higher the clock and the more power.

Runs until its stdin ends (closed, or whoever started it is gone). Run by the
system's Python, as gst_encode.py.
"""

import argparse, os, signal, sys, threading

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst


def Pipeline(side):
	return ("videotestsrc pattern=black is-live=false ! video/x-raw,format=NV12,width={s},height={s},framerate=60/1 ! "
		"nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! nvv4l2h265enc maxperf-enable=true preset-level=1 "
		"iframeinterval=3600 ! fakesink sync=false").format(s=side)


def Main(argv=None):
	p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
	p.add_argument("--side", type=int, default=256)
	a = p.parse_args(argv)
	signal.signal(signal.SIGINT, signal.SIG_IGN) # Ctrl-C is the rig side's: its end closes stdin
	Gst.init(None)
	pipe = Gst.parse_launch(Pipeline(a.side))
	bus = pipe.get_bus()

	def Watch():
		m = bus.timed_pop_filtered(Gst.CLOCK_TIME_NONE, Gst.MessageType.ERROR | Gst.MessageType.EOS)
		sys.stderr.write("{}\n".format(m.parse_error()[0].message if m.type == Gst.MessageType.ERROR else "end of stream"))
		sys.stderr.flush()
		os._exit(1)

	threading.Thread(target=Watch, daemon=True).start()
	pipe.set_state(Gst.State.PLAYING)
	sys.stdin.buffer.read()
	pipe.set_state(Gst.State.NULL)


if __name__ == "__main__":
	Main()
