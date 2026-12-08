"""
campy-live --stall-ms: camera units send their frames over a network, so a
hold-up of one unit's link stalls its cameras. With --stall-ms 50, a unit's
2 cameras that send nothing for 300 ms are left out after about 50 ms, the
other cameras' sets go on meanwhile, and they are taken back, paired by host
time, once their frames come again. With the default (1 s), every set waits
the whole 300 ms.
"""

import threading, time

import numpy as np
import pytest

from luc3d_feeds import clock, livefeed
from luc3d_live_pose import live

FPS = 60


def Run(tag, stall_s):
	names = [livefeed.RingName(tag, c) for c in range(4)]
	writers = [livefeed.RingWriter(n, (16, 20, 1), np.uint8, frameRate=FPS, camera=c, cameraName="Camera{}".format(c))
		for c, n in enumerate(names)]
	said = []
	cams = live.Cameras(names, poll=0.0002, say=said.append, stall_s=stall_s)
	got = [] # (when, set number, each camera's own frame number)
	done = threading.Event()
	try:
		assert cams.Attach(wait=5)
		# As campy-live's run passes it: a list of each camera's view of one buffer (HostViews)
		buffer = np.full((4, 16, 20, 1), 7, np.uint8)
		out = [buffer[k] for k in range(4)]

		def Read():
			while not done.is_set():
				r = cams.NextSet(out, stop=done.is_set)
				if r is None:
					return
				got.append((time.monotonic(), r[0].number, list(r[0].own)))
		reader = threading.Thread(target=Read)
		reader.start()
		t0 = time.monotonic()
		for p in range(1, 151): # 2.5 s
			while time.monotonic() < t0 + p / FPS:
				time.sleep(0.0003)
			t = clock.HostNs()
			held = 60 < p <= 78 # the second unit's link held for 300 ms: its cameras' frames don't come
			for c, w in enumerate(writers):
				if c >= 2 and held:
					continue
				w.Write(np.full((16, 20, 1), p % 251, np.uint8), p, t, p / FPS)
		time.sleep(0.2)
	finally:
		done.set()
		if "reader" in locals():
			reader.join(5)
		cams.Close()
		for w in writers:
			w.Close()
	return got, said, cams, out


def LongestWait(got, first, last):
	# The longest time between two sets, from set first to set last
	times = [t for t, n, _ in got if first <= n <= last]
	return max(np.diff(times)) if len(times) > 1 else float("inf")


@pytest.mark.alone # times gaps of tens of ms: beside other tests' load, a slow loop can pass for one
def test_a_unit_held_for_300_ms_is_left_out_after_the_stall_ms(tmp_path):
	got, said, cams, out = Run("st{}".format(id(tmp_path) % 100000), 0.05)
	# Left out after about 50 ms, and the first unit's sets came on meanwhile
	assert sum("No frame from Camera2" in s or "No frame from Camera3" in s for s in said) == 2, said
	assert LongestWait(got, 50, 100) < 0.15, LongestWait(got, 50, 100)
	without = [g for g in got if g[2][2] == -1 and g[2][3] == -1]
	assert len(without) >= 10, got
	assert all(g[2][0] == g[2][1] == g[1] for g in without) # the others still paired
	# Taken back once their frames came again: every set whole and one pulse's frames from then on
	assert sum("frames came again" in s for s in said) == 2, said
	back = [g for g in got if g[1] > 100]
	assert back and all(g[2] == [g[1]] * 4 for g in back), back[:5]
	# Its view was blanked in place while left out, and it is still the buffer's view: before, it became the
	# number 0 and taking the camera back failed (copyto() argument 1 must be a numpy.ndarray, not int)
	assert all(isinstance(v, np.ndarray) and v.base is not None for v in out), [type(v) for v in out]


@pytest.mark.alone
def test_the_default_stall_waits_for_the_held_unit(tmp_path):
	got, said, cams, out = Run("sd{}".format(id(tmp_path) % 100000), None)
	assert not any("No frame from" in s for s in said), said
	# Every set waits for the held cameras: one wait of about the hold's 300 ms, then the frames since, at once
	assert LongestWait(got, 50, 100) > 0.25, LongestWait(got, 50, 100)
	assert all(-1 not in g[2] for g in got)
