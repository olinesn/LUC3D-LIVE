"""
campy-live leaves a camera that sends no frame for a second out of the sets,
and takes it back once its frames come again. campy-live's run passes
Cameras a list of each camera's view of one host buffer (HostViews), and
leaving a camera out blanked its entry with `buffer[i] = 0`: the view became
the number 0, and taking the camera back failed (copyto() argument 1 must be
a numpy.ndarray, not int), which ended campy-live. Found on 7 December by a
camera unit whose link was held up.
"""

import threading, time

import numpy as np
import pytest

from luc3d_feeds import clock, livefeed
from luc3d_live_pose import live

FPS = 60


@pytest.mark.alone # times a 1.5 s hold of two cameras: beside other tests' load, a slow loop can blur it
def test_a_camera_left_out_comes_back_into_its_view(tmp_path):
	tag = "cb{}".format(id(tmp_path) % 100000)
	names = [livefeed.RingName(tag, c) for c in range(4)]
	writers = [livefeed.RingWriter(n, (16, 20, 1), np.uint8, frameRate=FPS, camera=c, cameraName="Camera{}".format(c))
		for c, n in enumerate(names)]
	said = []
	cams = live.Cameras(names, poll=0.0002, say=said.append)
	got = [] # (set number, each camera's own frame number)
	failed = []
	done = threading.Event()
	try:
		assert cams.Attach(wait=5)
		# As campy-live's run passes it: a list of each camera's view of one buffer (HostViews)
		buffer = np.full((4, 16, 20, 1), 7, np.uint8)
		out = [buffer[k] for k in range(4)]

		def Read():
			try:
				while not done.is_set():
					r = cams.NextSet(out, stop=done.is_set)
					if r is None:
						return
					got.append((r[0].number, list(r[0].own)))
			except Exception as e: # before the fix: TypeError from copyto when the cameras came back
				failed.append(repr(e))
		reader = threading.Thread(target=Read)
		reader.start()
		t0 = time.monotonic()
		for p in range(1, 241): # 4 s
			while time.monotonic() < t0 + p / FPS:
				time.sleep(0.0003)
			t = clock.HostNs()
			held = 60 < p <= 150 # cameras 2 and 3 send nothing for 1.5 s
			for c, w in enumerate(writers):
				if c >= 2 and held:
					continue
				w.Write(np.full((16, 20, 1), p % 251, np.uint8), p, t, p / FPS)
		time.sleep(0.3)
	finally:
		done.set()
		if "reader" in locals():
			reader.join(5)
		cams.Close()
		for w in writers:
			w.Close()
	assert not failed, failed
	# Left out, then taken back once their frames came again
	assert sum("No frame from Camera2" in s or "No frame from Camera3" in s for s in said) == 2, said
	assert sum("frames came again" in s for s in said) == 2, said
	# Each view is still the buffer's own, and the cameras' frames went into it: the last set's pixels
	assert all(isinstance(v, np.ndarray) and v.base is buffer for v in out), [type(v) for v in out]
	last = got[-1]
	assert last[1] == [last[0]] * 4, got[-5:]
	assert (buffer == last[0] % 251).all(), [int(buffer[k, 0, 0, 0]) for k in range(4)]
	# Every set after they came back is whole, one pulse's frames
	back = [g for g in got if g[0] > 190]
	assert back and all(g[1] == [g[0]] * 4 for g in back), back[:5]
