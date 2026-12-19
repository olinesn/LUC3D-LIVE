"""
What showing campy-live-view's audio strip costs Qt's thread, each time it is shown, the way before (pull request
748: the section's whole picture copied, each strip put in it, a new QPixmap of it and a QLabel painting that) and
the way now (liveviewqt.AudioView: each tape's new pixels added, each strip painted from them where it is placed),
with the widget painted at once (repaint) so that the paint is timed too. The two are timed alternately on one
section at the same moments, so they show the same strips.

The section reads a ring written as RECORDER writes it (campy's tests' stand-in, tests/fake_recorder/ringwav.py: two
250 kHz channels, 8,192 samples a step, each written 20 ms after its last sample), looking every 10 ms, on a clock of
the bench's own (shown 60 times a second); only the showing is timed, by time.perf_counter.

Out (printed, and a .json): for each way, the time a show took (ms: p50, p99, mean) and its total a second at 55
shows a second (the Dell Pro Tower Plus's, 18 December 2026).

    python bench/live_audio_show_cost.py out.json [--width 1920] [--shows 1200] [--screen]

--screen shows the widgets on the screen (else Qt's offscreen platform: nothing is put on a screen).
"""

import argparse, json, os, sys, tempfile, time, types

import numpy as np

RATE, STEP = 250000, 8192


def CampyTests():
	# campy's tests folder, for its stand-in RECORDER (tests/fake_recorder): the checkout campy is installed from
	# (pip install -e), or CAMPY_TESTS, as LUC3D-LIVE's tests/conftest.py finds it
	import campy
	return os.environ.get("CAMPY_TESTS") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(campy.__file__))),
		"tests")


def main(argv=None):
	p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
	p.add_argument("out")
	p.add_argument("--width", type=int, default=1920)
	p.add_argument("--shows", type=int, default=1200)
	p.add_argument("--screen", action="store_true")
	a = p.parse_args(argv)
	sys.path.insert(0, CampyTests())
	if not a.screen:
		os.environ["QT_QPA_PLATFORM"] = "offscreen"
	from PyQt5 import QtGui, QtWidgets
	from campy import liveaudio
	from luc3d_live import liveviewqt
	from fake_recorder.ringwav import RingWriter
	app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
	clock = [0.0]
	liveaudio.time = types.SimpleNamespace(perf_counter=lambda: clock[0], monotonic=lambda: clock[0],
		sleep=lambda s: clock.__setitem__(0, clock[0] + s))
	folder = tempfile.mkdtemp(prefix="bench-audio-show-")
	ring = RingWriter(os.path.join(folder, "ring.wav"), RATE, 2, 1 << 20)
	rng = np.random.default_rng(0)
	section = liveaudio.Section(lambda: folder)
	h = section.Height(2)
	section.Want(a.width, h)
	old = QtWidgets.QLabel()
	old.setFixedSize(a.width, h)
	old.show()
	new = liveviewqt.AudioView(types.SimpleNamespace(audioPaintMs=[]))
	new.setFixedSize(a.width, h)
	new.show()
	app.processEvents()
	times = {"before": [], "now": []}
	steps, ms, shown = 0, 0, 0
	while shown < a.shows:
		clock[0] = ms / 1000
		while (steps + 1) * STEP / RATE + 0.02 <= clock[0]:
			x = rng.normal(0, 0.01, (STEP, 2))
			ring.Write(np.round(np.clip(x, -1, 0.9999) * 32767).astype("<i2").tobytes())
			steps += 1
		if ms % 10 == 0:
			section.Look(now=clock[0])
		if ms >= 1500 and ms % 17 == 0 and section.Drawn()[1]:
			now = clock[0]
			for way in (("before", "now") if shown % 2 else ("now", "before")):
				start = time.perf_counter()
				if way == "before":
					image = np.ascontiguousarray(section.Picture(now))
					pw = image.shape[1]
					old.setPixmap(QtGui.QPixmap.fromImage(QtGui.QImage(image.data, pw, image.shape[0], image.strides[0],
						QtGui.QImage.Format_BGR888)))
					old.repaint()
				else:
					new.Show(section, now)
					new.repaint()
				times[way].append((time.perf_counter() - start) * 1e3)
			shown += 1
		ms += 1
	out = {"width": a.width, "height": h, "screen": a.screen, "shows": a.shows, "platform": app.platformName()}
	for way, t in times.items():
		t = np.array(t[len(t) // 10:]) # the first tenth left out (warming up)
		out[way] = {"p50": round(float(np.percentile(t, 50)), 3), "p99": round(float(np.percentile(t, 99)), 3),
			"mean": round(float(t.mean()), 3), "ms_a_second_at_55": round(float(t.mean()) * 55, 1)}
	with open(a.out, "w") as f:
		json.dump(out, f, indent=1)
	print(json.dumps(out, indent=1))


if __name__ == "__main__":
	sys.exit(main())
