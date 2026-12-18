"""
campy-live-view's audio section (u, --audio; campy's campy/liveaudio.py reads
RECORDER's files and ring buffer): off at first, u shows it and starts its
thread, u again hides it and stops it. Moved here from campy's
tests/test_liveaudio.py, whose other tests are of campy/liveaudio.py itself.
"""

import os, time

import numpy as np
import pytest

pytest.importorskip("cv2")

from campy import liveaudio
from luc3d_live import liveview


def test_the_viewer_s_audio_key_is_off_at_first(tmp_path):
	# u (or --audio) shows the section and starts its thread; u again hides it and stops the thread
	args = liveview.ParseArgs(["--no-window", "--priority", "normal", "--cameras", "1", "--name", "audiotest"])
	viewer = liveview.Viewer(args)
	try:
		assert not viewer.showAudio and viewer.audio is None
		recording = tmp_path / "2026-12-10_16-14-36"
		viewer.recording = str(recording)
		assert viewer.AudioFolder() == os.path.join(str(recording), "audio")
		assert viewer.Key(ord("u"))
		assert viewer.showAudio and viewer.audio.Running()
		deadline = time.monotonic() + 5
		while time.monotonic() < deadline and "none in this recording" not in viewer.audio.said:
			time.sleep(0.02)
		assert "none in this recording" in viewer.audio.said
		assert "u audio" in viewer.PanelText(None)[-1][0]
		canvas = np.zeros((400, 600, 3), np.uint8)
		viewer.Buttons(canvas, 0, 0, 600)
		assert any(key == ord("u") for *_, key in viewer.buttons)
		viewer.Key(ord("u"))
		assert not viewer.showAudio and not viewer.audio.Running()
		assert "audio_look_ms" in viewer.Summary(1.0)
		viewer.audio.lastRing = liveaudio.RingTail(str(tmp_path / "ring.wav")) # as once it has read a ring
		viewer.audio.lastRing.torn = 1
		assert viewer.Summary(1.0)["audio_ring"] == {"moves": 0, "skipped": 0, "refused": 0, "torn": 1, "unsure": 0}
	finally:
		viewer.Close()
	on = liveview.Viewer(liveview.ParseArgs(["--no-window", "--cameras", "1", "--name", "audiotest", "--audio",
		"--audio-folder", str(tmp_path), "--audio-khz", "30,110", "--audio-seconds", "3"]))
	try:
		assert on.showAudio and on.audio.Running() and on.AudioFolder() == str(tmp_path)
		assert on.audio.band == (30.0, 110.0) and on.audio.seconds == 3.0
	finally:
		on.Close()
	assert not on.audio.Running()
	with pytest.raises(SystemExit):
		liveview.ParseArgs(["--audio-khz", "125,20"])
