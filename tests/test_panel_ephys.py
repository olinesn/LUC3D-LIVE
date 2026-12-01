"""
The campy-session panel's Live ephys section: campy-ephys serve (luc3d_live_ephys/ephyslive.py) in a process of its
own, reading a stand-in SpikeGLX. Moved from campy's tests/test_panel.py.
"""

import json
import time
from campy import bookmarks, panel, session
from test_panel import FAKE_SDK, SERVE_PORT, raw, stub_panel # campy's tests (tests/conftest.py)


def test_the_ephys_section_reads_spikeglx_in_a_process_of_its_own(tmp_path, monkeypatch):
	# The page opens the section: the panel starts campy-ephys serve, which reads the stand-in SpikeGLX (a run going,
	# a probe of 32 channels) with read-only calls; the page's requests go through the panel with the page's key, and
	# on to the process with its own. Closing the section ends the process, and so does a page that stops asking
	from test_ephyslive import FakeState, Synthetic
	data, geometry, truth = Synthetic(seconds=2.0, n=32)
	# Camera pulses on the OneBox (spikeglx.stream [1, 0]), a bout of 120 (2 s) every 10 s from the run's 3rd second;
	# the Pico's status says 1,200 so far: the frames are numbered from 1,200 at the first bout the reading sees start
	state = FakeState(tmp_path, data, t_run=time.time(), camera={"fps": 60, "bit": 2, "bouts": [[3 + 10 * b, 120]
		for b in range(6)]})
	monkeypatch.setenv("FAKE_SGLX_STATE", str(state))
	monkeypatch.setattr(panel, "EPHYS_IDLE_S", 3)
	pico_status = tmp_path / "status.json"
	pico_status.write_text(json.dumps({"pulses": 1200, "bout": 3}))
	p, calls = stub_panel(SERVE_PORT + 60)
	p.ephys = panel.EphysView({"sdk": FAKE_SDK, "host": "127.0.0.1", "port": 4142, "stream": [1, 0]}, str(pico_status))
	key = "?t=" + p.token
	post = lambda path, body: raw(p, "POST", path + key, {"Content-Type": "application/json"}, json.dumps(body))
	try:
		code, said = raw(p, "GET", "/ephys.json" + key)
		assert code == 200 and said["open"] is False and said["status"]["open"] is False
		assert raw(p, "GET", "/ephys.json?t=wrong")[0] == 403
		assert post("/ephys", {"open": True})[0] == 200
		deadline, said = time.monotonic() + 60, {}
		while time.monotonic() < deadline:
			code, said = raw(p, "GET", "/ephys.json" + key + "&stream=1&snippets=0")
			if code == 200 and said.get("live") and said["live"]["spikes"]["sample"] and said.get("stream"):
				break
			time.sleep(0.3)
		assert said["status"]["open"] and said["health"]["reading"], said
		assert len(said["stream"]["x"]) == 32 and said["stream"]["threshold"] == [4.5] * 32
		assert said["live"]["scope"]["channels"] and len(said["live"]["rates"]["channel"]) == 32
		# Each spike's camera frame: numbered from the Pico's count once a bout's start is seen
		deadline = time.monotonic() + 30
		while time.monotonic() < deadline:
			code, said = raw(p, "GET", "/ephys.json" + key)
			if (said["health"].get("camera") or {}).get("known"):
				break
			time.sleep(0.3)
		assert said["health"]["camera"]["state"].startswith("counting camera pulses") and said["health"]["camera"]["known"]
		assert 1200 <= said["health"]["camera"]["frame"] < 1320 and said["health"]["camera"]["bout"] == 3
		code, said = raw(p, "GET", "/ephys.json" + key)
		numbered = [f for f in said["live"]["camera"]["frame"] if f >= 0]
		assert numbered and min(numbered) >= 1200 and all(f == -1 or f >= 1200 for f in said["live"]["camera"]["frame"])
		# The page's scope and threshold, on to the process
		assert post("/ephys-scope", {"channels": [3, 4, 5, 6]}) == (200, {"ok": True})
		assert post("/ephys-threshold", {"k": 6, "channel": 3}) == (200, {"ok": True})
		code, said = post("/ephys-threshold", {"k": 50})
		assert code == 409 and "2 to 20" in said["error"]
		time.sleep(0.5)
		code, said = raw(p, "GET", "/ephys.json" + key + "&stream=1")
		assert said["live"]["scope"]["channels"] == [3, 4, 5, 6] and said["stream"]["threshold"][3] == 6.0
		# Closing the section ends the process
		child = p.ephys.child
		assert post("/ephys", {"open": False})[0] == 200
		assert child.poll() is not None and p.ephys.Status()["open"] is False
		# Only reads: nothing set, started or stopped in SpikeGLX. Read once the process has ended: the stand-in
		# rewrites its state at every read, and Windows can't open a file while it's being replaced (GitHub's Windows
		# runner, 18 November)
		assert set(json.loads(state.read_text())["calls"]) == {"fetch"}
		# A page that stops asking (its tab closed): the process ends by itself
		post("/ephys", {"open": True})
		deadline = time.monotonic() + 60
		while not p.ephys.Running() and time.monotonic() < deadline:
			time.sleep(0.2)
		child = p.ephys.child
		# Ended by itself, and cleanly: what it said comes with a failure (a crash's traceback of every thread, from
		# faulthandler; it aborted once on GitHub's Linux runner, 29 November, with nothing to say why)
		assert child.wait(timeout=30) == 0, p.ephys.Output()
		assert "nothing asked for 3 s: ending." in p.ephys.Output()[-1], p.ephys.Output()
	finally:
		p.ephys.Shutdown()
		p.server.shutdown()
		p.server.server_close()
