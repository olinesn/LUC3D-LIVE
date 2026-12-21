"""
luc3d_live_ephys/ephyslive.py: live ephys from SpikeGLX. A synthetic Neuropixels 2.0
recording (noise, slow drifts, spikes planted at known samples and sites)
through the filter and the detector, from arrays, from a saved .bin/.meta,
and from a stand-in SpikeGLX (campy's tests/fake_sglx).
"""

import json, os, sys, time

import numpy as np
import pytest

from luc3d_live_ephys import ephyslive as el

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE_SDK = os.path.join(os.environ["CAMPY_TESTS"], "fake_sglx") # campy's stand-in SpikeGLX (tests/conftest.py)
RATE = 30000.0
UV = 0.62 / 8192 / 80 * 1e6 # uV per count: a Neuropixels 2.0 probe's


def Shape():
	"""An extracellular spike's shape, 61 samples: the trough at sample 20 (0.12 ms wide), a bump a third as big
	0.45 ms later (0.25 ms wide)."""
	t = np.arange(61) / 30.0 # ms
	return (-np.exp(-0.5 * ((t - 20 / 30.0) / 0.12) ** 2) + 0.35 * np.exp(-0.5 * ((t - 1.1) / 0.25) ** 2)).astype(
		np.float32)


def Synthetic(seconds=2.0, n=96, units=4, rate_hz=15.0, noise_uv=8.0, amp_uv=180.0, seed=1):
	"""int16 [samples, n], the geometry, and the planted spikes: [(trough sample, channel, unit)]."""
	rng = np.random.default_rng(seed)
	geometry = el.Geometry.Linear(n)
	T = int(seconds * RATE)
	t = np.arange(T) / RATE
	x = rng.normal(0, noise_uv, (T, n)).astype(np.float32)
	x += (300 * np.sin(2 * np.pi * 4 * t))[:, None] # common to every channel: the median takes it off
	x += 150 * np.sin(2 * np.pi * 2 * t[:, None] + rng.uniform(0, 6.28, n)[None, :]).astype(np.float32) # the high-pass
	shape = Shape()
	truth = []
	for u in range(units):
		ch = int((u + 0.5) * n / units) # spread along the probe
		d = np.hypot(geometry.x - geometry.x[ch], geometry.z - geometry.z[ch])
		spread = np.exp(-d / 35.0).astype(np.float32) # a unit seen on 10 to 20 sites, as on a Neuropixels probe
		at = 0
		while True:
			at += int(RATE * (0.004 + rng.exponential(1 / rate_hz)))
			if at + 41 >= T:
				break
			x[at - 20:at + 41] += amp_uv * shape[:, None] * spread[None, :]
			truth.append((at, ch, u))
	return np.clip(np.round(x / UV), -32768, 32767).astype(np.int16), geometry, sorted(truth)


def Engine(data, geometry, chunk_s=0.05, **kwargs):
	source = el.ReplaySource.FromArray(data, RATE, np.full(data.shape[1], UV, np.float32), geometry, speed=0,
		chunk_s=chunk_s)
	return el.Engine(source, **kwargs)


def RunAll(engine):
	"""Every spike, as Spikes, the source read to its end."""
	found = []
	engine.Start()
	add = engine.live.Add

	def Keep(first, filtered, spikes, camera=None):
		found.append(spikes)
		add(first, filtered, spikes, camera)
	engine.live.Add = Keep
	while engine.source.state != "ended":
		engine.Step()
	return el.Spikes(*(np.concatenate([getattr(s, k) for s in found]) for k in ("sample", "channel", "amplitude",
		"unit")), np.concatenate([s.waveforms for s in found]), np.concatenate([s.neighbors for s in found]))


@pytest.fixture(scope="module")
def recording():
	return Synthetic()


def Matched(spikes, truth, start, tolerance=4, radius_um=40.0, geometry=None):
	"""How many planted spikes after start were found (within tolerance samples, on a site within radius_um).
	Filtered forwards, a spike's trough comes up to 3 samples early."""
	hit = 0
	planted = [p for p in truth if p[0] >= start]
	for at, ch, _ in planted:
		near = np.abs(spikes.sample - at) <= tolerance
		if near.any():
			d = np.hypot(geometry.x[spikes.channel[near]] - geometry.x[ch], geometry.z[spikes.channel[near]] -
				geometry.z[ch])
			hit += bool((d <= radius_um).any())
	return hit, len(planted)


def test_finds_the_planted_spikes(recording):
	data, geometry, truth = recording
	spikes = RunAll(Engine(data, geometry))
	start = int(RATE * el.NOISE_BLOCK_S) + 100 # the first block measures the noise
	hit, planted = Matched(spikes, truth, start, geometry=geometry)
	assert planted > 50
	assert hit >= 0.95 * planted, (hit, planted)
	# One spike each: no second one from a spike's swing after its trough, nor on sites far from it. Beyond the
	# planted ones, only noise crossing 4.5 x its level: Gaussian noise does, about 0.1 to 0.2 times a second on
	# each channel
	planted_at = np.array([at for at, _, _ in truth])
	alone = [s for s in spikes.sample if np.abs(planted_at - s).min() > 60]
	assert len(alone) / (data.shape[1] * (len(data) - start) / RATE) < 0.3
	near = len(spikes) - len(alone)
	assert near <= 1.1 * len(truth), (near, len(truth))
	assert (spikes.unit == -1).all() # not sorted
	assert (spikes.amplitude < 0).all()


def test_same_spikes_however_the_samples_come(recording):
	"""Pieces of 50 ms, of 13 ms and of 0.5 s give the same spikes, to the sample and the waveform: so a recording
	replayed gives the spikes the live view showed."""
	data, geometry, _ = recording
	runs = [RunAll(Engine(data, geometry, chunk_s=c)) for c in (0.05, 0.013, 0.5)]
	for other in runs[1:]:
		assert np.array_equal(runs[0].sample, other.sample)
		assert np.array_equal(runs[0].channel, other.channel)
		assert np.allclose(runs[0].waveforms, other.waveforms, atol=1e-3)


def test_waveforms_in_kilosorts_window(recording):
	"""61 samples, the trough at sample 20 on the spike's own channel (its neighbors' column 0)."""
	data, geometry, truth = recording
	spikes = RunAll(Engine(data, geometry))
	assert spikes.waveforms.shape[1:] == (61, el.NEIGHBORS)
	assert (spikes.neighbors[:, 0] == spikes.channel).all()
	mean = spikes.waveforms[:, :, 0].mean(axis=0)
	assert int(np.argmin(mean)) == el.BEFORE
	assert np.allclose(spikes.waveforms[np.arange(len(spikes)), el.BEFORE, 0], spikes.amplitude)
	# Its 12 nearest sites, nearest first, all of them (a Neuropixels 2.0 probe's: within 90 um)
	nb = spikes.neighbors[0]
	assert (nb >= 0).all()
	d = np.hypot(geometry.x[nb] - geometry.x[nb[0]], geometry.z[nb] - geometry.z[nb[0]])
	assert d[0] == 0 and (np.diff(d) >= 0).all() and d.max() <= 90


def test_threshold_per_channel(recording):
	data, geometry, truth = recording
	engine = Engine(data, geometry)
	engine.Start()
	off = sorted({ch for _, ch, _ in truth})[0]
	engine.detector.SetThreshold(np.inf, channel=off)
	spikes = RunAll_from_started(engine)
	assert off not in set(spikes.channel.tolist())
	assert len(spikes) > 0


def RunAll_from_started(engine):
	found = []
	while engine.source.state != "ended":
		first, raw = engine.source.Read() or (None, None)
		if raw is None:
			break
		found.append(engine.detector.Feed(first, engine.filter.Apply(raw)))
	return el.Spikes(*(np.concatenate([getattr(s, k) for s in found]) for k in ("sample", "channel", "amplitude")))


class ByChannel:
	"""A stand-in live sorter: unit = channel // 32."""
	name = "test"

	def Assign(self, spikes):
		spikes.unit = (spikes.channel // 32).astype(np.int32)
		return spikes

	def Units(self):
		return []


def test_a_sorter_s_units_reach_the_view(recording):
	data, geometry, truth = recording
	engine = Engine(data, geometry, sorter=ByChannel())
	RunAll(engine)
	snap = engine.live.Snapshot(snippet_units=[0, 1, 2])
	assert set(snap["spikes"]["unit"]) <= {0, 1, 2}
	assert snap["rates"]["unit"] and all(r > 0 for r in snap["rates"]["unit"].values())
	for u, waves in snap["snippets"]["unit"].items():
		assert len(waves[0]) == 61


def test_a_request_that_sees_the_stream_sees_its_spike_finder(monkeypatch, recording):
	# campy-ephys serve answers the page's requests in threads of their own while the reading thread starts the
	# engine: the stream is set last, so a request that sees it finds the filter and spike finder made (one in
	# between found none, GitHub's Python 3.9 runner on 18 November)
	data, geometry, _ = recording
	source = el.ReplaySource.FromArray(data[:6000], RATE, np.full(data.shape[1], UV, np.float32), geometry, speed=0)
	engine = el.Engine(source)
	seen = []
	Real = el.Detector

	def Spy(*a, **k):
		seen.append(engine.stream)
		return Real(*a, **k)
	monkeypatch.setattr(el, "Detector", Spy)
	assert engine.Start()
	assert seen == [None] and engine.stream is not None and engine.detector is not None and engine.filter is not None


def test_the_view_s_envelope_and_spikes_since(recording):
	"""A view asking for what came since its last snapshot gets every millisecond bin and every spike once."""
	data, geometry, _ = recording
	engine = Engine(data, geometry, scope=[3, 50])
	engine.Start()
	live = engine.live
	bins, spikes = {}, []
	last_bin = last_sample = None
	while engine.source.state != "ended":
		engine.Step()
		snap = live.Snapshot(since_sample=last_sample, since_bin=last_bin)
		scope = snap["scope"]
		if scope["first_bin"] is not None and scope["min"][0]:
			for i in range(len(scope["min"][0])):
				assert scope["first_bin"] + i not in bins
				bins[scope["first_bin"] + i] = (scope["min"][0][i], scope["max"][1][i])
			last_bin = scope["first_bin"] + len(scope["min"][0]) - 1
		got = list(zip(snap["spikes"]["sample"], snap["spikes"]["channel"]))
		spikes += got
		if got:
			last_sample = got[-1][0]
	json.dumps(snap) # for the page
	# The bins are each millisecond's lowest (channel 3) and highest (channel 50) of the filtered samples
	filtered = el.Filter(engine.stream).Apply(data)
	keys = sorted(bins)
	assert keys == list(range(keys[0], keys[-1] + 1)) and len(keys) >= len(data) // live.bin - 1
	for b in keys[:50]:
		assert abs(bins[b][0] - filtered[b * 30:(b + 1) * 30, 3].min()) < 0.1
		assert abs(bins[b][1] - filtered[b * 30:(b + 1) * 30, 50].max()) < 0.1
	# Each spike once, in order (spikes at the same sample on two channels may both come)
	assert len(spikes) == len(set(spikes)) and [t for t, _ in spikes] == sorted(t for t, _ in spikes)
	assert len(spikes) == engine.stats["spikes"]


def WriteBin(folder, data, geometry, first_sample=1234, imro_np1=False):
	path = os.path.join(folder, "run_g0_t0.imec0.ap.bin")
	sync = np.zeros((len(data), 1), np.int16)
	np.hstack([data, sync]).tofile(path)
	n = data.shape[1]
	geom = "(NP2000,1,0,70)" + "".join("(0:{:g}:{:g}:1)".format(geometry.x[i], geometry.z[i]) for i in range(n))
	imro = "(0,{})".format(n) + "".join("({} 0 0 500 250 1)".format(i) for i in range(n)) if imro_np1 else \
		"(24,{})".format(n) + "".join("({} 0 0 0)".format(i) for i in range(n))
	with open(path[:-4] + ".meta", "w") as f:
		f.write("imSampRate=30000\nnSavedChans={}\nsnsApLfSy={},0,1\nimAiRangeMax=0.62\nimMaxInt=8192\n"
			"firstSample={}\n~snsGeomMap={}\n~imroTbl={}\n".format(n + 1, n, first_sample, geom, imro))
	return path


def test_replay_of_a_saved_recording(tmp_path, recording):
	data, geometry, _ = recording
	path = WriteBin(str(tmp_path), data[:15000], geometry)
	source = el.ReplaySource(path, speed=0, chunk_s=0.1)
	stream = source.Open()
	assert stream.rate == 30000 and len(stream.uv) == data.shape[1]
	assert np.allclose(stream.uv, UV)
	assert np.allclose(stream.geometry.x, geometry.x) and np.allclose(stream.geometry.z, geometry.z)
	got, firsts = [], []
	while True:
		piece = source.Read()
		if piece is None:
			break
		firsts.append(piece[0])
		got.append(piece[1])
	assert firsts[0] == 1234 and np.array_equal(np.concatenate(got), data[:15000])
	# A Neuropixels 1.0 probe's gain (500) from its imroTbl (in a folder of its own: Windows won't rewrite a file
	# still mapped)
	(tmp_path / "np1").mkdir()
	path = WriteBin(str(tmp_path / "np1"), data[:3000], geometry, imro_np1=True)
	assert np.allclose(el.ReplaySource(path).Open().uv, 0.62 / 8192 / 500 * 1e6)
	# An NP2013 (Neuropixels 2.0, 4 shanks): one gain for all (imChan0apGain 100), 2048 counts: 3.03 uV a count
	meta = path[:-4] + ".meta"
	text = open(meta).read().replace("imMaxInt=8192", "imMaxInt=2048") + "imChan0apGain=100\n"
	text = text.replace("~imroTbl=(0,", "~imroTbl=(2013,").replace(" 500 250 1)", " 0)")
	open(meta, "w").write(text)
	assert np.allclose(el.ReplaySource(path).Open().uv, 0.62 / 2048 / 100 * 1e6)


def test_replay_at_the_recorded_speed(tmp_path, recording):
	data, geometry, _ = recording
	source = el.ReplaySource.FromArray(data, RATE, np.full(data.shape[1], UV, np.float32), geometry, speed=1.0)
	source.Open()
	t0, total = time.monotonic(), 0
	while time.monotonic() - t0 < 0.3:
		piece = source.Read()
		total += 0 if piece is None else len(piece[1])
		time.sleep(0.01)
	assert 0.2 * RATE < total < 0.45 * RATE


def FakeState(tmp_path, data, **state):
	np.save(str(tmp_path / "ap.npy"), data)
	path = tmp_path / "sglx.json"
	path.write_text(json.dumps(dict({"open": True, "validated": True, "trigMode": "2", "running": True,
		"t_run": time.time() - 2.0, "ap_npy": str(tmp_path / "ap.npy"), "calls": []}, **state)))
	return path


class SimClock:
	"""Simulated time, for the stand-in SpikeGLX and the reader both: it moves only when the test sleeps, so a busy
	computer can't put the reader behind."""

	def __init__(self, t=1000.0):
		self.t = t

	def __call__(self):
		return self.t

	def sleep(self, seconds):
		self.t += seconds


def SimulatedSpikeGLX(tmp_path, monkeypatch, data, **state):
	"""The stand-in SpikeGLX on a simulated clock, its run 2 s old: the clock, for the reader too."""
	from campy import spikeglx
	clock = SimClock()
	monkeypatch.setattr(spikeglx.Sdk(FAKE_SDK), "Now", clock)
	path = FakeState(tmp_path, data, **dict({"t_run": clock() - 2.0}, **state))
	monkeypatch.setenv("FAKE_SGLX_STATE", str(path))
	return clock, path


def test_reads_spikeglx_live_with_read_only_calls(tmp_path, monkeypatch, recording):
	# On simulated time: the stand-in SpikeGLX's samples come with the test's clock, which moves only by the loop's
	# 20 ms pauses. On the computer's clock, a busy runner that held the test up for seconds put the reader that far
	# behind, and the reader skipped ahead as it should: the test failed on its gaps (2 gaps on dev's ARM CI, 19
	# December 2026; too few samples on GitHub's Python 3.9 five times on 29-30 November)
	data, geometry, truth = recording
	clock, state = SimulatedSpikeGLX(tmp_path, monkeypatch, data[:, :32])
	source = el.SpikeGLXSource(FAKE_SDK, clock=clock)
	engine = el.Engine(source)
	fetched = [] # when each read that brought samples asked SpikeGLX for them (the source's own clock for every_s)
	began = None
	# A second of the live stream, timed from the first piece, then on until a read finds no backlog
	for _ in range(500): # 10 s of simulated time
		piece_n = engine.Step()
		if piece_n:
			began = clock() if began is None else began
			fetched.append(source.fetched_at)
			if clock() - began >= 1.0 and piece_n < int(RATE * source.max_s):
				break
		clock.sleep(0.02)
	else:
		pytest.fail("not caught up in 10 s: {} pieces".format(len(fetched)))
	source.Close()
	assert engine.stream is not None and len(engine.stream.uv) == 32 and engine.stream.rate == 30000
	assert np.allclose(engine.stream.uv, UV)
	assert np.allclose(engine.stream.geometry.z, geometry.z[:32]) # from its geomMap, given in alphanumeric order
	assert engine.stats["samples"] > 0.8 * RATE and engine.stats["gaps"] == 0 and source.skipped == 0
	# Every sample from the first read's (50 ms before SpikeGLX's newest) to the last read's newest
	assert abs(engine.stats["samples"] - (int(RATE * 0.05) + RATE * (fetched[-1] - fetched[0]))) <= 1
	assert engine.stats["spikes"] > 0
	# At most a read every 50 ms (every_s), not one per 2 ms of samples, by the times the source asked SpikeGLX. The
	# 50 ms is the promise, not source.every_s: a reader set to pace faster would loosen a bound taken from it
	assert engine.stats["reads"] == len(fetched) > 10
	assert np.diff(fetched).min() >= 0.05 - 1e-9
	# Only fetches: nothing set, started or stopped
	calls = json.loads(state.read_text())["calls"]
	assert set(calls) == {"fetch"}
	# A call that changes SpikeGLX can't be made through it
	with pytest.raises(el.EphysError):
		source.sdk.c_sglx_setRecordingEnable


def test_serve_ends_its_threads_before_closing_spikeglx_s_connection(tmp_path, monkeypatch, recording):
	# campy-ephys serve, ending (nothing asked for idle_s), while its reading thread is inside a fetch: the connection
	# to SpikeGLX is closed only once that fetch has returned, and serve returns with none of its threads running. It
	# closed the handle under the fetch and left the interpreter to shut down with the reading thread still inside
	# SpikeGLX's library (the panel's campy-ephys serve aborted as it ended, GitHub's Linux runner, 29 November)
	import argparse, threading
	from campy import spikeglx
	data, _, _ = recording
	monkeypatch.setenv("FAKE_SGLX_STATE", str(FakeState(tmp_path, data[:, :16])))
	monkeypatch.setenv("CAMPY_EPHYS_KEY", "k")
	monkeypatch.setattr(el, "LowerPriority", lambda: None) # not this test's process
	sdk = spikeglx.Sdk(FAKE_SDK)
	fetching, ending, closed_during_fetch = threading.Event(), threading.Event(), []
	Fetch, Destroy = sdk.c_sglx_fetch, sdk.c_sglx_destroyHandle

	def SlowFetch(*a):
		fetching.set()
		try:
			got = Fetch(*a)
			if ending.wait(0.05): # serve is ending while this fetch runs: SpikeGLX takes a while to answer
				time.sleep(1.0)
			return got
		finally:
			fetching.clear()

	def Destroyed(h):
		closed_during_fetch.append(fetching.is_set())
		return Destroy(h)
	monkeypatch.setattr(sdk, "c_sglx_fetch", SlowFetch)
	monkeypatch.setattr(sdk, "c_sglx_destroyHandle", Destroyed)
	said = []

	def Out(line, flush=False):
		said.append(line)
		if "nothing asked" in line: # the moment it ends: with a fetch under way
			assert fetching.wait(5)
			ending.set()
	before = set(threading.enumerate())
	args = argparse.Namespace(replay=None, sdk=FAKE_SDK, host="127.0.0.1", port=4142, ip=0, spikeglx_filter=False,
		speed=1.0, threshold=4.5, idle_s=1.0, parent=0, obx_ip=-1, camera_bit=2, pico_status=None, templates=None,
		match="0", threads=1, no_drift=False)
	assert el.Serve(args, out=Out) == 0
	assert said[0].startswith("EPHYS_PORT ") and "nothing asked for 1 s" in said[-1]
	assert closed_during_fetch == [False]
	assert not [t.name for t in set(threading.enumerate()) - before if t.is_alive()]


def test_ctrl_c_ends_serve_through_stop(tmp_path, monkeypatch, recording):
	# Ctrl-C while campy-ephys serve waits: its own handler marks the press, raising nothing, and serve ends through
	# Stop as Ctrl-C did; a second Ctrl-C during Stop (the panel's "Ctrl-C again closes now") is only marked too, so
	# Stop isn't left halfway with SpikeGLX's connection open under the reading thread. The handler is put back after.
	# Python's own KeyboardInterrupt could escape the loop's except on Python 3.14, at its jump back, and serve then
	# ended without Stop (campy/ctrlc.py)
	import argparse, signal, threading
	data, _, _ = recording
	monkeypatch.setenv("FAKE_SGLX_STATE", str(FakeState(tmp_path, data[:, :16])))
	monkeypatch.setenv("CAMPY_EPHYS_KEY", "k")
	monkeypatch.setattr(el, "LowerPriority", lambda: None) # not this test's process
	previous = signal.signal(signal.SIGINT, signal.default_int_handler) # as from a console
	returned = []

	def ParentAlive(pid): # the loop's look at its parent, each half second: Ctrl-C comes here
		if not returned:
			signal.raise_signal(signal.SIGINT)
			returned.append("loop")
		return True
	Stop = el.Stop

	def Stopping(*a, **k):
		signal.raise_signal(signal.SIGINT)
		returned.append("Stop")
		return Stop(*a, **k)
	monkeypatch.setattr(el, "ParentAlive", ParentAlive)
	monkeypatch.setattr(el, "Stop", Stopping)
	said = []
	before = set(threading.enumerate())
	args = argparse.Namespace(replay=None, sdk=FAKE_SDK, host="127.0.0.1", port=4142, ip=0, spikeglx_filter=False,
		speed=1.0, threshold=4.5, idle_s=60.0, parent=os.getpid(), obx_ip=-1, camera_bit=2, pico_status=None,
		templates=None, match="0", threads=1, no_drift=False)
	try:
		try:
			code = el.Serve(args, out=lambda line, flush=False: said.append(line))
		except KeyboardInterrupt: # not out of the test: it would end pytest
			pytest.fail("Ctrl-C ended campy-ephys serve with a KeyboardInterrupt ({})".format(returned))
		assert code == 0 and returned == ["loop", "Stop"], (code, returned)
		assert not [line for line in said if "ending." in line], said # neither idle nor its parent gone: Ctrl-C
		assert not [t.name for t in set(threading.enumerate()) - before if t.is_alive()]
		assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
	finally:
		signal.signal(signal.SIGINT, previous)


def test_serve_with_a_read_that_never_returns_leaves_spikeglx_s_connection_open():
	# A call into SpikeGLX's SDK that doesn't return: serve says so after its wait, doesn't close the handle under
	# it, and returns 3, for which Main ends the process without the interpreter's shutdown
	import threading, types
	release = threading.Event()
	reader = threading.Thread(target=release.wait, daemon=True, name="campy ephys reader")
	reader.start()
	server = types.SimpleNamespace(shutdown=lambda: None, server_close=lambda: None)
	serving = threading.Thread(target=lambda: None)
	serving.start()
	closed, said = [], []
	source = types.SimpleNamespace(Close=lambda: closed.append(True))
	try:
		code = el.Stop({}, server, serving, reader, types.SimpleNamespace(worker=None), source,
			out=lambda line, flush=False: said.append(line), timeout=0.3)
	finally:
		release.set()
	assert code == 3 and not closed
	assert said == ["campy-ephys serve: campy ephys reader still running after 0.3 s: ending without closing "
		"SpikeGLX's connection."]


def test_no_run_then_a_run(tmp_path, monkeypatch, recording):
	data, geometry, _ = recording
	state = FakeState(tmp_path, data[:, :16], running=False, t_run=None)
	monkeypatch.setenv("FAKE_SGLX_STATE", str(state))
	source = el.SpikeGLXSource(FAKE_SDK)
	engine = el.Engine(source)
	assert engine.Step() == 0 and engine.stream is None
	assert source.state == "SpikeGLX runs no run"
	s = json.loads(state.read_text())
	s.update(running=True, t_run=time.time() - 1.0)
	state.write_text(json.dumps(s))
	got = 0
	t0 = time.monotonic()
	while not got and time.monotonic() - t0 < 2:
		got = engine.Step()
		time.sleep(0.02)
	assert got > 0 and engine.stream is not None
	source.Close()


@pytest.mark.parametrize("held_s, filtered, said, gaps, refused", [(1.2, False, None, 0, False),
	(1.7, False, None, 1, False), (4.6, False, None, 1, True), (0.8, True, None, 1, True),
	(4.6, False, "FETCH: something else.", 1, True)],
	ids=["held1.2", "held1.7", "held4.6-too-late", "filtered-held0.8-too-late", "held4.6-other-error"])
def test_falls_behind_then_skips_ahead(tmp_path, monkeypatch, recording, held_s, filtered, said, gaps, refused):
	# The reader held up held_s (this computer busy), on simulated time. Once a read of max_s (0.5 s) leaves it more
	# than max_lag_s (1 s) behind, it goes on from SpikeGLX's newest samples and counts the ones it skipped: held up
	# 1.2 s, it catches up; 1.7 s, it skips ahead once. Held up longer than SpikeGLX keeps the samples (the stand-in's
	# 4 s; the filtered band's 0.5 s), SpikeGLX refuses the read ("FETCH: Too late."), and the reader goes on from the
	# newest at once: one gap, and none of the old samples read. Asking on from where it was, it was refused again
	# and again, and read nothing more (the stand-in that gave the oldest it had instead made it read 0.5 s of them,
	# then skip to the newest: 2 gaps for one hold-up; dev's ARM CI, 19 December 2026, with the computer's clock). A
	# read refused with another error, more than max_lag_s behind, the same
	data, geometry, _ = recording
	clock, _ = SimulatedSpikeGLX(tmp_path, monkeypatch, data[:, :8], **({"too_late": said} if said else {}))
	source = el.SpikeGLXSource(FAKE_SDK, filtered=filtered, clock=clock)
	engine = el.Engine(source)
	pieces = [] # (first sample, samples) of each read

	def ReadFor(seconds):
		end = clock() + seconds
		while clock() < end:
			n = engine.Step()
			if n:
				pieces.append((engine.expected - n, n))
			clock.sleep(0.02)
	assert engine.Step() > 0
	first = engine.expected - engine.stats["samples"] # the first read's first sample
	ReadFor(0.5)
	assert engine.stats["gaps"] == 0 and source.skipped == 0
	clock.sleep(held_s)
	stopped, newest, before = engine.expected, source.Count(), len(pieces)
	ReadFor(1.0)
	assert engine.stats["gaps"] == gaps
	# Skipped as falling behind: SpikeGLX doesn't say how many of them it no longer had
	assert (source.skipped > 0) == (gaps > 0) and source.unavailable == 0
	after = pieces[before:]
	assert after, "nothing read after the hold-up"
	if refused: # on from SpikeGLX's newest samples at once: none of the old ones read
		assert after[0][0] >= newest - int(RATE * 0.1)
	else: # on from where it was
		assert after[0][0] == stopped
	# Each sample from the first on was read or skipped, once
	assert engine.stats["samples"] + source.skipped == engine.expected - first
	# On SpikeGLX's newest samples again
	assert source.Lag() is not None and source.Lag() < source.max_lag_s
	assert source.Count() - engine.expected < RATE * 0.1
	source.Close()


def test_bench_on_a_replay(tmp_path, recording, capsys):
	data, geometry, _ = recording
	path = WriteBin(str(tmp_path), data, geometry)
	out = tmp_path / "bench.json"
	assert el.Main(["bench", "--replay", path, "--speed", "0", "--seconds", "20", "--json", str(out),
		"--priority", "normal"]) == 0
	summary = json.loads(out.read_text())
	assert summary["samples"] == len(data) and summary["spikes"] > 50 and summary["gaps"] == 0
	assert "done:" in capsys.readouterr().out


def test_each_spike_gets_its_camera_frame(tmp_path, monkeypatch, recording):
	# The stand-in SpikeGLX's OneBox carries camera pulses at 60 a second, in three bouts on the run's clock: the first
	# under way when the reading starts (1.5 s into the run), so not numbered; the next two each after a quiet
	# second and a half. The Pico's status says 210 pulses so far (bout 1), then 270 once bout 2 has ended: bout 2's
	# frames are 210 to 269, bout 3's 270 to 329, and a spike's frame is the last pulse's before it, none between bouts
	import threading
	data, geometry, truth = recording
	obx_rate, fps = 30303.0, 60.0
	bouts = [[0.5, 210], [5.5, 60], [8.0, 60]]
	state = FakeState(tmp_path, data[:, :32], camera={"fps": fps, "bit": 2, "bouts": bouts}, t_run=time.time() - 1.5)
	monkeypatch.setenv("FAKE_SGLX_STATE", str(state))
	status = tmp_path / "status.json"
	status.write_text(json.dumps({"pulses": 210, "bout": 1}))
	t_run = json.loads(state.read_text())["t_run"]
	threading.Timer(t_run + 7.2 - time.time(), lambda: status.write_text(json.dumps({"pulses": 270, "bout": 2}))).start()
	source = el.SpikeGLXSource(FAKE_SDK)
	frames = el.CameraFrames(source, obx_ip=0, camera_bit=2, pico_status=str(status))
	engine = el.Engine(source, frames=frames)
	found = []
	engine.Start()
	add = engine.live.Add
	engine.live.Add = lambda first, x, s, camera=None: (found.append(s), add(first, x, s, camera))
	while time.time() - t_run < 9.6:
		if not engine.Step():
			time.sleep(0.01)
	source.Close()
	sample = np.concatenate([s.sample for s in found])
	frame = np.concatenate([s.frame for s in found])
	# The frames worked out from the plan: each pulse's first OneBox sample, and its number
	rises, numbers = [], []
	for (start, n), base in zip(bouts, (None, 210, 270)):
		r = np.ceil((start + np.arange(n) / fps) * obx_rate).astype(np.int64)
		rises.append(r)
		numbers.append(-np.ones(n, np.int64) if base is None else base + np.arange(n))
	rises, numbers = np.concatenate(rises), np.concatenate(numbers)
	obx = np.round(sample * obx_rate / RATE).astype(np.int64)
	k = np.searchsorted(rises, obx, side="right") - 1
	in_frame = (k >= 0) & (obx - rises[np.maximum(k, 0)] <= 1.5 * obx_rate / fps)
	expected = np.where(in_frame, numbers[np.maximum(k, 0)], -1)
	clear = np.abs(obx - rises[np.maximum(k, 0)]) > 2 # not within 2 samples of a pulse's first
	assert (frame[clear] == expected[clear]).all(), list(zip(sample[clear][frame[clear] != expected[clear]],
		frame[clear][frame[clear] != expected[clear]], expected[clear][frame[clear] != expected[clear]]))[:5]
	# Spikes in all three cases
	t = sample / RATE
	assert ((t > 5.6) & (t < 6.4) & (frame >= 210) & (frame < 270)).sum() > 10
	assert ((t > 8.1) & (t < 8.9) & (frame >= 270) & (frame < 330)).sum() > 10
	assert ((t > 2.2) & (t < 3.9)).sum() > 10 and (frame[(t > 2.2) & (t < 3.9)] == -1).all() # bout 1: not numbered
	assert (frame[(t > 4.1) & (t < 5.4)] == -1).all() and (frame[(t > 6.6) & (t < 7.9)] == -1).all() # between bouts
	# The view's camera ticks and its status
	snap = engine.live.Snapshot()
	assert set(range(270, 330)) <= set(snap["camera"]["frame"])
	assert frames.Status()["known"] and frames.Status()["frame"] == 329 and frames.Status()["bout"] == 2
