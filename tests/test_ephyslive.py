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


def SimulatedSpikeGLX(tmp_path, monkeypatch, data, run_s=2.0, **state):
	"""The stand-in SpikeGLX on a simulated clock, its run run_s old: the clock, for the reader too."""
	from campy import spikeglx
	clock = SimClock()
	monkeypatch.setattr(spikeglx.Sdk(FAKE_SDK), "Now", clock)
	path = FakeState(tmp_path, data, **dict({"t_run": clock() - run_s}, **state))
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


FPS, OBX_RATE = 60.0, 30303.0 # the stand-in OneBox's camera pulses, and its sample rate


class StandInPico:
	"""The Pico's side, for CameraFrames: chronic_control.py's own Session writes its own status.json, its "pulses"
	counted from the board's own report of each camera train's end ('cam <train> <pulses> <first rise> <last fall>'),
	at the run's times in writes ([run s, that train's pulses], on the test's simulated clock). Before the first, it
	says no pulses yet."""

	def __init__(self, tmp_path, writes):
		# campy's chronicrecord folder, beside its tests folder (CAMPY_TESTS, set by tests/conftest.py)
		sys.path.insert(0, os.path.join(os.path.dirname(os.environ["CAMPY_TESTS"]), "chronicrecord"))
		import chronic_control as cc
		self.session = cc.Session(cc.Settings(), "COM0", str(tmp_path / "pico"), str(tmp_path / "pico_logs"))
		self.session.t0_wall = time.time() - 1.0 # its status's bout: the first's (its gate open 1 s in)
		self.writes, self.train = [list(w) for w in writes], 0
		self.path = os.path.join(self.session.state_dir, "status.json")
		self.session.WriteStatus()

	def At(self, run_s):
		while self.writes and self.writes[0][0] <= run_s:
			_, pulses = self.writes.pop(0)
			self.session.OnReport("cam {} {} 0 0".format(self.train, pulses))
			self.train += 1
			self.session.WriteStatus()


def CameraRun(tmp_path, monkeypatch, recording, bouts, writes, until_s, hold=None, too_late=None, in_read=False,
	filter_x=0.0):
	"""The live reader with CameraFrames, on simulated time: the stand-in SpikeGLX's OneBox carries camera pulses at
	60 a second in bouts ([start s from the run's start, pulses], ...), and a StandInPico writes its status at the
	run's times in writes. Reading starts 1.5 s into the run and goes on to until_s. hold: (s, seconds): once the run
	is s old, the reader is held up that long between two reads (this computer busy), while the Pico writes on.
	Returns the spikes found (their samples and frames), every camera pulse the reader found (its OneBox sample) with
	the frame it gave the view then and the one it has for it at the end, the CameraFrames, and its status after each
	read ([run s, status], with ahead_s: how far the OneBox has been read past where the probe's next read starts).
	too_late: the stand-in SpikeGLX's error for a read older than it keeps (default its own). filter_x: the filter and
	spike finder, between the probe's read and the OneBox's, take this many times as long as the samples they are given.
	in_read: held up there, not between two reads."""
	data, geometry, truth = recording
	clock, _ = SimulatedSpikeGLX(tmp_path, monkeypatch, data[:, :32], run_s=1.5,
		camera={"fps": FPS, "bit": 2, "bouts": bouts}, **({"too_late": too_late} if too_late else {}))
	t_run = clock() - 1.5
	pico = StandInPico(tmp_path, writes)
	source = el.SpikeGLXSource(FAKE_SDK, clock=clock)
	frames = el.CameraFrames(source, obx_ip=0, camera_bit=2, pico_status=pico.path)
	engine = el.Engine(source, frames=frames)
	found, ticks, statuses = [], [], []
	Update = frames.Update

	def AfterFilter(first, n):
		nonlocal hold
		clock.sleep(filter_x * n / RATE)
		if in_read and hold is not None and clock() - t_run >= hold[0]:
			clock.sleep(hold[1])
			hold = None
		pico.At(clock() - t_run)
		return Update(first, n)
	frames.Update = AfterFilter
	assert engine.Start()
	add = engine.live.Add

	def Add(first, x, s, camera=None):
		found.append(s)
		ticks.append(camera[1])
		return add(first, x, s, camera)
	engine.live.Add = Add
	while clock() - t_run < until_s:
		engine.Step()
		statuses.append((clock() - t_run, dict(frames.Status(), ahead_s=frames.next / OBX_RATE - source.next / RATE)))
		if hold is not None and not in_read and clock() - t_run >= hold[0]:
			clock.sleep(hold[1]) # held up between this read and the next
			hold = None
		else:
			clock.sleep(0.02)
		pico.At(clock() - t_run)
	source.Close()
	sample = np.concatenate([s.sample for s in found])
	frame = np.concatenate([s.frame for s in found])
	given = np.concatenate(ticks)
	assert len(given) == len(frames.rises) < 4000 # every pulse found, in order, none dropped from its list
	return sample, frame, frames.rises.copy(), given, frames.frames.copy(), frames, statuses


def TrueFrames(bouts, obx):
	"""Each OneBox sample's camera frame, as campy's cameras number them: the last pulse's before it, within 1.5 frame
	periods (else -1, between bouts), counting every pulse from the first bout's first (frame 0). Also each sample's
	distance from that pulse's first sample."""
	rises = np.concatenate([np.ceil((start + np.arange(n) / FPS) * OBX_RATE).astype(np.int64) for start, n in bouts])
	k = np.searchsorted(rises, obx, side="right") - 1
	since = obx - rises[np.maximum(k, 0)]
	return np.where((k >= 0) & (since <= 1.5 * OBX_RATE / FPS), np.maximum(k, 0), -1), np.where(k >= 0, since, 1 << 40)


def CheckFrames(bouts, sample, frame, rises, given, final, numbered, unnumbered):
	"""The reader never gives a frame that isn't the pulse's own: each spike's and each pulse's frame is its true one
	or -1 (not known), for the view as it was given and as it stands at the end. In each of numbered's spans (run s,
	from, to) every spike and pulse has its true frame; in each of unnumbered's, -1."""
	truth, _ = TrueFrames(bouts, rises)
	assert (TrueFrames(bouts, rises)[1] == 0).all() # each pulse found at its planned first sample
	for name, got in (("given", given), ("at the end", final)):
		wrong = (got != truth) & (got != -1)
		assert not wrong.any(), (name, list(zip(rises[wrong] / OBX_RATE, got[wrong], truth[wrong]))[:5])
	obx = np.round(sample * OBX_RATE / RATE).astype(np.int64)
	expected, since = TrueFrames(bouts, obx)
	clear = since > 2 # not within 2 samples of a pulse's first
	wrong = clear & (frame != expected) & (frame != -1)
	assert not wrong.any(), list(zip(sample[wrong] / RATE, frame[wrong], expected[wrong]))[:5]
	t, tr = sample / RATE, rises / OBX_RATE
	for a, b in numbered:
		s, r = clear & (t >= a) & (t < b), (tr >= a) & (tr < b)
		assert s.sum() > 10 and r.sum() > 10, (a, b, s.sum(), r.sum())
		assert (frame[s] == expected[s]).all(), (a, b, list(zip(t[s], frame[s], expected[s]))[:5])
		assert (given[r] == truth[r]).all() and (final[r] == truth[r]).all(), (a, b, given[r][:5], truth[r][:5])
	for a, b in unnumbered:
		s, r = (t >= a) & (t < b), (tr >= a) & (tr < b)
		assert (s.sum() > 10 or r.sum() > 10) and (frame[s] == -1).all() and (given[r] == -1).all() and \
			(final[r] == -1).all(), (a, b, frame[s][:5], given[r][:5])


# Three bouts at 60 a second on the run's clock: the first (210 pulses) under way when reading starts, 1.5 s into the
# run; the next two (60 each) each after a quiet 2.5 s, as a ChronicRecord session's bouts have a quiet 15 s or more
# between them (chronic_control.py's defaults). The Pico's status counts the pulses of the bouts that have ended: 210
# from 4.7 s (0.7 s after bout 1's end: chronic_control.py writes it every second), 270 from 8.2 s
BOUTS = [[0.5, 210], [6.5, 60], [10.0, 60]]
WRITES = [[4.7, 210], [8.2, 60]]


def test_each_spike_gets_its_camera_frame(tmp_path, monkeypatch, recording):
	# On simulated time: the stand-in SpikeGLX's samples, and the Pico's status writes, come with the test's clock,
	# which moves only by the loop's 20 ms pauses. On the computer's clock (a threading.Timer for the Pico), a busy
	# runner that held the reader up past bout 2's end and the Pico's next write gave all of bout 2's spikes bout 3's
	# frames: 272 for 212 (dev's Windows Python 3.12 CI, 2 December 2026). That was campy's (the next test), and the
	# test's: its reader could be held up at all
	sample, frame, rises, given, final, frames, statuses = CameraRun(tmp_path, monkeypatch, recording, BOUTS, WRITES,
		11.6)
	# Bout 1 under way at the start: not numbered. Bouts 2 and 3: 210 to 269 and 270 to 329, from their first pulse,
	# both as the view was given them and at the end; none between bouts
	CheckFrames(BOUTS, sample, frame, rises, given, final, numbered=[(6.5, 7.5), (10.0, 11.0)],
		unnumbered=[(1.5, 3.98), (4.1, 6.4), (7.6, 9.9)])
	assert ((sample / RATE > 2.2) & (sample / RATE < 3.9)).sum() > 10 # spikes in bout 1 (not numbered)
	# The view's camera ticks and its status, with the Pico status's bout
	assert frames.Status()["known"] and frames.Status()["frame"] == 329 and frames.Status()["bout"] == 1
	assert not any(status["waiting"] for _, status in statuses) # each bout numbered from its first pulse


@pytest.mark.parametrize("bouts, hold, numbered, unnumbered", [
	# Held up 2 s from just before bout 2 (the quiet before it read), past its end and the Pico's write of 270:
	# dev's CI failure. Bout 2 is numbered from the count read before it began, never from that write
	(BOUTS, (6.45, 2.0), [(6.5, 6.9), (10.0, 11.0)], []),
	# Held up 3.4 s from 1 s after bout 1's end: no read came while the count stood still between bout 1's end and
	# bout 2's (the count may not yet have bout 1 in it), nor while bout 2 went on. Bout 2 can't be numbered: -1, not
	# bout 3's frames. Bout 3 is
	(BOUTS, (5.0, 3.4), [(10.0, 11.0)], [(6.5, 7.5)]),
	# Held up past the stand-in SpikeGLX's 4 s of samples, in a bout of 10 s: SpikeGLX refuses the read, and the reader
	# goes on from its newest samples (the next test). The pulses SpikeGLX no longer had can't be counted, so the rest
	# of the bout isn't numbered, rather than numbered from too few
	([[0.5, 210], [6.5, 60], [10.0, 600]], (11.0, 4.5), [(6.5, 7.5), (10.0, 10.9)], [(11.6, 16.5)]),
	# Bout 2 after a quiet of only 1.5 s, under settled_s (2 s): the reader can't tell the Pico's count has bout 1 in
	# it until 2 s after bout 1's last pulse. It waits for a read then, giving -1 meanwhile, and numbers those pulses
	# at the end
	([[0.5, 210], [5.5, 60], [10.0, 60]], None, [(10.0, 11.0)], []),
	])
def test_a_held_up_reader_never_gives_a_bout_another_bout_s_frames(tmp_path, monkeypatch, recording, bouts, hold,
	numbered, unnumbered):
	# The live reader took a bout's first frame from the Pico's count as it read it when it came to the bout's first
	# pulse. Held up past the bout's end (this computer busy, SpikeGLX keeping 8 s of samples), it read a count that
	# had the bout in it already, and numbered the whole bout from the next one's first frame, without a word: 272 for
	# 212 in dev's CI. Now a bout takes the count only from a read made while the count stood still between the bout
	# before and this one's last pulse, placed on the OneBox's clock by SpikeGLX's sample counts
	until = 16.5 if bouts[2][1] > 60 else 11.6
	sample, frame, rises, given, final, frames, statuses = CameraRun(tmp_path, monkeypatch, recording, bouts, WRITES,
		until, hold)
	CheckFrames(bouts, sample, frame, rises, given, final, numbered, unnumbered)
	# What the card says between bouts 2 and 3: bout 2's frame, or (not numbered) none, and not waiting
	between = [status for t, status in statuses if 8.6 < t < 9.8]
	bout_2_numbered = (6.5, 7.5) not in unnumbered
	assert between and all(status["known"] == bout_2_numbered and not status["waiting"] for status in between)
	if hold is None: # bout 2 waited, the card saying so: its first pulses given -1, every one numbered at the end
		r = (rises / OBX_RATE >= 5.5) & (rises / OBX_RATE < 6.5)
		assert r.sum() == 60 and (given[r][:5] == -1).all() and (final[r] == TrueFrames(bouts, rises[r])[0]).all()
		assert any(status["waiting"] and not status["known"] for t, status in statuses if 5.5 < t < 6.0)


@pytest.mark.parametrize("hold, in_read", [((8.0, 1.4), False), ((8.0, 1.1), True), ((8.0, 2.5), True),
	((6.3, 1.1), True)], ids=["before-the-probe-s-read", "between-the-reads", "between-the-reads-probe-skips",
	"between-the-reads-as-a-bout-starts"])
def test_a_stall_spikeglx_still_has_the_samples_for_keeps_the_bout_s_frames(tmp_path, monkeypatch, recording, hold,
	in_read):
	# Held up for less than SpikeGLX keeps samples, in bout 2 (300 pulses) or as it starts: the reader catches up, the
	# OneBox to its newest sample in one read, the probe 0.5 s at a time. So the OneBox has then been read over 1 s past
	# the probe's next read, which was taken for a new SpikeGLX run: the OneBox was read again from there, its pulses of
	# about a second counted twice and the rest of the bout (all of it, held up as it started) left unnumbered. The
	# filter and spike finder take a third of the samples' own time, as measured (docs/live-ephys.md: 31% of a core)
	bouts, writes = [[0.5, 210], [6.5, 300], [15.5, 120]], [[4.7, 210], [12.3, 300]]
	sample, frame, rises, given, final, frames, statuses = CameraRun(tmp_path, monkeypatch, recording, bouts, writes,
		18.0, hold, in_read=in_read, filter_x=0.33)
	assert max(status["ahead_s"] for _, status in statuses) > 1 # the case this test is for
	numbers = final[rises / OBX_RATE >= 6.5]
	assert np.array_equal(numbers, 210 + np.arange(420)), "{} pulses counted for 420, {} step back in time, {} " \
		"unnumbered".format(len(numbers), (np.diff(rises) <= 0).sum(), (numbers == -1).sum())
	CheckFrames(bouts, sample, frame, rises, given, final, numbered=[(6.5, 11.5), (15.5, 17.5)],
		unnumbered=[(1.5, 3.98), (4.1, 6.4), (11.6, 15.4)])
	assert frames.Status()["skipped_s"] == 0 # SpikeGLX still had every OneBox sample


def test_a_new_spikeglx_run_starts_the_camera_count_again(tmp_path, monkeypatch, recording):
	# SpikeGLX's run is stopped after bout 2, and a new one started, its samples counted from 0 again: far below where
	# the last run's OneBox had been read to. Engine.Start starts CameraFrames again for it (Update no longer guesses a
	# new run from the samples' numbers), so its bout, 3 s in, is found at its own samples and numbered from the Pico's
	# count, and nothing of the last run's is left
	clock, path = SimulatedSpikeGLX(tmp_path, monkeypatch, recording[0][:, :8], run_s=1.5,
		camera={"fps": FPS, "bit": 2, "bouts": BOUTS[:2]})
	start = clock() - 1.5
	pico = StandInPico(tmp_path, WRITES)
	source = el.SpikeGLXSource(FAKE_SDK, clock=clock)
	frames = el.CameraFrames(source, obx_ip=0, camera_bit=2, pico_status=pico.path)
	engine = el.Engine(source, frames=frames)

	def ReadUntil(s): # s from the first run's start
		while clock() - start < s:
			engine.Step()
			clock.sleep(0.02)
			pico.At(clock() - start)

	def SpikeGLX(**changes):
		path.write_text(json.dumps(dict(json.loads(path.read_text()), **changes)))
	ReadUntil(9.0)
	assert frames.frames[-60:].tolist() == list(range(210, 270)) # bout 2
	last_run = frames.next
	SpikeGLX(running=False)
	ReadUntil(10.0)
	assert engine.stream is None and source.state == "SpikeGLX runs no run"
	SpikeGLX(running=True, t_run=clock(), camera={"fps": FPS, "bit": 2, "bouts": [[3.0, 60]]})
	ReadUntil(15.0)
	source.Close()
	assert frames.next < last_run # read in the new run's own samples
	rises = np.ceil((3.0 + np.arange(60) / FPS) * OBX_RATE).astype(np.int64)
	assert np.array_equal(frames.rises, rises) and np.array_equal(frames.frames, 270 + np.arange(60))


@pytest.mark.parametrize("bouts, writes, hold, said, numbered, unnumbered", [
	# Held up 4.5 s in the quiet after bout 2, past the stand-in SpikeGLX's 4 s of samples: bout 3, 3 s after the
	# hold-up, numbered as any bout is
	([[0.5, 210], [6.5, 60], [16.0, 60]], WRITES, (8.5, 4.5), None, [(6.5, 7.5), (16.0, 17.0)], []),
	# The same, the refusal said otherwise: more than KEPT_S (2 s) behind, the same jump
	([[0.5, 210], [6.5, 60], [16.0, 60]], WRITES, (8.5, 4.5), "FETCH: something else.", [(6.5, 7.5), (16.0, 17.0)],
		[]),
	# Held up 4.5 s in bout 3 (7 s long): the rest of it, after the hold-up, not numbered; bout 4 is, from the Pico's
	# count with bout 3 in it (690)
	([[0.5, 210], [6.5, 60], [10.0, 420], [20.0, 60]], WRITES + [[17.7, 420]], (11.0, 4.5), None,
		[(6.5, 7.5), (10.0, 10.9), (20.0, 21.0)], [(15.6, 16.9)]),
	], ids=["quiet-too-late", "quiet-other-error", "mid-bout-too-late"])
def test_a_reader_held_up_longer_than_spikeglx_keeps_samples_goes_on_from_the_newest(tmp_path, monkeypatch, recording,
	bouts, writes, hold, said, numbered, unnumbered):
	# SpikeGLX keeps a stream's last 8 s (2 s at the least), and refuses a read that starts before them ("FETCH: Too
	# late."). The OneBox's reader, asking on from where it was, was refused again and again: no camera pulse for the
	# rest of the run, every spike's frame -1 (the probe's reader went on from SpikeGLX's newest samples, #786). Now it
	# goes on from the OneBox's newest samples too, and counts what it skipped
	until = max(b for _, b in numbered) + 0.6
	sample, frame, rises, given, final, frames, statuses = CameraRun(tmp_path, monkeypatch, recording, bouts, writes,
		until, hold, too_late=said)
	CheckFrames(bouts, sample, frame, rises, given, final, numbered, unnumbered)
	resumed = hold[0] + hold[1]
	assert (rises / OBX_RATE > resumed).sum() > 10, "no camera pulse after the hold-up"
	# What it skipped: the hold-up's samples, less the 50 ms it goes on from before SpikeGLX's newest
	assert abs(frames.Status()["skipped_s"] - hold[1]) < 0.1, frames.Status()
	assert not any(status["waiting"] for _, status in statuses) # each bout numbered from its first pulse, or not at all


# ---------------------------------------------------------------- the readers' promises a mutation run found untested
# (bugs planted in luc3d_live_ephys/ephyslive.py that every test above let through: each test below says which it catches)


def test_a_looped_replay_counts_on(tmp_path, recording):
	# A saved recording replayed in a loop: the stream's count goes on from lap to lap, as SpikeGLX's does, so the
	# second lap's first sample comes right after the first lap's last, and no sample number comes twice (the replay
	# restarting its count at each lap gave a lap's spikes the numbers of the lap before's)
	data, geometry, _ = recording
	path = WriteBin(str(tmp_path), data[:3000], geometry) # its .meta's firstSample: 1234
	source = el.ReplaySource(path, speed=0, chunk_s=0.05, loop=True)
	source.Open()
	pieces = [source.Read() for _ in range(6)] # three laps of two 1500-sample pieces
	assert [first for first, _ in pieces] == [1234 + 1500 * k for k in range(6)]
	for k, (_, raw) in enumerate(pieces):
		assert np.array_equal(raw, data[1500 * (k % 2):1500 * (k % 2 + 1)])
	assert source.state == "replaying"


class SimTime:
	"""ephyslive's time module with its monotonic on a SimClock: ReplaySource reads time.monotonic itself."""

	def __init__(self, clock):
		self.clock = clock

	def monotonic(self):
		return self.clock()

	def __getattr__(self, name):
		return getattr(time, name)


@pytest.mark.parametrize("speed", [1.0, 2.0, 0.5])
def test_replay_at_a_speed_on_simulated_time(monkeypatch, recording, speed):
	# A replay at speed x the rate it was recorded at: half a second gives speed x half a second of samples, each once
	# and in order (asked for speed 2, it replayed at 1)
	data, geometry, _ = recording
	clock = SimClock()
	monkeypatch.setattr(el, "time", SimTime(clock))
	source = el.ReplaySource.FromArray(data, RATE, np.full(data.shape[1], UV, np.float32), geometry, speed=speed)
	source.Open()
	assert source.Read() is None # its clock starts at the first read
	pieces = []
	for _ in range(8): # 0.5 s, a read every 62.5 ms (exact in binary: no rounding under every_s's 50 ms)
		clock.sleep(0.0625)
		piece = source.Read()
		if piece is not None:
			pieces.append((piece[0], len(piece[1])))
	assert pieces[0][0] == 0 and all(a + n == b for (a, n), (b, _) in zip(pieces, pieces[1:]))
	assert abs(sum(n for _, n in pieces) - 0.5 * RATE * speed) <= 1, pieces


def test_a_replay_started_part_way_gives_its_samples_at_once(tmp_path, monkeypatch, recording):
	# A saved recording replayed from start_s on, at the recorded speed: its first samples come with the first 62.5 ms,
	# those from start_s, numbered as the recording numbers them (timed from the file's start instead, it gave nothing
	# until start_s had gone by)
	data, geometry, _ = recording
	clock = SimClock()
	monkeypatch.setattr(el, "time", SimTime(clock))
	source = el.ReplaySource(WriteBin(str(tmp_path), data[:15000], geometry), speed=1.0, start_s=0.25)
	assert source.Read() is None # its clock starts at the first read
	for k in range(4): # to the file's end, 0.25 s on
		clock.sleep(0.0625)
		piece = source.Read()
		assert piece is not None, "nothing {} s after the start".format(0.0625 * (k + 1))
		at = 7500 + 1875 * k
		assert piece[0] == 1234 + at and np.array_equal(piece[1], data[at:at + 1875]) # firstSample: 1234


def test_a_looped_replay_keeps_the_recorded_speed(monkeypatch, recording):
	# Replayed in a loop at the recorded speed, each lap takes as long as the first: at every read, no more samples than
	# the time gone by gives, nor fewer than that by over a read's for each lap done (its clock starts again at the next
	# lap's first read). A lap still timed from the first one's start came all at once
	data, geometry, _ = recording
	clock = SimClock()
	monkeypatch.setattr(el, "time", SimTime(clock))
	source = el.ReplaySource.FromArray(data[:15000], RATE, np.full(data.shape[1], UV, np.float32), geometry, speed=1.0,
		loop=True)
	assert source.Read() is None # its clock starts at the first read
	total = 0
	for k in range(1, 31): # 1.9 s: three laps of 0.5 s, and into the fourth
		clock.sleep(0.0625)
		piece = source.Read()
		if piece is not None:
			assert piece[0] == total # counting on, each sample once
			total += len(piece[1])
		gone = 0.0625 * k * RATE
		assert gone - 1875 * (total // 15000) - 1 <= total <= gone + 1, (k, total, gone)
	assert total > 3 * 15000


def test_a_reader_started_in_a_run_s_first_50_ms_reads_from_its_first_sample(tmp_path, monkeypatch, recording):
	# A reader started 20 ms into SpikeGLX's run, before 50 ms of samples have come: it reads from sample 1 (SpikeGLX's
	# fetch answers 0 for an error, so a read from sample 0 can't be told from a refused one), at once, and every sample
	# from there once, none skipped (asked from 0, its reads all looked refused: nothing read until it was 1 s behind)
	data = recording[0]
	clock, _ = SimulatedSpikeGLX(tmp_path, monkeypatch, data[:, :8], run_s=0.02)
	source = el.SpikeGLXSource(FAKE_SDK, clock=clock)
	pieces = []
	for _ in range(8):
		piece = source.Read()
		if piece is not None:
			pieces.append((piece[0], len(piece[1])))
		clock.sleep(0.0625)
	source.Close()
	assert len(pieces) == 8 and pieces[0][0] == 1, pieces
	assert all(a + n == b for (a, n), (b, _) in zip(pieces, pieces[1:]))
	assert source.skipped == 0 and source.Lag() is not None and source.Lag() < 0.1


def test_a_too_late_refusal_goes_on_from_the_newest_at_once(tmp_path, monkeypatch, recording):
	# SpikeGLX keeps its filtered AP band's last 0.5 s (the stand-in too). Held up 0.8 s, still under max_lag_s (1 s),
	# the reader's next read is refused, "FETCH: Too late." as SpikeGLX says it: it goes on from the newest samples at
	# that first refused read, counted as skipped (reading the message as case matters, it was refused again and again
	# until it was max_lag_s behind)
	data = recording[0]
	clock, _ = SimulatedSpikeGLX(tmp_path, monkeypatch, data[:, :8])
	source = el.SpikeGLXSource(FAKE_SDK, filtered=True, clock=clock)
	pieces = []
	for _ in range(8):
		piece = source.Read()
		if piece is not None:
			pieces.append((piece[0], len(piece[1])))
		clock.sleep(0.0625)
	assert pieces and source.skipped == 0
	stopped = sum(pieces[-1])
	clock.sleep(0.8)
	jump = source.Count() - int(RATE * 0.05) # 50 ms before SpikeGLX's newest
	assert source.Read() is None # refused
	assert source.skipped == jump - stopped
	clock.sleep(0.0625)
	piece = source.Read()
	source.Close()
	assert piece is not None and piece[0] == jump


@pytest.mark.parametrize("max_lag_s", [1.0, 10.0])
def test_a_fetch_answered_from_later_than_asked_counts_what_it_skipped(tmp_path, monkeypatch, recording, max_lag_s):
	# A SpikeGLX whose fetch answers a read older than it keeps from the oldest sample it still has, rather than
	# refusing it: the reader counts the samples before that answer as skipped (and unavailable: SpikeGLX no longer had
	# them), and goes on from after what it was given, so no sample comes twice. Held up 4.6 s, past the stand-in's 4 s:
	# with max_lag_s 1 s it then skips to the newest; with 10 s it catches up from there. Each sample from the first
	# on is read or skipped, once (not counting them, or going on from where it asked, broke that)
	data = recording[0]
	clock, _ = SimulatedSpikeGLX(tmp_path, monkeypatch, data[:, :8], gives_oldest=True)
	source = el.SpikeGLXSource(FAKE_SDK, clock=clock, max_lag_s=max_lag_s)
	pieces = []

	def ReadFor(seconds):
		end = clock() + seconds
		while clock() < end:
			piece = source.Read()
			if piece is not None:
				pieces.append((piece[0], len(piece[1])))
			clock.sleep(0.02)
	ReadFor(0.5)
	first, stopped = pieces[0][0], sum(pieces[-1])
	assert source.skipped == 0
	clock.sleep(4.6)
	oldest = source.Count() - int(4.0 * RATE) # the stand-in keeps 4 s
	before = len(pieces)
	ReadFor(1.0)
	newest = source.Count()
	source.Close()
	assert pieces[before][0] == oldest # the answer started later than asked
	assert source.unavailable == oldest - stopped
	assert all(a + n <= b for (a, n), (b, _) in zip(pieces, pieces[1:])), "a sample read twice"
	end = sum(pieces[-1])
	assert sum(n for _, n in pieces) + source.skipped == end - first
	assert newest - end < RATE * 0.1 # on SpikeGLX's newest samples again


def test_spikeglx_s_filtered_band_is_not_high_passed_again(tmp_path, monkeypatch, recording):
	# Read from SpikeGLX's filtered AP buffer, the samples are filtered already: the engine's filter skips its high-pass
	# and only takes the median across channels off (high-passed twice, a spike's shape and trough change). The
	# stand-in gives the same samples on both bands, slow swings and all: on the raw band, the high-pass takes them off
	data = recording[0]
	clock, _ = SimulatedSpikeGLX(tmp_path, monkeypatch, data[:, :32])
	for filtered in (True, False):
		source = el.SpikeGLXSource(FAKE_SDK, filtered=filtered, clock=clock)
		engine = el.Engine(source)
		assert engine.Start()
		_, raw = source.Read()
		source.Close()
		uv = raw * np.float32(UV)
		median_off = uv - np.median(uv, axis=1, keepdims=True)
		off = np.abs(engine.filter.Apply(raw) - median_off).max()
		assert off < 0.01 if filtered else off > 50, (filtered, off)


def test_a_read_refused_with_no_new_sample_keeps_the_stream(tmp_path, monkeypatch, recording):
	# A SpikeGLX that refuses a read for which no sample has come yet (the stand-in's refuses_ahead): its count stands
	# exactly where the last read ended, so it's the same run. The reader keeps its stream and goes on from there, each
	# sample read once (taken for a new run, the stream was opened again and its last samples read twice). Only a count
	# below where the last read ended is a new run: then it starts again, on the new run's samples
	data = recording[0]
	clock, path = SimulatedSpikeGLX(tmp_path, monkeypatch, data[:, :8], refuses_ahead=True)
	source = el.SpikeGLXSource(FAKE_SDK, clock=clock, every_s=0.0)
	first, raw = source.Read()
	stream, end = source.stream, first + len(raw)
	for _ in range(5):
		assert source.Count() == end
		assert source.Read() is None # refused: nothing new
		assert source.stream is stream
		clock.sleep(0.02) # under the 50 ms a newly opened stream starts back from the newest sample
		first, raw = source.Read()
		assert first == end and source.stream is stream
		end = first + len(raw)
	assert source.skipped == 0
	state = json.loads(path.read_text())
	state["t_run"] = clock() - 0.5 # a new run, 0.5 s old
	path.write_text(json.dumps(state))
	assert source.Read() is None # refused: the old run's count is past the new one's
	first, raw = source.Read()
	source.Close()
	assert source.stream is not stream
	assert 1 <= first < first + len(raw) <= int(0.5 * RATE) + 1


def test_the_lag_is_measured_while_the_reader_keeps_up(tmp_path, monkeypatch, recording):
	# Lag() (the panel's "behind by") is measured about once a second however much each read brings: while the reader
	# keeps up, and after a hold-up it caught up from in reads under max_s (measured only after a full read, it was
	# None while the reader kept up, and stayed at a hold-up's lag once it had caught up)
	data = recording[0]
	clock, _ = SimulatedSpikeGLX(tmp_path, monkeypatch, data[:, :8])
	source = el.SpikeGLXSource(FAKE_SDK, clock=clock)

	def ReadFor(seconds):
		end = clock() + seconds
		while clock() < end:
			source.Read()
			clock.sleep(0.02)
	ReadFor(1.2)
	assert source.Lag() is not None and source.Lag() < 0.1, source.Lag()
	clock.sleep(0.8) # held up, under max_lag_s
	source.Read() # a full read (max_s, 0.5 s): 0.3 s behind
	assert 0.25 < source.Lag() < 0.4, source.Lag()
	ReadFor(1.2)
	source.Close()
	assert source.Lag() < 0.1, source.Lag()


def PlantedRises(bouts):
	"""The stand-in SpikeGLX's camera pulses' first samples on the OneBox's stream, in order."""
	return np.concatenate([np.ceil((start + np.arange(n) / FPS) * OBX_RATE).astype(np.int64) for start, n in bouts])


def OneBoxReader(tmp_path, monkeypatch, recording, bouts, writes):
	"""CameraFrames on the stand-in SpikeGLX (its OneBox carrying camera pulses in bouts, as CameraRun's), read at run
	times the test picks, on simulated time: Read(run_s, probe_first=None) moves the clock to run_s, lets a StandInPico
	write what it has by then, and gives CameraFrames a probe read of the 50 ms before (or from probe_first). Returns
	the CameraFrames, Read and the probe's source."""
	data = recording[0]
	clock, _ = SimulatedSpikeGLX(tmp_path, monkeypatch, data[:, :8], run_s=0.0,
		camera={"fps": FPS, "bit": 2, "bouts": bouts})
	t_run = clock()
	pico = StandInPico(tmp_path, writes)
	source = el.SpikeGLXSource(FAKE_SDK, clock=clock)
	assert source.Open() is not None
	frames = el.CameraFrames(source, obx_ip=0, camera_bit=2, pico_status=pico.path)

	def Read(run_s, probe_first=None):
		clock.t = t_run + run_s
		pico.At(run_s)
		n = int(RATE * 0.05)
		return frames.Update(source.Count() - n if probe_first is None else probe_first, n)
	return frames, Read, source


def test_camera_pulses_across_reads_on_the_probe_s_clock(tmp_path, monkeypatch, recording):
	# A bout of 60 pulses (3 ms high each), numbered from the Pico's count (100) read in the quiet before it. Its reads
	# end 1.5 ms into a pulse, so each such pulse is high across two reads: it is counted once, at its first sample (the
	# camera bit's level not carried from one read to the next counted it again where the next read began). The pulses
	# come back on the probe's clock at their planted times (30,000 Hz there, the OneBox's 30,303 Hz: not the samples'
	# difference unscaled). A spike on a pulse's own sample gets that pulse's frame, the one the camera takes from that
	# sample; a spike a sample before, the frame before
	bouts = [[3.0, 60]]
	frames, Read, source = OneBoxReader(tmp_path, monkeypatch, recording, bouts, [[0.1, 100]])
	planted = PlantedRises(bouts)
	high = int(0.003 * OBX_RATE) # samples a pulse is high, the stand-in's
	probe, given, across = [], [], 0
	times = [0.5 + 0.1 * k for k in range(25)] + [3.0 + 5 * k / FPS + 0.0015 for k in range(12)] + [4.2]
	for run_s in times:
		p, f = Read(run_s)
		probe.append(p)
		given.append(f)
		last = int(OBX_RATE * run_s) - 1 # the read's last sample (to a sample: the clock's rounding)
		k = np.searchsorted(planted, last, side="right") - 1
		across += bool(k >= 0 and 2 <= last - planted[k] < high - 2)
	assert across >= 10 # the case this test is for: reads that end in a pulse
	assert np.array_equal(frames.rises, planted), (len(frames.rises), len(planted))
	assert np.array_equal(np.concatenate(given), 100 + np.arange(60))
	at = (bouts[0][0] + np.arange(60) / FPS) * RATE # each pulse's planted time on the probe's clock
	assert np.abs(np.concatenate(probe) - at).max() <= 2, np.abs(np.concatenate(probe) - at).max()
	# A probe sample on a pulse's own OneBox sample (by SpikeGLX's mapSample, the reads' anchor): bout pulse j
	for j in range(30, 60):
		on = [c for c in range(int(planted[j] * RATE / OBX_RATE) - 1, int(planted[j] * RATE / OBX_RATE) + 3)
			if round(c * OBX_RATE / RATE) == planted[j]]
		if on:
			break
	Read(4.3, probe_first=on[0])
	source.Close()
	assert frames.Frame([on[0], on[0] - 1]).tolist() == [100 + j, 100 + j - 1]


def test_a_jump_into_a_camera_pulse_is_not_a_rise(tmp_path, monkeypatch, recording):
	# Held up longer than SpikeGLX keeps samples (the stand-in's 4 s) in a long bout: SpikeGLX refuses the read, and the
	# reader goes on from 50 ms before the OneBox's newest sample, which here falls 40 samples into a pulse. That pulse
	# began before (its first sample skipped): not a rise. Every pulse counted is at its own first sample, the rest of
	# the bout unnumbered, the skipped samples counted (a pulse under way at the jump counted as a rise put one pulse
	# too many in pulses_seen)
	bouts = [[3.0, 600]]
	frames, Read, source = OneBoxReader(tmp_path, monkeypatch, recording, bouts, [[0.1, 100]])
	planted = PlantedRises(bouts)
	for k in range(36): # 0.5 s to 4.0 s
		Read(0.5 + 0.1 * k)
	stopped = int(OBX_RATE * 4.0) # where the last read ended (to a sample)
	assert (frames.frames >= 100).all() and len(frames.rises) > 50
	j = int(np.searchsorted(planted, 8.4 * OBX_RATE))
	jump = int(planted[j]) + 40 # 50 ms before the newest sample, when the reader is next let read
	run_s = (jump + int(OBX_RATE * 0.05) + 0.5) / OBX_RATE
	assert Read(run_s)[0].size == 0 # refused: too late
	given = [Read(run_s + 0.1 * k)[1] for k in range(1, 11)]
	source.Close()
	end = int(OBX_RATE * (run_s + 1.0))
	expected = planted[(planted < stopped) | ((planted > jump) & (planted < end))]
	assert np.isin(frames.rises, planted).all(), sorted(set(frames.rises.tolist()) - set(planted.tolist()))
	assert np.array_equal(frames.rises, expected) and frames.Status()["pulses_seen"] == len(expected)
	assert (np.concatenate(given) == -1).all() and len(np.concatenate(given)) > 50
	assert abs(frames.Status()["skipped_s"] - (jump - stopped) / OBX_RATE) < 2 / OBX_RATE


def test_a_pico_count_read_before_the_bout_before_settled_is_not_taken(tmp_path, monkeypatch, recording):
	# Bout 3 starts 1.2 s after bout 2's end, and the Pico's status has bout 2's 60 pulses in its count only 1.8 s
	# after that end (under SETTLED_S, 2 s): reads of the count in bout 3's first 0.6 s still say 210. Bout 3 takes
	# its count only from a read made 2 s or more after bout 2's last pulse (270), and numbers its first pulses once
	# it has it, never from one of those reads (which gave bout 3 bout 2's frames)
	bouts = [[0.5, 210], [6.5, 60], [8.7, 120]]
	writes = [[4.7, 210], [9.3, 60]]
	sample, frame, rises, given, final, frames, statuses = CameraRun(tmp_path, monkeypatch, recording, bouts, writes,
		11.0)
	CheckFrames(bouts, sample, frame, rises, given, final, numbered=[(6.5, 7.4), (10.0, 10.6)],
		unnumbered=[(1.5, 3.9), (4.1, 6.4)])
	r = rises / OBX_RATE >= 8.7
	assert r.sum() == 120 and (given[r][:5] == -1).all() and (final[r] == TrueFrames(bouts, rises[r])[0]).all()


def test_a_pico_count_read_just_after_a_bout_s_last_pulse_is_not_taken(tmp_path, monkeypatch, recording):
	# Held up from before the Pico's count had settled (2 s after bout 1's end) until about 40 ms after bout 2's last pulse,
	# when the Pico has just written its count with bout 2 in it (270). Only a read made 0.1 s or more before one of
	# bout 2's own pulses is known not to have bout 2 in it, and this one was made after them all: bout 2 has no frame
	# numbers, rather than bout 3's (270 for 210, with no warning). Bout 3 is numbered from its first pulse
	last = BOUTS[1][0] + (BOUTS[1][1] - 1) / FPS # bout 2's last pulse: 7.483 s
	writes = [[4.7, 210], [7.49, 60]]
	sample, frame, rises, given, final, frames, statuses = CameraRun(tmp_path, monkeypatch, recording, BOUTS, writes,
		11.6, hold=(5.95, 1.56))
	before = max(t for t, _ in statuses if t < 7)
	resumed = min(t for t, _ in statuses if t > 7)
	assert before < 0.5 + 209 / FPS + 2.0 and writes[1][0] < resumed < last + 0.1 # the case this test is for
	CheckFrames(BOUTS, sample, frame, rises, given, final, numbered=[(10.0, 11.0)], unnumbered=[(6.5, 7.5)])


def test_a_bout_that_lost_samples_while_waiting_for_its_count_is_not_numbered(tmp_path, monkeypatch, recording):
	# Bout 2 starts 1.5 s after bout 1's end, so its first pulses wait for a read of the Pico's count 2 s after that end.
	# The reader is held up before one, longer than SpikeGLX keeps samples (the stand-in's 4 s): pulses are lost, and the
	# count read next is right (210) but bout 2's pulses can't be counted from its first. None of bout 2 is numbered, and
	# it waits no more (still waiting, the rest of it was numbered as if no pulse was lost: some 270 frames too low).
	# Bout 3 is numbered from its first pulse, with bout 2's 600 pulses in the Pico's count
	bouts = [[0.5, 210], [5.5, 600], [18.5, 60]]
	writes = [[4.7, 210], [16.2, 600]]
	sample, frame, rises, given, final, frames, statuses = CameraRun(tmp_path, monkeypatch, recording, bouts, writes,
		20.0, hold=(5.7, 4.5))
	assert [status["waiting"] for t, status in statuses if 5.6 < t < 7][-1] # the case this test is for: held up waiting,
	assert frames.Status()["skipped_s"] > 4 # and samples lost
	CheckFrames(bouts, sample, frame, rises, given, final, numbered=[(18.5, 19.5)], unnumbered=[(5.5, 5.75), (10.3, 15.5)])
	assert not any(status["waiting"] for t, status in statuses if t > 10.3)


def test_a_reader_catching_up_from_a_hold_up_counts_each_pulse_once(tmp_path, monkeypatch, recording):
	# Held up 1.46 s in a numbered bout, the probe's reader catches up without skipping: its first read after the
	# hold-up leaves it just under max_lag_s (1 s) behind. Engine filters and finds spikes between the probe's read
	# and the OneBox's (30 ms here, on the simulated clock), so CameraFrames, which read the OneBox up to its newest
	# sample before, is then just over a second ahead of that read's first sample, and takes it for a new SpikeGLX run
	# (a new run comes to it through Engine.Start, which resets it): it reads the OneBox again from there, counting
	# that second's pulses twice, out of order, and leaves the rest of the bout unnumbered. Each pulse should be
	# counted once, at its first sample, the bout keeping its frames. Found while checking what the "new run" test
	# for a mutation (M16: the reset's second condition dropped) would catch: with it dropped, this passes
	bouts = [[0.5, 210], [6.5, 300]]
	data = recording[0]
	clock, _ = SimulatedSpikeGLX(tmp_path, monkeypatch, data[:, :8], run_s=1.5,
		camera={"fps": FPS, "bit": 2, "bouts": bouts})
	t_run = clock() - 1.5
	pico = StandInPico(tmp_path, WRITES[:1]) # bout 1's 210 pulses, written 4.7 s into the run
	source = el.SpikeGLXSource(FAKE_SDK, clock=clock)
	frames = el.CameraFrames(source, obx_ip=0, camera_bit=2, pico_status=pico.path)
	Update = el.CameraFrames.Update
	ahead = [] # at each read, how far CameraFrames has read the OneBox past the probe read's first sample

	def AfterFiltering(self, first, n):
		clock.sleep(0.03)
		if self.next is not None:
			ahead.append(self.next - self.source.sdk.c_sglx_mapSample(self.source.conn.h, 1, self.obx_ip, int(first), 2,
				self.source.ip))
		return Update(self, first, n)
	monkeypatch.setattr(el.CameraFrames, "Update", AfterFiltering)
	engine = el.Engine(source, frames=frames)
	held = False
	while clock() - t_run < 10.0:
		engine.Step()
		if not held and clock() - t_run >= 8.0:
			clock.sleep(1.46)
			held = True
		else:
			clock.sleep(0.02)
		pico.At(clock() - t_run)
	source.Close()
	assert source.skipped == 0 and max(ahead) > frames.rate # the case this test is for: caught up without skipping, the
	# OneBox read over 1 s past the probe read's first sample
	planted = PlantedRises(bouts)
	rises = frames.rises
	if (np.diff(rises) <= 0).any():
		# The bug itself (pulses out of order: read again), and only that: expected until its fix, in whichever order
		# this and the fix merge. The fix takes these lines out
		pytest.xfail("CameraFrames takes a OneBox read over 1 s ahead of the probe read's first sample for a new run: a "
			"reader that catches up from a ~1.46 s hold-up counts pulses twice and loses its bout's frames")
	assert np.array_equal(rises, planted[(planted >= rises[0]) & (planted <= rises[-1])]), "pulses counted twice"
	r = rises / OBX_RATE >= 6.5
	assert (frames.frames[r] == TrueFrames(bouts, rises[r])[0]).all()
