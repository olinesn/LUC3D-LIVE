"""The remote module's logs when the disk is slow: a write that blocks holds up neither the rig side's rows and ACKs nor
the GPU side's sets, and every line is in the file after Close, or when Python exits without one. The disk here blocks
until the test lets it go, so nothing is timed: the limits are only how long a failure takes."""

import errno, json, os, socket, subprocess, sys, threading, time, types

import numpy as np
import pytest

from luc3d_feeds import clock
from luc3d_live_remote import gpu, rig, stats, wire

LIMIT_S = 10


class Disk:
	"""A log's file on a disk that blocks until gate is set: each flush, and each write of the events, whose file was
	line-buffered (a CSV's write only fills a buffer)."""

	def __init__(self, log):
		self.f, self.gate, self.events = log.f, threading.Event(), isinstance(log, stats.Events)
		log.f = self
		# When a CSV was flushed once a second by whoever logged, this was the last time: its next line flushes, with
		# no second to wait for. The writer thread doesn't read it
		log.flushed = float("-inf")

	def write(self, text):
		if self.events:
			self.gate.wait()
		return self.f.write(text)

	def flush(self):
		self.gate.wait()
		self.f.flush()

	def close(self):
		self.gate.wait()
		self.f.close()


def Within(what, seconds=LIMIT_S):
	t_end = time.monotonic() + seconds
	while time.monotonic() < t_end:
		if what():
			return True
		time.sleep(0.005)
	return False


def Lines(path):
	with open(path) as f:
		return f.read().splitlines()


@pytest.mark.parametrize("stuck", ["rowsLog", "setsLog", "events"])
def test_a_stuck_disk_holds_up_no_row_on_the_rig(tmp_path, stuck):
	n = 20
	tag = "lr{}{}".format(os.getpid(), stuck[0])
	r = rig.Rig(rig.Parser().parse_args(["--feed", tag, "--cameras", "2", "--out", str(tmp_path)]))
	here, there = socket.socketpair()
	link = r.link = rig._Link(here)
	disk = Disk(getattr(r, stuck))
	receiver = threading.Thread(target=r.Receive, args=(link,), daemon=True)
	receiver.start()
	try:
		rowType = np.dtype([("frame", "<i8"), ("host_ns", "<i8", (2,))])
		wire.SendJson(there, b"DESC", {"row": np.lib.format.dtype_to_descr(rowType)})
		for k in range(1, n + 1):
			now = clock.HostNs()
			r.inFlightSent[k] = (now, now, now, now, 100)
			wire.Send(there, b"ACK ", wire.ACK.pack(k, now, now))
			row = np.zeros((), rowType)
			row["frame"], row["host_ns"] = k, now
			wire.Send(there, b"ROW ", [wire.ROW_HEAD.pack(k, k, now, now, now, 0), row.tobytes()])
		# All of them, while the disk has let nothing through
		assert Within(lambda: r.published == n and not r.inFlightSent), "{} rows published, {} ACKs left".format(
			r.published, len(r.inFlightSent))
		assert not disk.gate.is_set()
	finally:
		disk.gate.set()
		wire.SendJson(there, b"BYE ", {"reason": "test ends"})
		receiver.join(LIMIT_S)
		there.close()
		if r.publisher is not None:
			r.publisher.Close()
		for log in (r.setsLog, r.rowsLog, r.events):
			log.Close()
	for name in ("rig-rows.csv", "rig-sets.csv"):
		got = np.genfromtxt(tmp_path / name, delimiter=",", names=True, dtype=None, encoding=None)
		assert list(got["frame" if name == "rig-rows.csv" else "set"]) == list(range(1, n + 1)), name
	kinds = [json.loads(line)["kind"] for line in Lines(tmp_path / "rig-events.jsonl")]
	assert kinds[0] == "publishing" and kinds[-1] == "gpu says bye", kinds


@pytest.mark.parametrize("stuck", ["sets", "events"])
def test_a_stuck_disk_holds_up_no_set_on_the_gpu_side(tmp_path, stuck):
	n = 20
	g = gpu.Gpu(gpu.Parser().parse_args(["--connect", "127.0.0.1:1", "--cameras", "1", "--prefix",
		"lg{}{}".format(os.getpid(), stuck[0]), "--out", str(tmp_path)]))
	g.live = types.SimpleNamespace(Ready=lambda: True)
	here, there = socket.socketpair()
	there.settimeout(LIMIT_S)
	disk = Disk(getattr(g, stuck))
	server = threading.Thread(target=g.Serve, args=(g.units[0], gpu.Link(here)), daemon=True)
	server.start()
	try:
		wire.SendJson(there, b"HELO", {"rig": "test", "codec": "raw", "frame_rate": 60.0,
			"cameras": [{"name": "cam0", "shape": [8, 8, 1], "dtype": "|u1"}]})
		for k in range(1, n + 1):
			now = clock.HostNs()
			wire.Send(there, b"SET ", wire.PackSet(k, now, [(k, now, k / 60, wire.RAW)], [bytes(64)]))
			kind, body = wire.Recv(there) # fails with a timeout when the set waits for the disk
			assert (kind, wire.ACK.unpack(bytes(body))[0]) == (b"ACK ", k)
		assert not disk.gate.is_set()
	finally:
		disk.gate.set()
		wire.SendJson(there, b"BYE ", {"reason": "recording ended"})
		server.join(LIMIT_S)
		here.close()
		there.close()
		g.rings.Close()
		g.sets.Close()
		g.events.Close()
	got = np.genfromtxt(tmp_path / "gpu-sets.csv", delimiter=",", names=True, dtype=None, encoding=None)
	assert list(got["set"]) == list(range(1, n + 1))


def test_close_writes_every_line_a_stuck_disk_kept_waiting(tmp_path):
	log = stats.Csv(str(tmp_path / "a.csv"), ["k", "x"])
	disk = Disk(log)
	done = []

	def Use():
		for k in range(5000):
			log.Write(k=k)
		done.append("written")
		log.Close()
		done.append("closed")
	user = threading.Thread(target=Use, daemon=True)
	user.start()
	try:
		assert Within(lambda: done), "Write waits for the disk"
		assert done == ["written"], "Close came back before the disk took the lines"
	finally:
		disk.gate.set()
	user.join(LIMIT_S)
	assert done == ["written", "closed"]
	assert Lines(tmp_path / "a.csv") == ["k,x"] + ["{},".format(k) for k in range(5000)]
	with pytest.raises(ValueError):
		log.Write(k=1)


def test_a_line_is_soon_in_the_file_with_no_other_after_it(tmp_path):
	log = stats.Csv(str(tmp_path / "a.csv"), ["k"])
	try:
		assert Within(lambda: Lines(tmp_path / "a.csv") == ["k"])
		log.Write(k=1)
		assert Within(lambda: Lines(tmp_path / "a.csv") == ["k", "1"])
	finally:
		log.Close()


@pytest.mark.parametrize("error", ["RuntimeError", "KeyboardInterrupt"])
def test_every_line_is_there_after_an_exit_without_close(tmp_path, error):
	code = "\n".join(["import sys", "from luc3d_live_remote import stats", "log = stats.Csv(sys.argv[1], ['k'])",
		"events = stats.Events(sys.argv[2])", "for k in range(5000):", "	log.Write(k=k)", "	events('e', quiet=True, k=k)",
		"raise {}()".format(error)])
	r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "a.csv"), str(tmp_path / "e.jsonl")],
		capture_output=True, text=True, timeout=60)
	assert r.returncode != 0 and error in r.stderr, r.stderr
	assert Lines(tmp_path / "a.csv") == ["k"] + [str(k) for k in range(5000)]
	assert [json.loads(line)["k"] for line in Lines(tmp_path / "e.jsonl")] == list(range(5000))


def test_a_full_disk_is_said_once_and_stops_nothing(tmp_path, capsys):
	log = stats.Csv(str(tmp_path / "a.csv"), ["k"])
	assert Within(lambda: Lines(tmp_path / "a.csv") == ["k"])
	tried = []

	def Full(*_):
		tried.append(1)
		raise OSError(errno.ENOSPC, "No space left on device")
	log.f = types.SimpleNamespace(write=Full, flush=Full, close=log.f.close)
	log.Write(k=1)
	assert Within(lambda: tried)
	log.Write(k=2)
	log.Close()
	assert len(tried) == 2
	said = capsys.readouterr().err.splitlines()
	assert len(said) == 1 and "a.csv" in said[0] and "No space left" in said[0], said


def test_events_are_said_in_order_and_quiet_ones_only_logged(tmp_path):
	said = []
	events = stats.Events(str(tmp_path / "e.jsonl"), say=said.append)
	events("loud", n=1)
	events("quiet", quiet=True, n=2)
	events.Close()
	assert len(said) == 1 and said[0].endswith("loud n=1")
	assert [i["kind"] for i in events.items] == [json.loads(x)["kind"] for x in Lines(tmp_path / "e.jsonl")] == [
		"loud", "quiet"]
