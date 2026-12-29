"""The remote module end to end on one computer: a feed, the rig side, the GPU side over TCP on loopback, and a
stand-in for campy-live. Checks every published row came back with the frames' own pixels and host times, through
JPEG and raw, and that the rig side publishes the fallback's rows while the GPU side is away."""

import json, os, socket, sys, threading, time

import numpy as np
import pytest

from luc3d_feeds import clock, livefeed, liveresults

HERE = os.path.dirname(os.path.abspath(__file__))


def FreePort():
	s = socket.socket()
	s.bind(("127.0.0.1", 0))
	port = s.getsockname()[1]
	s.close()
	return port


def Feed(prefix, cameras, frames, fps, shape=(64, 80, 1), after=""):
	"""Writes frames 1..frames into the rings; frame k of camera c is all (k * 7 + c * 31) % 251. With after (a
	GPU side's events file), starts once the GPU side has the rig's hello, so no frame goes by with no link."""
	writers = [livefeed.RingWriter(livefeed.RingName(prefix, c), shape, np.uint8, frameRate=fps, camera=c,
		cameraName="cam{}".format(c)) for c in range(cameras)]

	def Run():
		time.sleep(0.8)
		t_end = time.monotonic() + 20
		while after and time.monotonic() < t_end:
			if os.path.exists(after) and '"kind": "rig"' in open(after).read():
				break
			time.sleep(0.02)
		t0 = time.monotonic()
		for k in range(1, frames + 1):
			while time.monotonic() < t0 + k / fps:
				time.sleep(0.0005)
			for c, w in enumerate(writers):
				w.Write(np.full(shape, (k * 7 + c * 31) % 251, np.uint8), k, clock.HostNs(), k / fps)
		time.sleep(0.6)
		for w in writers:
			w.Close()
	t = threading.Thread(target=Run, daemon=True)
	t.start()
	return t


def Expected(frame, c):
	return float((frame * 7 + c * 31) % 251)


@pytest.mark.alone # times rows against a 1 s deadline, and needs 9 in 10 sets back: beside 3 other test workers on GitHub's
# Windows runner no message got through for 1.05 s once (2026-12-28), and 25 of 115 sets had no row once (2026-12-29)
@pytest.mark.parametrize("codec", ["raw", "jpeg"])
def test_rows_come_back(tmp_path, codec, monkeypatch):
	monkeypatch.setenv("PYTHONPATH", HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
	from luc3d_live_remote import gpu, rig
	tag = "t{}{}".format(os.getpid() % 10000, codec[0])
	port = FreePort()
	cams = 3
	feeder = Feed(tag, cams, 120, 60, after=str(tmp_path / "gpu" / "gpu-events.jsonl"))
	g = threading.Thread(target=gpu.Main, args=(["--connect", "127.0.0.1:{}".format(port), "--cameras", str(cams),
		"--prefix", tag + "g", "--out", str(tmp_path / "gpu"), "--live-module", "fake_live", "--until", "30"],),
		daemon=True)
	g.start()
	rig.Main(["--feed", tag, "--cameras", str(cams), "--listen", "127.0.0.1:{}".format(port), "--codec", codec,
		"--quality", "100", "--out", str(tmp_path / "rig"), "--wait-sec", "10", "--deadline-ms", "1000"])
	feeder.join(5)
	g.join(30)
	summary = json.load(open(tmp_path / "rig" / "rig-summary.json"))
	c = summary["counts"]
	# Each of the 120 sets was sent or skipped on purpose: the rig side never queues, so a slow computer skips more
	# (a Windows runner beside 3 other test workers sent 63 and 88)
	assert c["sets_sent"] + c["sets_skipped_busy"] >= 110, c
	assert c["sets_sent"] >= 30, c
	# Every set sent came back as a row, but for the last few still in campy-live's hands as the recording ended
	assert c["published_remote"] >= 0.9 * c["sets_sent"], c
	rows = np.genfromtxt(tmp_path / "rig" / "rig-rows.csv", delimiter=",", names=True, dtype=None, encoding=None)
	late = rows[~(rows["frame_to_row_ms"] < 1000)]
	assert not len(late), "{}: {}".format(rows.dtype.names, late.tolist()) # each late row's times: where it waited
	gs = json.load(open(tmp_path / "gpu" / "gpu-summary.json"))
	assert gs["counts"]["sets"] == summary["counts"]["sets_sent"]


@pytest.mark.alone # needs 60 rows of 90 frames: beside 3 other test workers on GitHub's Windows runner it had 58 once
# (2026-12-29)
def test_pixels_and_times_intact(tmp_path, monkeypatch):
	"""Reads the published ring itself while it runs: each row's means are the frames' values, its host times the
	rig's."""
	monkeypatch.setenv("PYTHONPATH", HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
	from luc3d_live_remote import gpu, rig
	tag = "p{}".format(os.getpid() % 10000)
	port = FreePort()
	cams = 2
	feeder = Feed(tag, cams, 90, 60, after=str(tmp_path / "gpu" / "gpu-events.jsonl"))
	threading.Thread(target=gpu.Main, args=(["--connect", "127.0.0.1:{}".format(port), "--cameras", str(cams),
		"--prefix", tag + "g", "--out", str(tmp_path / "gpu"), "--live-module", "fake_live", "--until", "30"],),
		daemon=True).start()
	seen = {}

	def Watch():
		t0 = time.monotonic()
		res = None
		while time.monotonic() - t0 < 20:
			if res is None:
				try:
					res = liveresults.Results(liveresults.RingName(tag))
				except (FileNotFoundError, ValueError):
					time.sleep(0.01)
					continue
			for n in range(1, res.Latest() + 1):
				if n not in seen:
					row = res.Read(n)
					if row is not None:
						seen[n] = row
			if res.Ended():
				return
			time.sleep(0.002)
	w = threading.Thread(target=Watch, daemon=True)
	w.start()
	rig.Main(["--feed", tag, "--cameras", str(cams), "--listen", "127.0.0.1:{}".format(port), "--codec", "raw",
		"--out", str(tmp_path / "rig"), "--wait-sec", "10"])
	w.join(5)
	feeder.join(5)
	assert len(seen) >= 60
	for row in seen.values():
		f = int(row["frame"])
		assert [float(x) for x in row["mean"]] == [Expected(f, c) for c in range(cams)]
		assert np.all(row["host_ns"] > 0)


@pytest.mark.alone # needs 60 rows of 90 frames, as the test above
def test_fallback_while_gpu_away(tmp_path, monkeypatch):
	"""No GPU side at all: the local fallback's rows are published, and each comes from it."""
	monkeypatch.setenv("PYTHONPATH", HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
	from luc3d_live_remote import rig
	import subprocess
	tag = "f{}".format(os.getpid() % 10000)
	cams = 2
	feeder = Feed(tag, cams, 90, 60)
	rings = ",".join(livefeed.RingName(tag, c) for c in range(cams))
	local = subprocess.Popen([sys.executable, os.path.join(HERE, "fake_live.py"), "--rings", rings, "--name",
		tag + "-local", "--ready-file", str(tmp_path / "r"), "--stop-file", str(tmp_path / "s")])
	try:
		rig.Main(["--feed", tag, "--cameras", str(cams), "--listen", "127.0.0.1:{}".format(FreePort()),
			"--fallback-results", liveresults.RingName(tag + "-local"), "--out", str(tmp_path / "rig"),
			"--wait-sec", "10"])
	finally:
		open(tmp_path / "s", "w").close()
		local.wait(10)
	feeder.join(5)
	s = json.load(open(tmp_path / "rig" / "rig-summary.json"))
	assert s["counts"]["published_local"] >= 60, s["counts"]
	assert s["counts"]["published_remote"] == 0


class Proxy:
	"""A TCP relay between the GPU side and the rig side that a test can stall (bytes held, as a network that stops
	passing them) and cut (every connection closed, as a link that drops)."""

	def __init__(self, target_port):
		self.target = target_port
		self.listener = socket.socket()
		self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
		self.listener.bind(("127.0.0.1", 0))
		self.listener.listen(4)
		self.port = self.listener.getsockname()[1]
		self.flowing = threading.Event()
		self.flowing.set()
		self.lock = threading.Lock()
		self.conns = []
		threading.Thread(target=self.Accept, daemon=True).start()

	def Accept(self):
		while True:
			try:
				a, _ = self.listener.accept()
			except OSError:
				return
			try:
				b = socket.create_connection(("127.0.0.1", self.target), timeout=1)
				b.settimeout(None)
			except OSError:
				a.close() # nothing listening yet: as ssh with no rig side behind it
				continue
			for x in (a, b): # as the sides' own sockets (and ssh's): without it, rows wait on delayed ACKs
				x.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
			with self.lock:
				self.conns += [a, b]
			for x, y in ((a, b), (b, a)):
				threading.Thread(target=self.Pipe, args=(x, y), daemon=True).start()

	def Pipe(self, x, y):
		try:
			while True:
				data = x.recv(1 << 16)
				if not data:
					break
				self.flowing.wait()
				y.sendall(data)
		except OSError:
			pass
		finally:
			for s in (x, y):
				try:
					s.shutdown(socket.SHUT_RDWR)
				except OSError:
					pass
				s.close()

	def Cut(self):
		with self.lock:
			conns, self.conns = self.conns, []
		for s in conns:
			try:
				s.shutdown(socket.SHUT_RDWR)
			except OSError:
				pass
			s.close()

	def Close(self):
		self.listener.close()
		self.Cut()


def test_percentiles_over_every_frame():
	# 100 frames, 97 with a row: the 99th percentile falls on a frame that has none. Over the rows alone it is 97 ms
	from luc3d_live_remote import stats
	ms = [float(k) for k in range(1, 98)]
	assert stats.Percentiles(ms)["p99"] == 97
	assert stats.PercentilesOver(ms, 100) == {"n": 100, "missing": 3, "p50": 50.0, "p90": 90.0, "p99": None}
	assert stats.PercentilesOver(ms + [98.0, 99.0], 100)["p99"] == 99
	assert stats.PercentilesOver([], 0) == {"n": 0, "missing": 0, "p50": None, "p90": None, "p99": None}


@pytest.mark.alone # a 400 ms stall, timed
def test_summary_counts_skipped_and_partial_frames(tmp_path, monkeypatch):
	"""The link stalls for 400 ms, so sets are skipped, and every tenth row is made without one camera: the summary's
	every_frame counts both as misses, while the percentiles of the rows that came back show neither. unit_rows.py
	counts the same from the logs."""
	monkeypatch.setenv("PYTHONPATH", HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
	monkeypatch.syspath_prepend(HERE)
	import unit_rows
	from luc3d_live_remote import gpu, rig
	tag = "e{}".format(os.getpid() % 10000)
	cams, fps, frames = 2, 60, 180
	port = FreePort()
	proxy = Proxy(port)
	gpuOut, rigOut = tmp_path / "gpu", tmp_path / "rig"
	feeder = Feed(tag, cams, frames, fps, after=str(gpuOut / "gpu-events.jsonl"))
	g = threading.Thread(target=gpu.Main, args=(["--connect", "127.0.0.1:{}".format(proxy.port), "--cameras", str(cams),
		"--prefix", tag + "g", "--out", str(gpuOut), "--live-module", "fake_live", "--until", "30", "--",
		"--leave-out-every", "10"],), daemon=True)
	g.start()

	def Stall():
		t_end = time.monotonic() + 20
		while time.monotonic() < t_end and not (os.path.exists(rigOut / "rig-sets.csv") and
				'"kind": "publishing"' in open(rigOut / "rig-events.jsonl").read()):
			time.sleep(0.02)
		time.sleep(1.0)
		proxy.flowing.clear()
		time.sleep(0.4)
		proxy.flowing.set()
	threading.Thread(target=Stall, daemon=True).start()
	try:
		rig.Main(["--feed", tag, "--cameras", str(cams), "--listen", "127.0.0.1:{}".format(port), "--codec", "raw",
			"--deadline-ms", "1000", "--out", str(rigOut), "--wait-sec", "20"])
	finally:
		proxy.Close()
	feeder.join(5)
	g.join(30)
	s = json.load(open(rigOut / "rig-summary.json"))
	c, e = s["counts"], s["every_frame"]
	assert e["frames"] == frames, e
	assert c["sets_skipped_busy"] >= 10, c # the stall's
	assert e["sets_sent"] == c["sets_sent"] and e["rows"] == c["published_remote"], (c, e)
	partial = e["rows"] - e["rows_all_cameras"]
	assert 0.05 * e["rows"] <= partial <= 0.12 * e["rows"], e
	assert e["within_limit_all_cameras"] == e["rows_all_cameras"] < e["rows"] == e["within_limit"], e
	assert e["within_limit_all_cameras_percent"] == round(100 * e["rows_all_cameras"] / frames, 2), e
	assert e["frame_to_row_ms"]["n"] == frames and e["frame_to_row_ms"]["missing"] == frames - e["rows_all_cameras"], e
	# Over 1 % of the frames are missing: no 99th percentile, though the rows that came back have one
	assert e["frame_to_row_ms"]["p50"] is not None and e["frame_to_row_ms"]["p99"] is None, e
	assert s["frame_to_row_ms"]["remote"]["p99"] < 1000, s["frame_to_row_ms"]
	assert e["longest_pause_ms"] >= 300, e
	# The same from the logs the run left
	u = unit_rows.Summary(str(rigOut), 1000, gpu=str(gpuOut), unit=0)
	for k in ("frames", "sets_sent", "rows", "rows_all_cameras", "within_limit_all_cameras", "frame_to_row_ms"):
		assert u[k] == e[k], (k, u, e)
	assert abs(u["longest_pause_ms"] - e["longest_pause_ms"]) < 0.2, (u, e)
	assert max(x["ack"] for x in u["slow_acks"]) >= 300, u["slow_acks"]


@pytest.mark.alone # times a 50 ms deadline: beside other tests' load, a gap can pass for a stall
def test_stall_and_drop_mid_recording(tmp_path, monkeypatch):
	"""The link stalls for 0.5 s, then drops: the fallback's rows fill in within the deadline each time, every
	published frame is newer than the last, the GPU side comes back by itself and its rows take over again."""
	monkeypatch.setenv("PYTHONPATH", HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
	from luc3d_live_remote import gpu, rig
	import subprocess
	tag = "s{}".format(os.getpid() % 10000)
	cams, fps, frames = 2, 60, 330
	port = FreePort()
	proxy = Proxy(port)
	gpuOut = tmp_path / "gpu"
	feeder = Feed(tag, cams, frames, fps, after=str(gpuOut / "gpu-events.jsonl"))
	rings = ",".join(livefeed.RingName(tag, c) for c in range(cams))
	local = subprocess.Popen([sys.executable, os.path.join(HERE, "fake_live.py"), "--rings", rings, "--name",
		tag + "-local", "--ready-file", str(tmp_path / "r"), "--stop-file", str(tmp_path / "s")])
	threading.Thread(target=gpu.Main, args=(["--connect", "127.0.0.1:{}".format(proxy.port), "--cameras", str(cams),
		"--prefix", tag + "g", "--out", str(gpuOut), "--live-module", "fake_live", "--until", "40"],),
		daemon=True).start()
	frameSeq = []

	def Watch():
		res, n = None, 0
		t_end = time.monotonic() + 30
		while time.monotonic() < t_end:
			if res is None:
				try:
					res = liveresults.Results(liveresults.RingName(tag))
				except (FileNotFoundError, ValueError):
					time.sleep(0.01)
					continue
			while n < res.Latest():
				n += 1
				row = res.Read(n)
				if row is not None:
					frameSeq.append(int(row["frame"]))
			if res.Ended():
				return
			time.sleep(0.002)

	def Trouble():
		# Times from the first frame (the feed starts once the GPU side has the rig's hello)
		t_end = time.monotonic() + 20
		while time.monotonic() < t_end:
			if os.path.exists(gpuOut / "gpu-events.jsonl") and '"kind": "rig"' in open(gpuOut / "gpu-events.jsonl").read():
				break
			time.sleep(0.02)
		time.sleep(0.8 + 1.2)
		proxy.flowing.clear() # stall
		time.sleep(0.5)
		proxy.flowing.set()
		time.sleep(1.3)
		proxy.Cut() # drop: the GPU side connects again through the proxy
	w = threading.Thread(target=Watch, daemon=True)
	w.start()
	threading.Thread(target=Trouble, daemon=True).start()
	try:
		rig.Main(["--feed", tag, "--cameras", str(cams), "--listen", "127.0.0.1:{}".format(port), "--codec", "jpeg",
			"--fallback-results", liveresults.RingName(tag + "-local"), "--deadline-ms", "50", "--switch-ms", "100",
			"--recover-sets", "15", "--out", str(tmp_path / "rig"), "--wait-sec", "20"])
	finally:
		open(tmp_path / "s", "w").close()
		local.wait(10)
		proxy.Close()
	w.join(5)
	feeder.join(5)
	s = json.load(open(tmp_path / "rig" / "rig-summary.json"))
	c = s["counts"]
	assert c["connections"] >= 2, c
	assert c["published_remote"] >= 60 and c["published_local"] >= 30, c
	assert c["switches"] >= 3, c # to remote at the start, to local at the stall, back, to local at the drop, back
	assert c["rows_other_layout"] == 0, c
	# Every published frame newer than the last, and nearly every frame published
	assert frameSeq == sorted(set(frameSeq)), "published out of order"
	assert len(frameSeq) >= 0.9 * frames, (len(frameSeq), frames)
	# The stall (500 ms) never shows as a gap: each frame had a row by its deadline (50 ms) plus scheduling
	assert s["gaps"]["longest_ms"] < 200, s["gaps"]
	events = [json.loads(line) for line in open(tmp_path / "rig" / "rig-events.jsonl")]
	switches = [e["to"] for e in events if e["kind"] == "switch"]
	# to remote at the start; to local at the stall, back; to local at the drop, back (no switch as it ends)
	assert switches == ["remote", "local", "remote", "local", "remote"], switches
	assert [e["why"] for e in events if e["kind"] == "switch"][3] in ("no connection", "new connection")


SSHD = "/usr/sbin/sshd"


class UserSshd:
	"""An sshd of this user's own on 127.0.0.1 (no root: it can only let this user in), with throwaway host and client
	keys, the client key restricted by options. For the relay's tests; skipped where there is no sshd."""

	def __init__(self, folder, options):
		import shutil, subprocess
		if not (os.path.exists(SSHD) and shutil.which("ssh") and shutil.which("ssh-keygen")) or os.name == "nt":
			pytest.skip("no sshd here")
		folder.mkdir(parents=True, exist_ok=True)
		self.folder = folder
		for name in ("host", "client", "probe"):
			subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(folder / name)], check=True)
		self.key = str(folder / "client")
		(folder / "ak").write_text("{} {}restrict,command=\"echo sshd-runs-commands\" {}".format(options,
			(folder / "client.pub").read_text(), (folder / "probe.pub").read_text()))
		self.port = FreePort()
		(folder / "sshd_config").write_text("\n".join([
			"Port {}".format(self.port), "ListenAddress 127.0.0.1", "HostKey {}".format(folder / "host"),
			"AuthorizedKeysFile {}".format(folder / "ak"), "PidFile {}".format(folder / "sshd.pid"), "UsePAM no",
			"StrictModes no", "PasswordAuthentication no", "KbdInteractiveAuthentication no", "LogLevel VERBOSE", ""]))
		self.log = open(folder / "sshd.log", "w")
		self.proc = subprocess.Popen([SSHD, "-D", "-e", "-f", str(folder / "sshd_config")], stdout=self.log,
			stderr=subprocess.STDOUT)
		t_end = time.monotonic() + 5
		while time.monotonic() < t_end:
			if self.proc.poll() is not None:
				pytest.skip("sshd won't run as this user here: {}".format((folder / "sshd.log").read_text()[-300:]))
			try:
				socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
				break
			except OSError:
				time.sleep(0.05)
		self.target = "{}@127.0.0.1".format(os.environ.get("USER") or os.getlogin())
		self.options = ["-p {}".format(self.port), "-o UserKnownHostsFile={}".format(folder / "known_hosts"),
			"-o LogLevel=ERROR"]
		# Some computers don't let a user's own sshd start a shell (a cluster's batch nodes: execve EACCES)
		code, out = self.Ssh(self.target, key=str(folder / "probe"))
		if "sshd-runs-commands" not in out:
			self.Close()
			pytest.skip("an sshd of this user's can't run commands here: {}".format(out.strip()[-200:]))

	def Ssh(self, *args, timeout=10, key=None):
		"""Runs ssh with the restricted key: (exit code, output)."""
		import subprocess
		cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-i", key or self.key,
			"-o", "StrictHostKeyChecking=no"] + [x for o in self.options for x in o.split(None, 1)] + list(args)
		try:
			r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
			return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")
		except subprocess.TimeoutExpired as e:
			return None, ((e.stdout or b"") + (e.stderr or b"")).decode("utf-8", "replace")

	def Close(self):
		self.proc.terminate()
		self.proc.wait(5)
		self.log.close()


def RelayCommand(port):
	path = os.pathsep.join([HERE] + sys.path[1:] + [os.environ.get("PYTHONPATH", "")])
	return 'from="127.0.0.1",restrict,command="/usr/bin/env PYTHONPATH={} {} -m luc3d_live_remote relay {}"'.format(path,
		sys.executable, port)


STAND_IN_SSH = """
import os, socket, sys
if os.name == "nt": # ssh there reads its input as the socket it is
	import msvcrt
	s = socket.socket(socket.AF_INET, socket.SOCK_STREAM, 0, fileno=msvcrt.get_osfhandle(0))
	nodelay = s.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
else:
	s, nodelay = socket.socket(fileno=0), 1
s.sendall(b"nodelay" if nodelay else b"delayed")
n = 0
while n < 3_000_000:
	data = s.recv(1 << 16)
	if not data:
		break
	n += len(data)
	s.sendall(data)
while s.recv(1 << 16): # until the other end has read everything: Windows drops what is still on its way as this ends
	pass
sys.stderr.write("asked for " + sys.argv[-1])
sys.stderr.flush() # _exit writes nothing out
os._exit(7)
"""


def test_ssh_gets_a_socket_on_every_system(tmp_path, monkeypatch):
	"""tunnel.Session hands ssh one end of a socket pair as its input and output (on Windows a socket isn't a file
	descriptor, and starting ssh failed there), bytes pass whole both ways at once, and its end closes the link."""
	from luc3d_live_remote import tunnel
	monkeypatch.setattr(tunnel, "SSH", [sys.executable, "-c", STAND_IN_SSH], raising=False)
	s = tunnel.Session("someone@rig", log=str(tmp_path / "ssh.log"))
	try:
		s.sock.settimeout(20)
		payload = os.urandom(3_000_000)
		threading.Thread(target=s.sock.sendall, args=(payload,), daemon=True).start()
		got = b""
		while len(got) < 7 + len(payload):
			data = s.sock.recv(1 << 20)
			assert data, (len(got), s.Why())
			got += data
		assert got[:7] == b"nodelay" and got[7:] == payload
		s.sock.shutdown(socket.SHUT_WR)
		assert s.proc.wait(20) == 7
		try:
			assert s.sock.recv(1) == b""
		except ConnectionResetError: # Windows
			pass
		assert s.Why() == "asked for someone@rig"
	finally:
		s.Close()


def test_through_ssh_relay(tmp_path, monkeypatch):
	"""The GPU side reaches the rig side through ssh, the rig's sshd running the relay as the key's forced command:
	rows come back as through TCP. The same key opens no forward either way and runs no command of its own."""
	monkeypatch.setenv("PYTHONPATH", HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
	from luc3d_live_remote import gpu, rig
	tag = "h{}".format(os.getpid() % 10000)
	cams, port = 2, FreePort()
	sshd = UserSshd(tmp_path / "sshd", RelayCommand(port))
	try:
		gpuOut = tmp_path / "gpu"
		feeder = Feed(tag, cams, 90, 60, after=str(gpuOut / "gpu-events.jsonl"))
		args = ["--ssh", sshd.target, "--key", sshd.key, "--cameras", str(cams), "--prefix", tag + "g",
			"--out", str(gpuOut), "--live-module", "fake_live", "--until", "30"]
		for o in sshd.options:
			args += ["--ssh-option", o]
		g = threading.Thread(target=gpu.Main, args=(args,), daemon=True)
		g.start()
		rig.Main(["--feed", tag, "--cameras", str(cams), "--listen", "127.0.0.1:{}".format(port), "--codec", "jpeg",
			"--out", str(tmp_path / "rig"), "--wait-sec", "10", "--deadline-ms", "1000"])
		feeder.join(5)
		g.join(30)
		s = json.load(open(tmp_path / "rig" / "rig-summary.json"))
		assert s["counts"]["published_remote"] >= 60, s["counts"]
		gs = json.load(open(gpuOut / "gpu-summary.json"))
		assert gs["counts"]["sets"] == s["counts"]["sets_sent"]

		# The key, asked for anything else: a listener on the rig (-R), a forward to another port (-L), a command
		code, out = sshd.Ssh("-N", "-o", "ExitOnForwardFailure=yes", "-R", "127.0.0.1:{}:127.0.0.1:9".format(
			FreePort()), sshd.target, timeout=8)
		assert code not in (0, None), ("-R allowed", out)
		code, out = sshd.Ssh("-W", "127.0.0.1:{}".format(sshd.port), sshd.target, timeout=8)
		assert "SSH-" not in out, ("-W reached sshd's port", out)
		code, out = sshd.Ssh(sshd.target, "echo", "RAN-MY-COMMAND", timeout=8)
		assert "RAN-MY-COMMAND" not in out, out # the relay ran instead (and found no rig side: exit 3)
	finally:
		sshd.Close()


def test_relay_reads_nothing_before_the_rig_side_speaks():
	"""The relay passes on nothing the client sends until the rig side has sent its first bytes, and ends if the rig
	side says nothing in --answer-s."""
	import subprocess
	srv = socket.socket()
	srv.bind(("127.0.0.1", 0))
	srv.listen(2)
	port = srv.getsockname()[1]
	srv.settimeout(5)
	payload = os.urandom(100_000)

	# The rig side answers after a while: nothing comes through before, everything after
	relay = subprocess.Popen([sys.executable, "-m", "luc3d_live_remote", "relay", str(port), "--answer-s", "5"],
		stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
	def Write(): # more than a pipe holds: blocks until the relay reads, once the rig side has spoken
		relay.stdin.write(payload)
		relay.stdin.flush()
	writer = threading.Thread(target=Write, daemon=True)
	writer.start()
	conn, _ = srv.accept()
	conn.settimeout(0.5)
	with pytest.raises(socket.timeout):
		conn.recv(1)
	conn.sendall(b"HELO")
	assert relay.stdout.read(4) == b"HELO"
	got = b""
	conn.settimeout(5)
	while len(got) < len(payload):
		data = conn.recv(1 << 16)
		assert data, "the relay ended early"
		got += data
	assert got == payload
	writer.join(5)
	relay.stdin.close()
	assert relay.wait(5) == 0
	conn.close()

	# The rig side says nothing: the relay ends, having passed on nothing
	relay = subprocess.Popen([sys.executable, "-m", "luc3d_live_remote", "relay", str(port), "--answer-s", "1"],
		stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
	relay.stdin.write(payload[:1000])
	relay.stdin.flush()
	conn, _ = srv.accept()
	assert relay.wait(5) == 0
	# Its line, not all until the pipe closes: on Windows this process can hold a copy of the pipe's other end for as
	# long as pytest keeps an error raised while Popen made the pipe (a ring an earlier test left, collected just then)
	assert b"said nothing" in relay.stderr.readline()
	conn.settimeout(1)
	assert conn.recv(1) == b"" # closed, nothing passed on
	conn.close()
	srv.close()
