"""
The GPU side: runs on a GPU far from the rig (a cluster's GPU node), for the
experiment's window.

1. Starts campy-live at once, unchanged (luc3d_live_pose.live, with the
   arguments after --), reading rings named <prefix>-0 .. <prefix>-<n-1> on
   this machine. It loads and warms its models while nothing is connected,
   so it is ready before the rig's first frame.
2. Connects to the rig side (rig.py): straight to --connect host:port, or
   through ssh (--ssh user@rig: the rig's sshd runs the relay, which joins
   the session to the rig side's 127.0.0.1:47400; tunnel.py). The job dials
   out, so nothing on the rig or on the cluster needs an open port. It
   connects again whenever the connection drops, until --until.
3. Each set the rig sends is decoded and written into the rings, with the
   rig's frame numbers and host times, as campy writes them on the rig. It
   answers ACK with when it got it.
4. Every row campy-live puts in its results ring (<prefix>-results) goes
   back to the rig (ROW), and the ring's description first (DESC).

Logs, in --out: gpu-sets.csv (one line per set received), gpu-events.jsonl,
gpu-summary.json, and campy-live's own log and summary (campy-live.npy/.json).
"""

import argparse, os, socket, subprocess, sys, threading, time
from datetime import datetime

import numpy as np

from luc3d_feeds import livefeed, liveresults, strictjson
from luc3d_live_remote import codec, stats, tunnel, wire


def Now():
	return time.perf_counter_ns()


def Until(text):
	"""--until: an ISO time today or later ("2026-12-06T18:00"), a clock time ("18:00"), or seconds from now."""
	if not text:
		return float("inf")
	try:
		return time.time() + float(text)
	except ValueError:
		pass
	if len(text) <= 5 and ":" in text:
		h, m = (int(x) for x in text.split(":"))
		t = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
		if t.timestamp() < time.time():
			t = t.replace(day=t.day + 1)
		return t.timestamp()
	return datetime.fromisoformat(text).timestamp()


class Rings:
	"""The camera rings on this machine, made from the rig's HELO, kept across reconnections."""

	def __init__(self, prefix, events):
		self.prefix, self.events = prefix, events
		self.writers = []
		self.layout = None

	def Make(self, hello):
		cams = hello["cameras"]
		layout = [(tuple(c["shape"]), c["dtype"]) for c in cams]
		if layout == self.layout and self.writers:
			return False
		self.Close()
		for i, c in enumerate(cams):
			desc = strictjson.dumps({"kind": livefeed.CAMERA_KIND, "remote": hello.get("rig", ""),
				"rig_ring": c.get("ring", "")}, separators=(",", ":"))
			self.writers.append(livefeed.RingWriter(livefeed.RingName(self.prefix, i), tuple(c["shape"]),
				np.dtype(c["dtype"]), slots=livefeed.DEFAULT_SLOTS, frameRate=float(hello.get("frame_rate") or 0),
				camera=i, cameraName=c.get("name") or "Camera{}".format(i), description=desc))
		self.layout = layout
		self.events("rings", cameras=len(cams), shape=list(layout[0][0]), prefix=self.prefix)
		return True

	def Close(self):
		for w in self.writers:
			try:
				w.Close()
			except Exception:
				pass
		self.writers = []
		self.layout = None


class Live:
	"""campy-live, as a child process; started once, stopped at the end (its stop file)."""

	def __init__(self, args, out, events):
		self.events = events
		self.ready = os.path.join(out, "campy-live.ready")
		self.stop = os.path.join(out, "campy-live.stop")
		for p in (self.ready, self.stop):
			if os.path.exists(p):
				os.remove(p)
		rings = ",".join(livefeed.RingName(args.prefix, i) for i in range(args.cameras))
		module = args.live_module
		self.cmd = [sys.executable, "-m", module, "--rings", rings, "--cameras", str(args.cameras),
			"--name", args.prefix, "--wait-sec", "inf", "--ready-file", self.ready, "--stop-file", self.stop,
			"--out", os.path.join(out, "campy-live")] + list(args.live_args)
		self.log = open(os.path.join(out, "campy-live.console.txt"), "a", buffering=1)
		self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT)
		self.started = time.time()
		events("campy-live started", pid=self.proc.pid, cmd=" ".join(self.cmd))

	def Ready(self):
		return os.path.exists(self.ready)

	def Alive(self):
		return self.proc.poll() is None

	def Stop(self, wait=60):
		if self.proc.poll() is None:
			open(self.stop, "w").close()
			try:
				self.proc.wait(wait)
			except subprocess.TimeoutExpired:
				self.proc.terminate()
				try:
					self.proc.wait(10)
				except subprocess.TimeoutExpired:
					self.proc.kill()
		self.events("campy-live ended", code=self.proc.returncode)
		self.log.close()


class Link:
	"""One connection to the rig: its socket, a lock for sending, and what it has seen."""

	def __init__(self, sock):
		self.sock = sock
		self.lock = threading.Lock()
		self.alive = True
		self.hello = False # the rig side said who it is (through ssh, a connection is made with no rig side)

	def Send(self, kind, body=b""):
		with self.lock:
			wire.Send(self.sock, kind, body)

	def Close(self):
		self.alive = False
		try:
			self.sock.shutdown(socket.SHUT_RDWR)
		except OSError:
			pass
		self.sock.close()


class Gpu:
	def __init__(self, args):
		self.args = args
		os.makedirs(args.out, exist_ok=True)
		self.events = stats.Events(os.path.join(args.out, "gpu-events.jsonl"))
		self.sets = stats.Csv(os.path.join(args.out, "gpu-sets.csv"), ["set", "cameras", "bytes", "recv_ns",
			"rings_ns", "decode_ms", "sent_ns_rig"])
		self.rings = Rings(args.prefix, self.events)
		self.decoder = codec.Decoder(threads=args.decode_threads)
		self.received = {} # set number -> (receive ns, rings ns), for the rows
		self.link = None
		self.session = None # the ssh to the rig (--ssh)
		self.until = Until(args.until)
		self.counts = dict(sets=0, rows=0, connections=0, rows_unsent=0)
		self.recordingEnded = False
		self.live = None
		self.decodeMs = []
		self.stop = threading.Event()

	# Results: campy-live's rows back to the rig
	def Forward(self):
		results, last, sentDesc = None, 0, None
		while not self.stop.is_set():
			if results is None:
				try:
					results = liveresults.Results(liveresults.RingName(self.args.prefix))
					last = results.Latest()
					sentDesc = None
					self.events("results ring", rows=last)
				except (FileNotFoundError, ValueError):
					time.sleep(0.05)
					continue
			link = self.link
			if link is not None and link.alive and sentDesc is not link:
				try:
					link.Send(b"DESC", strictjson.dumps(results.description).encode("utf-8"))
					sentDesc = link
				except OSError:
					pass
			latest = results.Latest()
			if latest == last:
				if results.Ended():
					results.Close()
					results = None
					continue
				time.sleep(self.args.poll_ms / 1000)
				continue
			for n in range(max(last + 1, latest - results.slots + 1), latest + 1):
				row = results.Read(n)
				if row is None:
					continue
				seen = Now()
				frame = int(row["frame"])
				recv, rings = self.received.get(frame, (0, 0))
				self.counts["rows"] += 1
				if link is None or not link.alive:
					self.counts["rows_unsent"] += 1
					continue
				try:
					link.Send(b"ROW ", [wire.ROW_HEAD.pack(n, frame, recv, rings, seen), row.tobytes()])
				except OSError:
					self.counts["rows_unsent"] += 1
			last = latest

	# Sets: from the rig into the rings
	def Serve(self, link):
		kind, body = wire.Recv(link.sock)
		if kind != b"HELO":
			raise ValueError("the rig began with {}".format(kind))
		hello = strictjson.loads(bytes(body).decode("utf-8"))
		link.hello = True
		if len(hello["cameras"]) != self.args.cameras:
			self.events("refused", reason="the rig has {} cameras, campy-live here was started for {}".format(
				len(hello["cameras"]), self.args.cameras))
			link.Send(b"BYE ", strictjson.dumps({"reason": "cameras"}).encode())
			return
		self.recordingEnded = False
		self.rings.Make(hello)
		self.link = link
		self.events("rig", host=hello.get("rig"), codec=hello.get("codec"), cameras=len(hello["cameras"]),
			ready=self.live.Ready())
		shapes = [(tuple(c["shape"]), np.dtype(c["dtype"])) for c in hello["cameras"]]
		writers = self.rings.writers
		while not self.stop.is_set():
			kind, body = wire.Recv(link.sock)
			t_recv = Now()
			if kind == b"SET ":
				n, sent, cams = wire.UnpackSet(body)
				items = [(c[3], c[4], shapes[i][0], shapes[i][1]) for i, c in enumerate(cams)]
				imgs = self.decoder.Decode(items)
				t_dec = Now()
				for i, (img, c) in enumerate(zip(imgs, cams)):
					writers[i].Write(img, c[0], c[1], c[2])
				t_rings = Now()
				self.received[n] = (t_recv, t_rings)
				if len(self.received) > 4096:
					for k in sorted(self.received)[:2048]:
						del self.received[k]
				link.Send(b"ACK ", wire.ACK.pack(n, t_recv, t_rings))
				self.counts["sets"] += 1
				self.decodeMs.append((t_dec - t_recv) / 1e6)
				self.sets.Write(set=n, cameras=len(cams), bytes=len(body), recv_ns=t_recv, rings_ns=t_rings,
					decode_ms=round((t_dec - t_recv) / 1e6, 3), sent_ns_rig=sent)
			elif kind == b"PING":
				link.Send(b"PONG", bytes(body))
			elif kind == b"PONG":
				pass
			elif kind == b"BYE ":
				why = strictjson.loads(bytes(body).decode("utf-8") or "{}")
				self.events("rig says bye", **why)
				if why.get("reason") == "recording ended":
					self.recordingEnded = True
				return
			else:
				raise ValueError("unknown message {}".format(kind))

	def Connect(self):
		a = self.args
		if a.ssh:
			extra = [x for o in a.ssh_option for x in o.split(None, 1)]
			self.session = tunnel.Session(a.ssh, a.key, log=os.path.join(a.out, "ssh.log"), extra=extra)
			return wire.Tune(self.session.sock)
		host, port = a.connect.rsplit(":", 1)
		sock = socket.create_connection((host, int(port)), timeout=5)
		sock.settimeout(None)
		return wire.Tune(sock)

	def EndSession(self):
		"""Ends the ssh, and says what it said last (why it ended)."""
		s, self.session = self.session, None
		if s is None:
			return ""
		s.Close()
		return s.Why()

	def Run(self):
		a = self.args
		self.events("start", host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"),
			until=datetime.fromtimestamp(self.until).isoformat(timespec="seconds") if self.until < float("inf") else None)
		self.live = Live(a, a.out, self.events)
		threading.Thread(target=self.Forward, daemon=True).start()
		wait = 0.5
		try:
			while time.time() < self.until and self.live.Alive():
				try:
					link = Link(self.Connect())
				except OSError as e:
					self.events("no rig", quiet=wait < 30, error=str(e)[:200])
					time.sleep(min(wait, max(0, self.until - time.time())))
					wait = min(wait * 2, 4)
					continue
				self.counts["connections"] += 1
				self.events("connected", quiet=wait > 1, n=self.counts["connections"])
				try:
					self.Serve(link)
				except (wire.Closed, OSError, ValueError) as e:
					self.events("disconnected", quiet=not link.hello and wait > 1,
						error="{}: {}".format(type(e).__name__, e)[:200])
				finally:
					self.link = None
					link.Close()
					why = self.EndSession()
					if why and not link.hello:
						self.events("ssh", quiet=wait > 1, said=why)
				if link.hello:
					wait = 0.5
				else:
					# ssh connects even with no rig side running (the relay then ends): try again, not at once
					time.sleep(min(wait, max(0, self.until - time.time())))
					wait = min(wait * 2, 4)
				if self.recordingEnded and not a.serve_again:
					break
		finally:
			self.stop.set()
			if self.link is not None:
				try:
					self.link.Send(b"BYE ", strictjson.dumps({"reason": "gpu job ends"}).encode())
				except OSError:
					pass
			self.rings.Close() # campy-live sees its feed end, and ends with its summary
			self.live.Stop()
			self.EndSession()
			self.sets.Close()
			summary = dict(counts=self.counts, decode_ms=stats.Percentiles(self.decodeMs),
				host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"))
			stats.WriteJson(os.path.join(a.out, "gpu-summary.json"), summary)
			self.events("end", **self.counts)
			self.events.Close()


def Parser():
	p = argparse.ArgumentParser(prog="luc3d-live-remote gpu", description="The GPU side of a remote campy-live "
		"(luc3d_live_remote/gpu.py). Arguments after -- go to campy-live.")
	p.add_argument("--connect", default="", help="host:port of the rig side, reached directly")
	p.add_argument("--ssh", default="", help="user@rig: reach the rig side through ssh, the rig running the relay "
		"as the key's forced command (tunnel.py)")
	p.add_argument("--key", default="", help="--ssh: the private key (the rig accepts it for the relay only)")
	p.add_argument("--ssh-option", action="append", default=[], help=argparse.SUPPRESS) # tests: "-p 2299", ...
	p.add_argument("--cameras", type=int, required=True, help="How many cameras the rig sends (campy-live's --cameras)")
	p.add_argument("--prefix", default="", help="The rings' names here (default rt-<job id or pid>)")
	p.add_argument("--until", default="", help="End then: a time (18:00, 2026-12-06T18:00) or seconds from now; "
		"default: when the rig says its recording ended")
	p.add_argument("--serve-again", action="store_true", help="After the rig's recording ends, wait for the next one "
		"(until --until) with the same campy-live")
	p.add_argument("--out", default="", help="Folder for the logs (default ./remote-<date_time>)")
	p.add_argument("--decode-threads", type=int, default=8)
	p.add_argument("--poll-ms", type=float, default=0.2, help="How often to look for campy-live's new rows")
	p.add_argument("--live-module", default="luc3d_live_pose.live", help=argparse.SUPPRESS) # tests: a stand-in
	p.add_argument("live_args", nargs=argparse.REMAINDER)
	return p


def Main(argv=None):
	args = Parser().parse_args(argv)
	if args.live_args and args.live_args[0] == "--":
		args.live_args = args.live_args[1:]
	if bool(args.ssh) == bool(args.connect):
		raise SystemExit("give --connect host:port or --ssh user@rig")
	if not args.prefix:
		args.prefix = "rt-{}".format(os.environ.get("SLURM_JOB_ID") or os.getpid())
	if not args.out:
		args.out = "remote-" + datetime.now().strftime("%Y%m%d_%H%M%S")
	Gpu(args).Run()
