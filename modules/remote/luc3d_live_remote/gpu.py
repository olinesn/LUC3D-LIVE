"""
The GPU side: runs on a GPU far from the cameras (a cluster's GPU node, a lab
server), for the experiment's window.

1. Starts campy-live at once, unchanged (luc3d_live_pose.live, with the
   arguments after --), reading rings named <prefix>-0 .. <prefix>-<n-1> on
   this machine. It loads and warms its models while nothing is connected,
   so it is ready before the first frame.
2. Connects to the rig side (rig.py) of one rig (--connect host:port, or
   --ssh user@rig: the rig's sshd runs the relay, which joins the session to
   the rig side's 127.0.0.1:47400; tunnel.py), or of several camera units
   (--unit, once a unit, in camera order: each a small computer with a
   camera or two, all triggered together). It dials out, so nothing on the
   cameras' side or the cluster needs an open port, and connects again
   whenever a connection drops, until --until.
3. Each set a rig or unit sends is decoded and written into the rings, with
   its frame numbers and host times, as campy writes them, and answered with
   ACK. With units, each unit's cameras have their own rings, written as
   their frames come; campy-live pairs the cameras' frames itself, as it does
   a rig's cameras (by frame number, and by host time when they drift), and
   leaves out a camera that stalls (its --stall-ms). For that the host times
   must be on one clock: each unit's are put on this computer's (its offset
   learnt from PING/PONG, wire.py).
4. Every row campy-live puts in its results ring (<prefix>-results) goes
   back to the rig, or to every unit (ROW), the ring's description first
   (DESC). On a lab server the results ring is here too, beside every
   camera's frames.

Logs, in --out: gpu-sets.csv (one line per set received), gpu-events.jsonl,
gpu-summary.json, and campy-live's own log and summary (campy-live.npy/.json).
"""

import argparse, collections, os, socket, subprocess, sys, threading, time
from datetime import datetime

import numpy as np

from luc3d_feeds import clock, livefeed, liveresults, strictjson
from luc3d_live_remote import codec, stats, stream, tunnel, wire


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
	"""The camera rings on this machine, made from each rig's or unit's HELO, kept across reconnections."""

	def __init__(self, prefix, events):
		self.prefix, self.events = prefix, events
		self.writers = {} # slot -> RingWriter
		self.layout = {} # slot -> (shape, dtype, name)
		self.lock = threading.Lock()

	def Make(self, hello, first=0, unit=""):
		"""The rings for slots first.. of hello's cameras; None, or why they can't be made."""
		cams = hello["cameras"]
		with self.lock:
			mine = range(first, first + len(cams))
			names = {self.layout[s][2] for s in self.layout if s not in mine}
			dup = [c.get("name") for c in cams if c.get("name") in names]
			if dup:
				return "camera names {} are another unit's too".format(", ".join(dup))
			made = 0
			for i, c in enumerate(cams):
				slot = first + i
				name = c.get("name") or "Camera{}".format(slot)
				layout = (tuple(c["shape"]), c["dtype"], name)
				if self.layout.get(slot) == layout and slot in self.writers:
					continue
				old = self.writers.pop(slot, None)
				if old is not None:
					old.Close()
				desc = strictjson.dumps({"kind": livefeed.CAMERA_KIND, "remote": hello.get("rig", ""),
					"unit": unit, "rig_ring": c.get("ring", "")}, separators=(",", ":"))
				self.writers[slot] = livefeed.RingWriter(livefeed.RingName(self.prefix, slot), tuple(c["shape"]),
					np.dtype(c["dtype"]), slots=livefeed.DEFAULT_SLOTS, frameRate=float(hello.get("frame_rate") or 0),
					camera=slot, cameraName=name, description=desc)
				self.layout[slot] = layout
				made += 1
			if made:
				self.events("rings", unit=unit or None, cameras=len(cams), first=first, shape=list(cams[0]["shape"]),
					prefix=self.prefix)
		return None

	def Close(self):
		with self.lock:
			for w in self.writers.values():
				try:
					w.Close()
				except Exception:
					pass
			self.writers = {}
			self.layout = {}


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
	"""One connection to a rig or unit: its socket, a lock for sending, and what it has seen."""

	def __init__(self, sock):
		self.sock = sock
		self.lock = threading.Lock()
		self.alive = True
		self.hello = False # the rig side said who it is (through ssh, a connection is made with no rig side)
		self.sentDesc = None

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


class Clock:
	"""A unit's clock against this computer's (luc3d_feeds.clock.HostNs): from each PONG, the offset (unit - here)
	at the middle of its round trip. The offset used is that of the shortest round trip among the last ones: its
	middle is least off, a reply that waited in no queue. None until the first PONG."""

	def __init__(self, keep=40):
		self.samples = collections.deque(maxlen=keep)
		self.offset = None
		self.rtt = None
		self.history = [] # (here ns, offset ns, rtt ns), for the summary

	def Pong(self, sent, theirs, back):
		rtt = back - sent
		if rtt < 0:
			return
		self.samples.append((rtt, theirs - (sent + back) // 2))
		self.rtt, self.offset = min(self.samples)
		if len(self.history) < 100000:
			self.history.append((back, self.offset, rtt))


class Unit:
	"""A rig or camera unit: how it is reached, its cameras' slots, its connection and clock."""

	def __init__(self, index, target, first, count, rebase):
		self.index, self.target, self.first, self.count = index, target, first, count
		self.rebase = rebase # put its host times on this computer's clock (units), or pass them through (one rig)
		self.name = target
		self.link = None
		self.session = None
		self.clock = Clock()
		self.ended = False # its recording ended
		self.refused = False # its last connection was refused (its cameras don't fit): try again, not at once
		self.received = {} # its set number -> (receive ns, rings ns), for the rows
		self.c = dict(connections=0, sets=0, sets_before_clock=0, frames_without_picture=0, stamps_checked=0,
			stamps_wrong=0, rows_sent=0, rows_unsent=0)
		self.decodeMs = []

	def Kind(self):
		if self.target.startswith("ssh:"):
			return "ssh", self.target[4:]
		if self.target.startswith("tcp:"):
			return "tcp", self.target[4:]
		raise SystemExit("--unit {!r}: ssh:user@host or tcp:host:port".format(self.target))


def Units(a):
	"""The --unit list (TARGET or TARGET#cameras, in camera order), or one rig (--ssh / --connect)."""
	if not a.unit:
		target = "ssh:" + a.ssh if a.ssh else "tcp:" + a.connect
		return [Unit(0, target, 0, a.cameras, rebase=False)]
	parsed = []
	for t in a.unit:
		target, _, n = t.partition("#")
		parsed.append((target, int(n) if n else None))
	given = sum(n for _, n in parsed if n)
	unknown = [t for t, n in parsed if not n]
	if unknown:
		left = a.cameras - given
		if left <= 0 or left % len(unknown):
			raise SystemExit("--cameras {} doesn't share among the units: give each one's cameras (--unit "
				"ssh:user@host#2)".format(a.cameras))
		per = left // len(unknown)
		parsed = [(t, n or per) for t, n in parsed]
	if sum(n for _, n in parsed) != a.cameras:
		raise SystemExit("the units' cameras ({}) aren't --cameras {}".format(sum(n for _, n in parsed), a.cameras))
	units, first = [], 0
	for i, (t, n) in enumerate(parsed):
		units.append(Unit(i, t, first, n, rebase=True))
		first += n
	return units


class Gpu:
	def __init__(self, args):
		self.args = args
		os.makedirs(args.out, exist_ok=True)
		self.events = stats.Events(os.path.join(args.out, "gpu-events.jsonl"))
		self.sets = stats.Csv(os.path.join(args.out, "gpu-sets.csv"), ["set", "unit", "cameras", "bytes", "recv_ns",
			"rings_ns", "decode_ms", "sent_ns_rig", "offset_ms"])
		self.rings = Rings(args.prefix, self.events)
		self.units = Units(args)
		self.until = Until(args.until)
		self.counts = dict(sets=0, rows=0, connections=0, rows_unsent=0)
		self.live = None
		self.decodeMs = []
		self.stop = threading.Event()

	def Links(self):
		return [(u, u.link) for u in self.units if u.link is not None and u.link.alive and u.link.hello]

	# Results: campy-live's rows back to the rig, or to every unit
	def Forward(self):
		results, last = None, 0
		while not self.stop.is_set():
			if results is None:
				try:
					results = liveresults.Results(liveresults.RingName(self.args.prefix))
					last = results.Latest()
					self.events("results ring", rows=last)
				except (FileNotFoundError, ValueError):
					time.sleep(0.05)
					continue
			links = self.Links()
			for u, link in links:
				if link.sentDesc is not results:
					try:
						link.Send(b"DESC", strictjson.dumps(results.description).encode("utf-8"))
						link.sentDesc = results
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
				own = row["cam_frame"] if "cam_frame" in row.dtype.names else None
				self.counts["rows"] += 1
				if not links:
					self.counts["rows_unsent"] += 1
				rowBytes = row.tobytes()
				for u, link in links:
					offset = u.clock.offset if u.rebase and u.clock.offset is not None else 0
					# A unit numbers its own sets (its first camera's frame numbers): the row's set by its number
					f = int(own[u.first]) if u.rebase and own is not None else frame
					recv, rings = u.received.get(f, (0, 0))
					try:
						link.Send(b"ROW ", [wire.ROW_HEAD.pack(n, f, recv, rings, seen, offset), rowBytes])
						u.c["rows_sent"] += 1
					except OSError:
						u.c["rows_unsent"] += 1
			last = latest

	def Pinger(self, unit, link):
		"""A unit's clock: 20 pings a second for the first 2 s of a connection, then 2 a second (clocks drift)."""
		t0 = time.monotonic()
		while link.alive and not self.stop.is_set():
			try:
				link.Send(b"PING", wire.PING.pack(clock.HostNs(), 0))
			except OSError:
				return
			time.sleep(0.05 if time.monotonic() - t0 < 2 else 0.5)

	# Sets: from a rig or unit into the rings
	def Serve(self, unit, link):
		a = self.args
		kind, body = wire.Recv(link.sock)
		if kind != b"HELO":
			raise ValueError("the rig began with {}".format(kind))
		hello = strictjson.loads(bytes(body).decode("utf-8"))
		link.hello = True
		unit.name = hello.get("unit") or hello.get("rig") or unit.target
		if len(hello["cameras"]) != unit.count:
			why = "{} has {} cameras, campy-live here takes {} from it".format(unit.name, len(hello["cameras"]),
				unit.count)
			self.events("refused", quiet=unit.refused, reason=why)
			link.Send(b"BYE ", strictjson.dumps({"reason": "cameras", "why": why}).encode())
			unit.refused = True
			return
		why = self.rings.Make(hello, unit.first, unit.name)
		if why:
			self.events("refused", quiet=unit.refused, unit=unit.name, reason=why)
			link.Send(b"BYE ", strictjson.dumps({"reason": "cameras", "why": why}).encode())
			unit.refused = True
			return
		unit.ended = unit.refused = False
		unit.received = {}
		decoder = codec.Decoder(threads=a.decode_threads, stream_threads=a.stream_decode_threads)
		unit.clock = Clock()
		unit.link = link
		if unit.rebase:
			threading.Thread(target=self.Pinger, args=(unit, link), daemon=True).start()
		self.events("rig" if not unit.rebase else "unit", host=hello.get("rig"), unit=unit.name,
			codec=hello.get("codec"), encoding=hello.get("encoding"), cameras=len(hello["cameras"]), first=unit.first,
			ready=self.live.Ready())
		shapes = [(tuple(c["shape"]), np.dtype(c["dtype"])) for c in hello["cameras"]]
		writers = [self.rings.writers[unit.first + i] for i in range(unit.count)]
		while not self.stop.is_set():
			kind, body = wire.Recv(link.sock)
			t_recv = Now()
			if kind == b"SET ":
				n, sent, cams = wire.UnpackSet(body)
				offset = unit.clock.offset if unit.rebase else 0
				# Decoded even before the clock is known: a stream's decoder must see every packet
				items = [(c[3], c[4], shapes[i][0], shapes[i][1], i) for i, c in enumerate(cams)]
				imgs = decoder.Decode(items)
				t_dec = Now()
				if offset is None:
					# No clock yet (its first PONG is on its way): its frames' times can't be paired with the others'
					unit.c["sets_before_clock"] += 1
					continue
				for i, (img, c) in enumerate(zip(imgs, cams)):
					if img is None:
						unit.c["frames_without_picture"] += 1
						continue
					if a.check_stamps:
						got = stream.ReadStamp(img)
						unit.c["stamps_checked"] += 1
						if got != c[0]:
							unit.c["stamps_wrong"] += 1
							self.events("stamp", quiet=unit.c["stamps_wrong"] > 20, unit=unit.name, camera=unit.first + i,
								frame=c[0], stamped=got)
					writers[i].Write(img, c[0], c[1] - offset, c[2])
				t_rings = Now()
				unit.received[n] = (t_recv, t_rings)
				if len(unit.received) > 4096:
					for k in sorted(unit.received)[:2048]:
						del unit.received[k]
				link.Send(b"ACK ", wire.ACK.pack(n, t_recv, t_rings))
				unit.c["sets"] += 1
				self.counts["sets"] += 1
				ms = (t_dec - t_recv) / 1e6
				self.decodeMs.append(ms)
				unit.decodeMs.append(ms)
				self.sets.Write(set=n, unit=unit.index, cameras=len(cams), bytes=len(body), recv_ns=t_recv,
					rings_ns=t_rings, decode_ms=round(ms, 3), sent_ns_rig=sent,
					offset_ms=round(offset / 1e6, 3) if unit.rebase else None)
			elif kind == b"PING":
				link.Send(b"PONG", wire.PING.pack(wire.PING.unpack(bytes(body))[0], clock.HostNs()))
			elif kind == b"PONG":
				sent, theirs = wire.PING.unpack(bytes(body))
				if unit.rebase and theirs:
					unit.clock.Pong(sent, theirs, clock.HostNs())
			elif kind == b"BYE ":
				why = strictjson.loads(bytes(body).decode("utf-8") or "{}")
				self.events("rig says bye", unit=unit.name, **why)
				if why.get("reason") == "recording ended":
					unit.ended = True
				return
			else:
				raise ValueError("unknown message {}".format(kind))

	def Connect(self, unit):
		a = self.args
		kind, where = unit.Kind()
		if kind == "ssh":
			extra = [x for o in a.ssh_option for x in o.split(None, 1)]
			log = os.path.join(a.out, "ssh.log" if len(self.units) == 1 else "ssh-{}.log".format(unit.index))
			unit.session = tunnel.Session(where, a.key, log=log, extra=extra)
			return wire.Tune(unit.session.sock)
		host, port = where.rsplit(":", 1)
		sock = socket.create_connection((host, int(port)), timeout=5)
		sock.settimeout(None)
		return wire.Tune(sock)

	def EndSession(self, unit):
		"""Ends a unit's ssh, and says what it said last (why it ended)."""
		s, unit.session = unit.session, None
		if s is None:
			return ""
		s.Close()
		return s.Why()

	def Keep(self, unit):
		"""One unit's connection, made again whenever it drops, until --until, its recording's end or the end."""
		a = self.args
		wait = 0.5
		while time.time() < self.until and self.live.Alive() and not self.stop.is_set():
			try:
				link = Link(self.Connect(unit))
			except OSError as e:
				self.events("no rig", quiet=wait < 30, unit=unit.target, error=str(e)[:200])
				time.sleep(min(wait, max(0, self.until - time.time())))
				wait = min(wait * 2, 4)
				continue
			unit.c["connections"] += 1
			self.counts["connections"] += 1
			self.events("connected", quiet=wait > 1, unit=unit.target, n=unit.c["connections"])
			try:
				self.Serve(unit, link)
			except (wire.Closed, OSError, ValueError) as e:
				self.events("disconnected", quiet=not link.hello and wait > 1, unit=unit.name,
					error="{}: {}".format(type(e).__name__, e)[:200])
			finally:
				unit.link = None
				link.Close()
				why = self.EndSession(unit)
				if why and not link.hello:
					self.events("ssh", quiet=wait > 1, unit=unit.target, said=why)
			if link.hello and not unit.refused:
				wait = 0.5
			else:
				# ssh connects even with no rig side running (the relay then ends), and a refused unit says the same
				# again: try again, not at once
				time.sleep(min(wait, max(0, self.until - time.time())))
				wait = min(wait * 2, 4)
			if unit.ended and not a.serve_again:
				return

	def Run(self):
		a = self.args
		self.events("start", host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"),
			units=[u.target for u in self.units] if a.unit else None,
			until=datetime.fromtimestamp(self.until).isoformat(timespec="seconds") if self.until < float("inf") else None)
		self.live = Live(a, a.out, self.events)
		threading.Thread(target=self.Forward, daemon=True).start()
		keepers = [threading.Thread(target=self.Keep, args=(u,), daemon=True) for u in self.units]
		for t in keepers:
			t.start()
		try:
			while any(t.is_alive() for t in keepers) and time.time() < self.until and self.live.Alive():
				time.sleep(0.2)
		finally:
			self.stop.set()
			for u in self.units:
				if u.link is not None:
					try:
						u.link.Send(b"BYE ", strictjson.dumps({"reason": "gpu job ends"}).encode())
					except OSError:
						pass
			self.rings.Close() # campy-live sees its feed end, and ends with its summary
			self.live.Stop()
			for u in self.units:
				self.EndSession(u)
			self.sets.Close()
			summary = dict(counts=self.counts, decode_ms=stats.Percentiles(self.decodeMs),
				host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"))
			if a.unit:
				summary["units"] = [dict(target=u.target, name=u.name, first=u.first, cameras=u.count, counts=u.c,
					decode_ms=stats.Percentiles(u.decodeMs),
					clock=dict(offset_ms=None if u.clock.offset is None else round(u.clock.offset / 1e6, 3),
						rtt_ms=None if u.clock.rtt is None else round(u.clock.rtt / 1e6, 3),
						offset_spread_ms=round((max(o for _, o, _ in u.clock.history) - min(o for _, o, _ in
							u.clock.history)) / 1e6, 3) if u.clock.history else None))
					for u in self.units]
			stats.WriteJson(os.path.join(a.out, "gpu-summary.json"), summary)
			self.events("end", **self.counts)
			self.events.Close()


def Parser():
	p = argparse.ArgumentParser(prog="luc3d-live-remote gpu", description="The GPU side of a remote campy-live "
		"(luc3d_live_remote/gpu.py). Arguments after -- go to campy-live.")
	p.add_argument("--connect", default="", help="host:port of one rig's rig side, reached directly")
	p.add_argument("--ssh", default="", help="user@rig: reach one rig's rig side through ssh, the rig running the "
		"relay as the key's forced command (tunnel.py)")
	p.add_argument("--unit", action="append", default=[], help="A camera unit, once each, in camera order: "
		"ssh:user@host or tcp:host:port, and #<its cameras> unless --cameras shares evenly (ssh:me@unit3#2)")
	p.add_argument("--key", default="", help="ssh: the private key (rigs and units accept it for the relay only)")
	p.add_argument("--ssh-option", action="append", default=[], help=argparse.SUPPRESS) # tests: "-p 2299", ...
	p.add_argument("--cameras", type=int, required=True, help="How many cameras in all (campy-live's --cameras)")
	p.add_argument("--prefix", default="", help="The rings' names here (default rt-<job id or pid>)")
	p.add_argument("--until", default="", help="End then: a time (18:00, 2026-12-06T18:00) or seconds from now; "
		"default: when the rig's (every unit's) recording ended")
	p.add_argument("--serve-again", action="store_true", help="After the recording ends, wait for the next one "
		"(until --until) with the same campy-live")
	p.add_argument("--out", default="", help="Folder for the logs (default ./remote-<date_time>)")
	p.add_argument("--decode-threads", type=int, default=8)
	p.add_argument("--stream-decode-threads", type=int, default=0, help="Streams: each decoder's slice threads "
		"(0: the decoder's choice)")
	p.add_argument("--check-stamps", action="store_true", help="Read each frame's number stamped in its corner "
		"(replay --stamp) after decoding, and count those that aren't its own")
	p.add_argument("--poll-ms", type=float, default=0.2, help="How often to look for campy-live's new rows")
	p.add_argument("--live-module", default="luc3d_live_pose.live", help=argparse.SUPPRESS) # tests: a stand-in
	p.add_argument("live_args", nargs=argparse.REMAINDER)
	return p


def Main(argv=None):
	args = Parser().parse_args(argv)
	if args.live_args and args.live_args[0] == "--":
		args.live_args = args.live_args[1:]
	if sum(map(bool, (args.ssh, args.connect, args.unit))) != 1:
		raise SystemExit("give --connect host:port, --ssh user@rig, or --unit (once a unit)")
	if not args.prefix:
		args.prefix = "rt-{}".format(os.environ.get("SLURM_JOB_ID") or os.getpid())
	if not args.out:
		args.out = "remote-" + datetime.now().strftime("%Y%m%d_%H%M%S")
	Gpu(args).Run()
