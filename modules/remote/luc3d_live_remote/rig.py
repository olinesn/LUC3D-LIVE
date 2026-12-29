"""
The rig side: runs on the rig's computer beside campy (and in the same login
session on Windows: shared memory is per session there).

It reads campy's camera rings (<feed>-0 ..), and for each newest set that
every camera has (one frame number on all of them, as campy-live pairs them)
it encodes the frames (JPEG by default) and sends them to the GPU side, which
runs campy-live there. Like campy-live, it never queues: a set that comes
while --in-flight sets are still on their way is skipped and counted, so the
rows are never further behind than the link allows.

Each row campy-live makes on the GPU comes back and goes into the results
ring <feed>-results here, with campy-live's own row layout and description:
campy-live-view, campy-rules, campy-box and the panel read it as if campy-live
ran on this computer.

Fallback (--fallback-results <ring>): a campy-live running here as well
(e.g. a lighter model on the rig's own GPU) writing to another results ring
(campy-live --name <feed>-local reads --rings <feed>-0,... and writes
<feed>-local-results). A frame whose remote row hasn't come by its deadline
(--deadline-ms after its last camera's frame) gets the fallback's row, so a
stall costs at most the deadline. With no connection, or no remote row on
time for --switch-ms, the fallback's rows go out as they come, and the remote
rows take over again after --recover-sets in a row on time. Without a
fallback, the remote rows are published whenever they come, and gaps are
logged. Both sources must make rows of one layout (the same campy-live
outputs: cameras, animals, nodes, 3D or not); rows of another are counted,
not published.

A camera unit (a small computer with a camera or two, several of them
feeding one GPU side: gpu.py --unit) runs this same program on its own
cameras, with a stream codec (--codec hevc): each camera one low-latency
video stream (stream.py), its encoders started with each connection, and
taking the next sets while earlier ones encode (--encode-depth), so an
encoder slower than a frame interval still keeps the rate. The
GPU side then gives each row's host times on its own clock and this unit's
offset from it, so a row is also timed from its set's last frame on any unit
(set_to_row_ms), not only from this unit's own.

Logs, in --out: rig-sets.csv (one line per set sent), rig-rows.csv (one line
per row received, published or not), rig-events.jsonl (connections, switches,
gaps) and rig-summary.json (latency percentiles, counts, gaps).
"""

import argparse, collections, json, os, socket, threading, time
from datetime import datetime

import numpy as np

from luc3d_feeds import clock, livefeed, liveresults, strictjson
from luc3d_live_remote import codec, stats, stream, wire

REMOTE, LOCAL = "remote", "local"
OFFSET_NS = 0 # tests: this process's clock as another computer's would be (--clock-offset-ms)


def Now():
	return clock.HostNs() + OFFSET_NS


def Have(row):
	"""How many cameras' frames a row was made from, and of how many (a camera left out of its set has host time 0)."""
	if "host_ns" not in row.dtype.names:
		return 1, 1
	return int(np.count_nonzero(row["host_ns"])), int(np.size(row["host_ns"]))


class Cameras:
	"""campy's rings, attached once they are there."""

	def __init__(self, names, say):
		self.names, self.say = names, say
		self.readers = None
		self.bufs = None

	def Attach(self, wait_s):
		t0 = time.monotonic()
		while True:
			try:
				readers = [livefeed.RingReader(n) for n in self.names]
				break
			except (FileNotFoundError, ValueError):
				if time.monotonic() - t0 > wait_s:
					raise SystemExit("no live feed {} after {} s".format(self.names[0], wait_s))
				time.sleep(0.05)
		self.readers = readers
		self.bufs = [np.empty(r.shape, r.dtype) for r in readers]
		self.say("feed: {} cameras, {}".format(len(readers), " ".join(r.cameraName for r in readers)))

	def Hello(self, codec, unit=""):
		r0 = self.readers[0]
		return {"rig": socket.gethostname(), "unit": unit or socket.gethostname(), "clock": clock.NAME,
			"encoding": codec.Describe(), "codec": codec.name, "quality": codec.quality,
			"frame_rate": float(r0.Info("frameRate") or 0), "contract": __import__("luc3d_feeds").CONTRACT_VERSION,
			"cameras": [{"name": r.cameraName, "ring": r.name, "shape": list(r.shape), "dtype": r.dtype.str}
				for r in self.readers]}

	def Newest(self):
		return min(r.Latest() for r in self.readers)

	def Ended(self):
		return all(r.Ended() for r in self.readers)

	def Read(self, n):
		"""[(frame, host, stamp)] and the frames of set n, or None if a ring no longer holds it whole."""
		meta = []
		for r, buf in zip(self.readers, self.bufs):
			f = r.Read(n, buf)
			if f is None:
				return None, None
			meta.append((f.frameNumber, f.hostTime + OFFSET_NS, f.timeStamp))
		return meta, self.bufs


class Rig:
	def __init__(self, args):
		self.args = args
		os.makedirs(args.out, exist_ok=True)
		self.events = stats.Events(os.path.join(args.out, "rig-events.jsonl"))
		self.setsLog = stats.Csv(os.path.join(args.out, "rig-sets.csv"), ["set", "last_host_ns", "read_ns",
			"encoded_ns", "sent_ns", "bytes", "ack_ns", "gpu_recv_ns", "gpu_rings_ns"])
		self.rowsLog = stats.Csv(os.path.join(args.out, "rig-rows.csv"), ["frame", "source", "arrived_ns",
			"last_host_ns", "frame_to_row_ms", "published", "published_ns", "on_time", "gpu_rings_to_row_ms",
			"gpu_recv_to_rings_ms", "set_to_row_ms", "cameras"])
		names = args.rings.split(",") if args.rings else [livefeed.RingName(args.feed, i) for i in range(args.cameras)]
		self.cams = Cameras(names, self.events.say)
		self.codec = codec.Codec(args.codec, args.quality, threads=args.encode_threads, say=self.events.say,
			stream_options=dict(encoder=args.encoder, ffmpeg=args.ffmpeg, gpu_make=args.gpu_make, gpu_id=args.gpu_id,
				vaapi_device=args.vaapi_device, keyint=args.keyint, gst_python=args.gst_python,
				gst_encoder=args.gst_encoder, gst_path=args.gst_path,
				gst_awake=stream.AwakeSide(args.encoder, args.gst_encoder, args.gst_awake)),
			awake_ended=self.AwakeEnded)
		self.encodingFor = None # the connection the stream encoders were started for
		self.encoding = collections.deque() # sets in the stream encoders, oldest first: (n, meta, last host ns, read ns,
		# put ns, link)
		self.link = None
		self.linkLock = threading.Lock()
		self.sendLock = threading.Lock()
		self.inFlightSent = {} # set number -> (last host ns, sent ns, read ns, encoded ns, bytes), until its ACK
		self.sent = {} # set number -> last host ns, for the rows
		self.publisher = None
		self.remoteRowType = None # the GPU side's rows, as its DESC says
		self.otherLayout = set() # sources whose rows aren't the published ring's layout (said once each)
		self.published = 0 # frame of the newest row published
		self.lastPublishNs = 0
		self.mode = REMOTE
		self.onTimeRun = 0
		self.lastOnTimeNs = 0
		self.frameNs = None
		self.stop = threading.Event()
		self.ending = False # the recording ended (or the rig side stops): no more switches
		self.c = dict(sets_sent=0, sets_skipped_busy=0, sets_skipped_unreadable=0, sets_no_link=0, rows_remote=0,
			rows_remote_late=0, rows_local=0, published_remote=0, published_local=0, published_local_at_deadline=0,
			rows_other_layout=0, connections=0, switches=0, encoder_failures=0, awake_ended=0)
		self.lat = {REMOTE: [], LOCAL: []}
		self.fullLat = [] # published rows made from every camera's own frame: a row without a unit's cameras is no answer
		self.firstSet = self.newestSet = 0 # the feed's sets before this began, and its newest: every frame there was
		self.longestPauseMs = 0.0
		self.setLat = [] # remote rows, from the set's last frame on any camera (units: through the GPU side's clock)
		self.parts = {"read_encode_ms": [], "send_ms": [], "ack_ms": [], "gpu_decode_ms": [], "gpu_live_ms": [],
			"return_ms": []}
		self.rtt = []
		self.gaps = []
		self.publishLock = threading.Lock()

	# Publishing: one results ring here, campy-live's layout
	def Publish(self, row, source, arrived, last_host, on_time):
		with self.publishLock:
			frame = int(row["frame"])
			if self.publisher is None or frame <= self.published:
				return False
			if row.dtype != self.publisher.rows_type:
				# One ring, one layout: its readers have it from the ring's description
				self.c["rows_other_layout"] += 1
				if source not in self.otherLayout:
					self.otherLayout.add(source)
					self.events("not published", source=source, why="its rows aren't the published ring's layout")
				return False
			gap = (arrived - self.lastPublishNs) / 1e6 if self.lastPublishNs else 0.0
			self.longestPauseMs = max(self.longestPauseMs, gap)
			if self.lastPublishNs and self.frameNs:
				if gap > self.args.gap_frames * self.frameNs / 1e6:
					self.gaps.append({"after_frame": self.published, "next_frame": frame, "ms": round(gap, 1),
						"source": source, "mode": self.mode, "connected": self.link is not None})
					self.events("gap", quiet=len(self.gaps) > 50, after_frame=self.published, next_frame=frame,
						ms=round(gap, 1), source=source)
			self.publisher.Write(row)
			self.published = frame
			self.lastPublishNs = arrived
			self.c["published_" + source] += 1
			self.lat[source].append((arrived - last_host) / 1e6)
			have, of = Have(row)
			if have == of:
				self.fullLat.append((arrived - last_host) / 1e6)
			return True

	def MakePublisher(self, description, source):
		"""The results ring, from the first description to come (the GPU side's or the fallback's). One of another
		layout doesn't replace it: its readers would lose the ring mid-recording. Its rows aren't published."""
		rowType = liveresults.RowType(description["row"])
		if source == REMOTE:
			self.remoteRowType = rowType
		with self.publishLock:
			if self.publisher is not None:
				if self.publisher.rows_type != rowType:
					self.events("layouts differ", source=source, published_bytes=self.publisher.rows_type.itemsize,
						its_bytes=rowType.itemsize)
				return
			d = {k: v for k, v in description.items() if k not in ("kind", "version", "row")}
			d["remote"] = {"gpu": True, "via": "luc3d-live-remote"}
			if self.args.calibration:
				d["calibration"] = self.args.calibration
			d["rings"] = self.cams.names
			self.publisher = liveresults.Publisher(self.args.results_name or liveresults.RingName(self.args.feed),
				rowType, say=self.events.say, **d)
			self.events("publishing", ring=self.publisher.name, row_bytes=rowType.itemsize, source=source)

	def Switch(self, mode, why):
		if mode != self.mode:
			self.mode = mode
			self.c["switches"] += 1
			self.events("switch", to=mode, why=why, published_frame=self.published)

	# The GPU side's messages
	def Receive(self, link):
		try:
			while link.alive and not self.stop.is_set():
				kind, body = wire.Recv(link.sock)
				now = Now()
				if kind == b"ROW ":
					rowN, frame, gpuRecv, gpuRings, gpuSeen, unitMinusGpu = wire.ROW_HEAD.unpack_from(body, 0)
					if self.remoteRowType is None:
						continue
					row = np.frombuffer(bytearray(body[wire.ROW_HEAD.size:]), self.remoteRowType)[0]
					if unitMinusGpu:
						# A unit's row: its host times are on the GPU side's clock; on this one's, for its readers here
						# (0: none, a camera left out of the set)
						for f in ("host_ns", "read_ns", "done_ns", "pose3d_ns"):
							if f in row.dtype.names:
								v = np.asarray(row[f])
								row[f] = np.where(v != 0, v + unitMinusGpu, 0)
					# The set's last frame on any camera
					setLast = int(np.max(row["host_ns"])) if "host_ns" in row.dtype.names else None
					last = self.sent.get(frame)
					if last is None:
						last = setLast
					ms = (now - last) / 1e6
					onTime = ms <= self.args.deadline_ms
					self.c["rows_remote"] += 1
					if not onTime:
						self.c["rows_remote_late"] += 1
					if onTime:
						self.onTimeRun += 1
						self.lastOnTimeNs = now
					else:
						self.onTimeRun = 0
					if self.mode == LOCAL and self.onTimeRun >= self.args.recover_sets:
						self.Switch(REMOTE, "{} remote rows in a row on time".format(self.onTimeRun))
					published = False
					if self.mode == REMOTE or not self.args.fallback_results:
						published = self.Publish(row, REMOTE, now, last, onTime)
					setMs = None if setLast is None else (now - setLast) / 1e6
					if setMs is not None:
						self.setLat.append(setMs)
					liveMs = (gpuSeen - gpuRings) / 1e6 if gpuRings else None
					if gpuRings:
						self.parts["gpu_live_ms"].append(liveMs)
					self.rowsLog.Write(frame=frame, source=REMOTE, arrived_ns=now, last_host_ns=last,
						frame_to_row_ms=round(ms, 3), published=int(published), published_ns=now if published else None,
						on_time=int(onTime),
						gpu_rings_to_row_ms=None if liveMs is None else round(liveMs, 3),
						gpu_recv_to_rings_ms=round((gpuRings - gpuRecv) / 1e6, 3) if gpuRings else None,
						set_to_row_ms=None if setMs is None else round(setMs, 3), cameras=Have(row)[0])
				elif kind == b"ACK ":
					n, gpuRecv, gpuRings = wire.ACK.unpack(bytes(body))
					sent = self.inFlightSent.pop(n, None)
					if sent is not None:
						self.parts["ack_ms"].append((now - sent[1]) / 1e6)
						self.parts["gpu_decode_ms"].append((gpuRings - gpuRecv) / 1e6)
						self.setsLog.Write(set=n, last_host_ns=sent[0], read_ns=sent[2], encoded_ns=sent[3],
							sent_ns=sent[1], bytes=sent[4], ack_ns=now, gpu_recv_ns=gpuRecv, gpu_rings_ns=gpuRings)
				elif kind == b"DESC":
					self.MakePublisher(strictjson.loads(bytes(body).decode("utf-8")), REMOTE)
				elif kind == b"PING":
					# The sender's time echoed, and this side's: the GPU side learns this clock's offset from it
					self.SendOn(link, b"PONG", wire.PING.pack(wire.PING.unpack(bytes(body))[0], Now()))
				elif kind == b"PONG":
					t, = wire.PING.unpack(bytes(body))[:1]
					self.rtt.append((now - t) / 1e6)
				elif kind == b"BYE ":
					why = strictjson.loads(bytes(body).decode("utf-8") or "{}")
					self.events("gpu says bye", **why)
					break
		except (wire.Closed, OSError, ValueError) as e:
			if link.alive:
				self.events("disconnected", error="{}: {}".format(type(e).__name__, e)[:200])
		finally:
			self.Drop(link)

	def SendOn(self, link, kind, body):
		with link.lock:
			wire.Send(link.sock, kind, body)

	def Drop(self, link):
		with self.linkLock:
			link.alive = False
			try:
				link.sock.close()
			except OSError:
				pass
			if self.link is link:
				self.link = None
				self.inFlightSent = {}
				self.onTimeRun = 0 # a new connection earns its way back from zero
				if self.args.fallback_results and not self.ending:
					self.Switch(LOCAL, "no connection")

	# Connections from the GPU side (through ssh and the relay, or straight)
	def Accept(self):
		host, port = self.args.listen.rsplit(":", 1)
		srv = socket.socket()
		srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
		srv.bind((host, int(port)))
		srv.listen(4)
		srv.settimeout(0.5)
		self.events("listening", address=self.args.listen)
		while not self.stop.is_set():
			try:
				sock, addr = srv.accept()
			except socket.timeout:
				continue
			wire.Tune(sock)
			link = _Link(sock)
			try:
				hello = self.cams.Hello(self.codec, self.args.unit_name)
				wire.SendJson(sock, b"HELO", hello)
			except OSError:
				sock.close()
				continue
			with self.linkLock:
				old, self.link = self.link, link
				self.inFlightSent = {}
				# A new connection earns its way back from zero, however quickly it came after the last one
				# dropped (it can come before the old one's end is noticed)
				self.onTimeRun = 0
				if self.args.fallback_results and not self.ending:
					self.Switch(LOCAL, "new connection")
			if old is not None:
				self.events("replaced an older connection")
				old.alive = False
				try:
					old.sock.close()
				except OSError:
					pass
			self.c["connections"] += 1
			self.events("connected", peer="{}:{}".format(*addr[:2]), n=self.c["connections"])
			threading.Thread(target=self.Receive, args=(link,), daemon=True).start()
		srv.close()

	def Pinger(self):
		while not self.stop.is_set():
			link = self.link
			if link is not None and link.alive:
				try:
					self.SendOn(link, b"PING", wire.PING.pack(Now(), 0))
				except OSError:
					pass
			self.stop.wait(1.0)

	# The fallback: a campy-live on this computer, writing its own results ring
	def Fallback(self):
		"""The fallback's rows (a campy-live on this computer, --fallback-results). While the GPU side's rows come on
		time, each fallback row waits until its frame's deadline (--deadline-ms from its last camera's frame) and is
		published then only if no GPU side's row of that frame or a later one came first: a stall costs at most the
		deadline, not --switch-ms. Once no GPU side's row has come on time for --switch-ms, the fallback's rows go
		out as they come (LOCAL), until --recover-sets of the GPU side's rows in a row are on time again."""
		name = self.args.fallback_results
		deadline = int(self.args.deadline_ms * 1e6)
		results, last = None, 0
		held = collections.deque() # (row, last host ns, arrived ns): fallback rows waiting for their deadline
		while not self.stop.is_set():
			if results is None:
				try:
					results = liveresults.Results(name)
					last = results.Latest()
					self.events("fallback ring", ring=name)
					self.MakePublisher(results.description, LOCAL)
				except (FileNotFoundError, ValueError):
					time.sleep(0.1)
					continue
			now = Now()
			while held and (self.mode == LOCAL or now - held[0][1] >= deadline):
				row, lastHost, arrived = held.popleft()
				published = self.Publish(row, LOCAL, now, lastHost, True)
				if published and self.mode == REMOTE:
					self.c["published_local_at_deadline"] += 1
				self.LogLocal(row, lastHost, arrived, published, now)
			latest = results.Latest()
			if latest == last:
				if results.Ended():
					results.Close()
					results = None
				time.sleep(0.0005)
				continue
			# The remote rows are too late: switch over to this computer's
			if self.mode == REMOTE and self.lastOnTimeNs and (now - self.lastOnTimeNs) / 1e6 > self.args.switch_ms:
				self.Switch(LOCAL, "no remote row on time for {:.0f} ms".format((now - self.lastOnTimeNs) / 1e6))
			for n in range(max(last + 1, latest - results.slots + 1), latest + 1):
				row = results.Read(n)
				if row is None:
					continue
				lastHost = int(np.max(row["host_ns"]))
				self.c["rows_local"] += 1
				if self.mode == LOCAL:
					self.LogLocal(row, lastHost, now, self.Publish(row, LOCAL, now, lastHost, True), now)
				elif now - lastHost >= deadline:
					published = self.Publish(row, LOCAL, now, lastHost, True)
					if published:
						self.c["published_local_at_deadline"] += 1
					self.LogLocal(row, lastHost, now, published, now)
				else:
					held.append((row, lastHost, now))
					while len(held) > 64:
						r, h, a = held.popleft()
						self.LogLocal(r, h, a, False, None)
			last = latest
		for row, lastHost, arrived in held:
			self.LogLocal(row, lastHost, arrived, False, None)

	def LogLocal(self, row, lastHost, arrived, published, now):
		self.rowsLog.Write(frame=int(row["frame"]), source=LOCAL, arrived_ns=arrived, last_host_ns=lastHost,
			frame_to_row_ms=round((arrived - lastHost) / 1e6, 3), published=int(published),
			published_ns=now if published else None, on_time=1, cameras=Have(row)[0])

	# Sending sets
	def Send(self):
		a = self.args
		last = 0
		poll = a.poll_ms / 1000
		ended = False
		self.firstSet = self.newestSet = self.cams.Newest()
		while not self.stop.is_set():
			if self.encoding:
				self.Harvest()
			if a.seconds and self.c["sets_sent"] and time.monotonic() - self.t0 > a.seconds:
				self.Finish()
				break
			if self.cams.Ended():
				self.Finish()
				ended = True
				break
			n = self.newestSet = self.cams.Newest()
			if n <= last:
				time.sleep(poll)
				continue
			link = self.link
			if link is None or not link.alive:
				self.c["sets_no_link"] += n - last
				last = n
				if self.encodingFor is not None:
					self.codec.Reset() # nobody to send to: the next connection starts new streams
					self.encodingFor = None
					self.encoding.clear()
				time.sleep(poll)
				continue
			if self.codec.Stream() and self.encodingFor is not link:
				# A new connection: new encoders, so its first frame is a keyframe its new decoders can start from
				self.encoding.clear()
				t = time.monotonic()
				cmd = self.codec.Start([r.shape for r in self.cams.readers], self.frameRate,
					[r.cameraName for r in self.cams.readers])
				self.encodingFor = link
				self.events("encoders", cameras=len(self.cams.readers), codec=self.codec.name,
					quality=self.codec.quality, start_ms=round((time.monotonic() - t) * 1e3, 1), cmd=cmd[:600])
			if len(self.inFlightSent) >= a.in_flight:
				# Still sending: skip to the newest when there is room, never queue
				oldest = min(self.inFlightSent.values(), key=lambda v: v[1])
				if (Now() - oldest[1]) / 1e6 > a.ack_timeout_ms:
					self.inFlightSent = {}
					self.events("acks overdue, sending again", quiet=True)
				time.sleep(poll)
				continue
			if self.codec.Stream() and len(self.encoding) >= a.encode_depth:
				# The encoders still hold --encode-depth sets: the same, skip to the newest when there is room
				time.sleep(poll)
				continue
			if last and n > last + 1:
				self.c["sets_skipped_busy"] += n - last - 1
			last = n
			tRead = Now()
			meta, frames = self.cams.Read(n)
			if meta is None:
				self.c["sets_skipped_unreadable"] += 1
				continue
			lastHost = max(m[1] for m in meta)
			if self.codec.Stream():
				# Into the encoders, and sent once their packets are out (Harvest), while the next sets go in: an
				# encoder slower than a frame interval (a Jetson's, ~20 ms a 1280 x 1024 frame) still keeps the rate
				try:
					self.codec.Put(frames, [m[0] for m in meta])
				except RuntimeError as e:
					self.EncoderFailed(e)
					continue
				self.encoding.append((n, meta, lastHost, tRead, Now(), link))
				continue
			try:
				payloads = self.codec.Encode(frames, [m[0] for m in meta])
			except RuntimeError as e:
				self.EncoderFailed(e)
				continue
			self.Ship(link, n, meta, payloads, lastHost, tRead, Now())
		return ended

	def Harvest(self):
		"""Sends the sets whose packets are all out of the stream encoders, oldest first."""
		while self.encoding:
			n, meta, lastHost, tRead, tPut, link = self.encoding[0]
			if not link.alive:
				self.encoding.clear() # their connection is gone (the next one starts new encoders)
				return
			if not self.codec.Ready():
				if (Now() - tPut) / 1e6 > self.args.encode_timeout_ms:
					self.EncoderFailed(RuntimeError("no packets for set {} in {} ms".format(n,
						self.args.encode_timeout_ms)))
				return
			self.encoding.popleft()
			try:
				payloads = self.codec.Take([m[0] for m in meta], timeout=1)
			except RuntimeError as e:
				self.EncoderFailed(e)
				return
			self.Ship(link, n, meta, payloads, lastHost, tRead, Now())

	def Finish(self, wait_s=1.0):
		self.newestSet = self.cams.Newest()
		# The sets still in the encoders when the recording ends: sent once their packets are out
		t_end = time.monotonic() + wait_s
		while self.encoding and time.monotonic() < t_end:
			self.Harvest()
			time.sleep(self.args.poll_ms / 1000)

	def EncoderFailed(self, e):
		# A stream's encoder failed: new ones for the next set (their first frame a keyframe)
		self.c["encoder_failures"] += 1
		self.events("encoder failed", error=str(e)[:300])
		self.encodingFor = None
		self.encoding.clear()

	def AwakeEnded(self, why):
		# The cameras' streams go on, slower; the next connection starts another
		self.c["awake_ended"] += 1
		self.events("awake stream ended", error=why[:300])

	def Ship(self, link, n, meta, payloads, lastHost, tRead, tEnc):
		"""Sends a set's payloads."""
		cams = [(m[0], m[1], m[2], self.codec.code) for m in meta]
		try:
			sent = Now()
			self.inFlightSent[n] = (lastHost, sent, tRead, tEnc, sum(len(p) for p in payloads))
			self.sent[n] = lastHost
			with link.lock:
				wire.Send(link.sock, b"SET ", wire.PackSet(n, sent, cams, payloads))
			tSent = Now()
		except OSError as e:
			self.events("send failed", error=str(e)[:200])
			self.Drop(link)
			return
		self.c["sets_sent"] += 1
		self.parts["read_encode_ms"].append((tEnc - lastHost) / 1e6)
		self.parts["send_ms"].append((tSent - sent) / 1e6)
		if len(self.sent) > 4096:
			for k in sorted(self.sent)[:2048]:
				del self.sent[k]

	def Run(self):
		a = self.args
		self.cams.Attach(a.wait_sec)
		fr = float(self.cams.readers[0].Info("frameRate") or 0) or a.frame_rate
		self.frameRate = fr
		self.frameNs = 1e9 / fr if fr else None
		self.t0 = time.monotonic()
		if a.fallback_results:
			# Before any connection can come: one that came first found the mode still REMOTE and logged a needless
			# switch to LOCAL at frame 0 ("new connection")
			self.mode = LOCAL # until the GPU side shows it keeps up
		threading.Thread(target=self.Accept, daemon=True).start()
		threading.Thread(target=self.Pinger, daemon=True).start()
		if a.fallback_results:
			threading.Thread(target=self.Fallback, daemon=True).start()
		self.events("start", host=socket.gethostname(), cameras=len(self.cams.names), frame_rate=fr,
			codec=a.codec, quality=self.codec.quality, fallback=a.fallback_results or None)
		ended = False
		try:
			ended = self.Send()
		except KeyboardInterrupt:
			pass
		finally:
			time.sleep(a.drain_s) # the last rows
			self.ending = True
			link = self.link
			if link is not None:
				try:
					self.SendOn(link, b"BYE ", strictjson.dumps({"reason": "recording ended" if ended else "rig stops"}
						).encode())
				except OSError:
					pass
			self.stop.set()
			time.sleep(0.2)
			self.codec.Reset()
			if self.publisher is not None:
				self.publisher.Close()
			self.Summary()
			self.setsLog.Close()
			self.rowsLog.Close()
			self.events.Close()

	def Summary(self):
		s = dict(counts=self.c, codec=self.args.codec, quality=self.codec.quality, deadline_ms=self.args.deadline_ms,
			frame_to_row_ms={k: stats.Percentiles(v, (50, 90, 99, 99.9)) for k, v in self.lat.items()},
			set_to_row_ms=stats.Percentiles(self.setLat, (50, 90, 99, 99.9)), encoding=self.codec.Describe(),
			every_frame=self.EveryFrame(), parts_ms={k: stats.Percentiles(v) for k, v in self.parts.items()}, rtt_ms=stats.Percentiles(self.rtt),
			gaps=dict(n=len(self.gaps), total_ms=round(sum(g["ms"] for g in self.gaps), 1),
				longest_ms=max((g["ms"] for g in self.gaps), default=0), first=self.gaps[:20]),
			host=socket.gethostname(), ended=datetime.now().isoformat(timespec="seconds"))
		stats.WriteJson(os.path.join(self.args.out, "rig-summary.json"), s)
		self.events.say(json.dumps({"published": {k: s["frame_to_row_ms"][k] for k in s["frame_to_row_ms"]},
			"every_frame": s["every_frame"], "counts": self.c, "gaps": s["gaps"]["n"]}))

	def EveryFrame(self):
		"""The delays over every frame the cameras gave, not only those that came back: the percentiles above leave out
		each frame with no row. Here a frame with no row, or with one made without some camera's frame, is a miss, and a
		percentile that falls on a miss is null."""
		frames = self.newestSet - self.firstSet
		limit = self.args.deadline_ms
		within = sum(v <= limit for v in self.fullLat)
		return dict(frames=frames, no_connection=self.c["sets_no_link"], sets_sent=self.c["sets_sent"],
			rows=sum(len(v) for v in self.lat.values()), rows_all_cameras=len(self.fullLat), limit_ms=limit,
			within_limit=sum(x <= limit for v in self.lat.values() for x in v), within_limit_all_cameras=within,
			within_limit_all_cameras_percent=round(100 * within / frames, 2) if frames else None,
			frame_to_row_ms=stats.PercentilesOver(self.fullLat, frames),
			longest_pause_ms=round(self.longestPauseMs, 1))


class _Link:
	def __init__(self, sock):
		self.sock = sock
		self.lock = threading.Lock()
		self.alive = True


def Parser():
	p = argparse.ArgumentParser(prog="luc3d-live-remote rig", description="The rig side of a remote campy-live "
		"(luc3d_live_remote/rig.py).")
	p.add_argument("--feed", default=livefeed.DEFAULT_NAME, help="campy's liveFeedName")
	p.add_argument("--cameras", type=int, default=8)
	p.add_argument("--rings", default="", help="Or the camera rings' names, comma-separated")
	p.add_argument("--listen", default="127.0.0.1:47400", help="Where the GPU side connects: "
		"127.0.0.1 for the relay (through ssh), or, with a firewall opening, this computer's address")
	p.add_argument("--codec", default="jpeg", choices=sorted(wire.CODECS), help="jpeg (a picture a frame), hevc or "
		"h264 (a low-latency video stream a camera, for camera units: stream.py), or raw")
	p.add_argument("--quality", type=int, default=None, help="JPEG quality (default 90); for hevc/h264, campy's: CRF "
		"on the CPU, the quantizer on a GPU (default 26 / 23)")
	p.add_argument("--encoder", default="ffmpeg", choices=["ffmpeg", "gst"], help="Streams: ffmpeg with campy's "
		"encoder settings, or GStreamer (gst_encode.py: the Jetson's nvv4l2h265enc)")
	p.add_argument("--gpu-make", default="", help="Streams through ffmpeg: campy's gpuMake (vaapi, nvidia, intel, "
		"amd), or none for the CPU (libx265 / libx264)")
	p.add_argument("--gpu-id", type=int, default=0)
	p.add_argument("--vaapi-device", default="/dev/dri/renderD128")
	p.add_argument("--keyint", type=int, default=3600, help="Streams: a keyframe every this many frames (and at each "
		"connection). 3600, once a minute at 60 fps: keyframes once a second made the slowest 1 %% of the rows that "
		"came back ~9 ms later (p99 56-59 -> 47-49 ms on two units; frames with no row aren't in it). TCP delivers "
		"every packet in order, so a decoder needs none sooner; but a lost packet holds back all behind it until it "
		"is sent again")
	p.add_argument("--ffmpeg", default="", help="Streams: the ffmpeg (6.1 or newer; default the system's, else "
		"imageio-ffmpeg's)")
	p.add_argument("--gst-python", default="", help="--encoder gst: a Python with GStreamer's bindings "
		"(default /usr/bin/python3)")
	p.add_argument("--gst-encoder", default="", help="--encoder gst: the element (default nvv4l2h265enc)")
	p.add_argument("--gst-path", default="nv12", choices=list(stream.GST_PATHS), help="--encoder gst: nv12 (each gray "
		"frame as NV12 straight into the encoder: a Jetson AGX Orin's 2 cameras, a set in to its packets out 14.3 ms "
		"median) or campy (campy's own Jetson chain, as a recording encodes: the same stream, 20.2 ms)")
	p.add_argument("--gst-awake", type=int, default=None, metavar="SIDE", help="--encoder gst, on a Jetson: also encode "
		"blank pictures of SIDE x SIDE without a pause while connected, so the encoder's clock stays up "
		"(gst_awake.py). Default 256: a Jetson AGX Orin's 2 cameras' sets in 8.2 ms median, not 14.4, for ~1 W and ~0.6 "
		"of a CPU core more, also while they are recorded. 0: none")
	p.add_argument("--unit-name", default="", help="This unit's name in the GPU side's logs (default the host name)")
	p.add_argument("--clock-offset-ms", type=float, default=0, help=argparse.SUPPRESS) # tests: another computer's clock
	p.add_argument("--encode-threads", type=int, default=8)
	p.add_argument("--in-flight", type=int, default=2, help="Sets on their way at most; newer ones wait or are skipped")
	p.add_argument("--ack-timeout-ms", type=float, default=500)
	p.add_argument("--encode-depth", type=int, default=3, help="Stream codecs: sets in the encoders at once at most "
		"(an encoder slower than a frame interval still keeps the rate); newer ones wait or are skipped")
	p.add_argument("--encode-timeout-ms", type=float, default=5000, help="Stream codecs: an encoder with no packet "
		"for a set this long has failed (new ones for the next set)")
	p.add_argument("--deadline-ms", type=float, default=50, help="A remote row later than this after its set's "
		"last frame is late")
	p.add_argument("--switch-ms", type=float, default=100, help="With a fallback: switch to it after this long "
		"without a remote row on time")
	p.add_argument("--recover-sets", type=int, default=30, help="With a fallback: back to the remote rows after "
		"this many in a row on time")
	p.add_argument("--fallback-results", default="", help="A local campy-live's results ring, published while "
		"the remote one is down or late")
	p.add_argument("--results-name", default="", help="The results ring to publish (default <feed>-results)")
	p.add_argument("--calibration", default="", help="This computer's path of the calibration, for the "
		"published description")
	p.add_argument("--gap-frames", type=float, default=2.5, help="Log a gap when no row is published for this "
		"many frame intervals")
	p.add_argument("--frame-rate", type=float, default=60, help="If the feed doesn't say")
	p.add_argument("--poll-ms", type=float, default=0.5)
	p.add_argument("--wait-sec", type=float, default=float("inf"), help="How long to wait for the feed")
	p.add_argument("--seconds", type=float, default=0, help="Stop after this long (0: when the recording ends)")
	p.add_argument("--drain-s", type=float, default=0.5)
	p.add_argument("--out", default="", help="Folder for the logs (default ./rig-remote-<date_time>)")
	return p


def Main(argv=None):
	parser = Parser()
	args = parser.parse_args(argv)
	if args.gst_awake:
		if args.encoder != "gst" or args.codec not in ("hevc", "h264") or \
				args.gst_encoder and not args.gst_encoder.startswith("nvv4l2"):
			parser.error("--gst-awake is for a Jetson's own encoder: --codec hevc or h264 with --encoder gst")
		try:
			stream.AwakeCommand(args.gst_awake)
		except ValueError as e:
			parser.error("--gst-awake: {}".format(e))
	if not args.out:
		args.out = "rig-remote-" + datetime.now().strftime("%Y%m%d_%H%M%S")
	global OFFSET_NS
	OFFSET_NS = int(args.clock_offset_ms * 1e6)
	Rig(args).Run()
