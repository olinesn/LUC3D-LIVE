"""Small helpers shared by both sides: percentiles, a CSV log, a JSON event log."""

import atexit, math, os, sys, threading, time

from luc3d_feeds import strictjson


def Percentiles(values, qs=(50, 90, 99)):
	v = sorted(x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x)))
	if not v:
		return {"n": 0}
	out = {"n": len(v)}
	for q in qs:
		out["p{}".format(q)] = round(v[min(len(v) - 1, int(math.ceil(q / 100 * len(v))) - 1)], 3)
	out["max"] = round(v[-1], 3)
	out["min"] = round(v[0], 3)
	return out


def PercentilesOver(values, total, qs=(50, 90, 99)):
	"""Percentiles of total things of which only len(values) have a value: the rest are later than any, so a percentile
	that falls among them is None."""
	v = sorted(values)
	out = {"n": total, "missing": max(0, total - len(v))}
	for q in qs:
		k = max(1, int(math.ceil(q / 100 * total))) - 1
		out["p{}".format(q)] = round(v[k], 3) if total and k < len(v) else None
	return out


class Log:
	"""A text file written by a thread of its own: Put only queues a line, so a slow disk never holds up the thread that
	logs (the one that brings the live rows back, say). While the disk is stuck, the lines wait in memory. Lines get to
	the file together, at most every every_s. Close writes what is left, and runs by itself when Python exits before
	anyone called it (an exception, a Ctrl-C)."""

	def __init__(self, path, mode, every_s):
		self.path, self.every_s = path, every_s
		self.f = open(path, mode, buffering=1 << 16)
		self.lines = [] # (line, what to say once it is written or None), not yet taken by the thread
		self.cond = threading.Condition() # never held while writing
		self.closing = False
		self.failed = False
		self.thread = threading.Thread(target=self._Run, name="log " + os.path.basename(path), daemon=True)
		self.thread.start()
		atexit.register(self.Close)

	def Put(self, line, said=None):
		with self.cond:
			if self.closing:
				raise ValueError("{} is closed".format(self.path))
			self.lines.append((line, said))
			if len(self.lines) == 1:
				self.cond.notify()

	def _Run(self):
		due = 0.0
		closing = False
		while not closing:
			with self.cond:
				while not self.closing and not (self.lines and time.monotonic() >= due):
					self.cond.wait(max(0.0, due - time.monotonic()) if self.lines else None)
				lines, self.lines, closing = self.lines, [], self.closing
			self._Try(self._Write, lines)
			due = time.monotonic() + self.every_s
			for _, said in lines:
				if said is not None:
					try:
						self.say(said)
					except (OSError, ValueError): # no console any more: the file has it
						pass
		self._Try(self.f.close)

	def _Write(self, lines):
		self.f.write("".join(line for line, _ in lines))
		self.f.flush()

	def _Try(self, do, *args):
		"""A disk that fails (full, gone) costs lines of the log, said once, not the live rows."""
		try:
			do(*args)
		except (OSError, ValueError) as e:
			if not self.failed:
				self.failed = True
				try:
					print("{}: lines are missing from it: {}".format(self.path, e), file=sys.stderr, flush=True)
				except (OSError, ValueError):
					pass

	def Close(self):
		with self.cond:
			self.closing = True
			self.cond.notify()
		self.thread.join()
		atexit.unregister(self.Close)


class Csv(Log):
	"""One line per row, in the file within about a second (np.loadtxt / pandas read it while it grows)."""

	def __init__(self, path, columns):
		self.columns = list(columns)
		super().__init__(path, "w", every_s=1.0)
		self.Put(",".join(self.columns) + "\n")

	def Write(self, **values):
		self.Put(",".join("" if values.get(c) is None else str(values[c]) for c in self.columns) + "\n")


class Events(Log):
	"""What happened, when: connections, disconnections, fallbacks, gaps. JSON lines, written at once, and said."""

	def __init__(self, path, say=print):
		self.say = say
		self.lock = threading.Lock()
		self.items = []
		super().__init__(path, "a", every_s=0.0)

	def __call__(self, kind, quiet=False, **fields):
		item = dict(t=time.strftime("%Y-%m-%dT%H:%M:%S"), unix=round(time.time(), 3), kind=kind, **fields)
		said = None if quiet else "{} {}{}".format(item["t"][11:], kind, "".join(" {}={}".format(k, v) for k, v in
			fields.items()))
		with self.lock: # the file's order is items'
			self.items.append(item)
			self.Put(strictjson.dumps(item) + "\n", said)


def WriteJson(path, obj):
	tmp = path + ".tmp"
	with open(tmp, "w") as f:
		f.write(strictjson.dumps(obj, indent=1))
	os.replace(tmp, path)
