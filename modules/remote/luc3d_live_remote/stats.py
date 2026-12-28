"""Small helpers shared by both sides: percentiles, a CSV log, a JSON event log."""

import json, math, os, threading, time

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


class Csv:
	"""One line per row, flushed every second (np.loadtxt / pandas read it while it grows)."""

	def __init__(self, path, columns):
		self.columns = list(columns)
		self.f = open(path, "w", buffering=1 << 16)
		self.f.write(",".join(self.columns) + "\n")
		self.lock = threading.Lock()
		self.flushed = time.monotonic()

	def Write(self, **values):
		line = ",".join("" if values.get(c) is None else str(values[c]) for c in self.columns) + "\n"
		with self.lock:
			self.f.write(line)
			now = time.monotonic()
			if now - self.flushed > 1.0:
				self.f.flush()
				self.flushed = now

	def Close(self):
		with self.lock:
			self.f.close()


class Events:
	"""What happened, when: connections, disconnections, fallbacks, gaps. JSON lines, flushed at once."""

	def __init__(self, path, say=print):
		self.f = open(path, "a", buffering=1)
		self.say = say
		self.lock = threading.Lock()
		self.items = []

	def __call__(self, kind, quiet=False, **fields):
		item = dict(t=time.strftime("%Y-%m-%dT%H:%M:%S"), unix=round(time.time(), 3), kind=kind, **fields)
		with self.lock:
			self.items.append(item)
			self.f.write(strictjson.dumps(item) + "\n")
		if not quiet:
			self.say("{} {}{}".format(item["t"][11:], kind, "".join(" {}={}".format(k, v) for k, v in fields.items())))

	def Close(self):
		with self.lock:
			self.f.close()


def WriteJson(path, obj):
	tmp = path + ".tmp"
	with open(tmp, "w") as f:
		f.write(strictjson.dumps(obj, indent=1))
	os.replace(tmp, path)
