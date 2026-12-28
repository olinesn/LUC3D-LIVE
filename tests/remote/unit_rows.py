"""
Counts a finished run of a rig or camera unit again from its logs (rig.py --out), over every frame its cameras gave: a
frame with no row, or a row made without some camera, is a miss. With the GPU side's folder (gpu.py --out) it also
splits each set's acknowledgement into the way there, the decoding and the way back, and lists the slow ones.

  python tests/remote/unit_rows.py <rig folder> [--gpu <gpu folder> --unit 0] [--limit 50] [--frames 3600]

--frames: how many frames the cameras gave; by default what rig-summary.json says (every_frame, newer logs only).
Logs from before rig-rows.csv had its cameras column: the rows made from every camera are read from the GPU side's
campy-live.npy, by frame number, so only for units that number their frames alike.
"""

import argparse, csv, json, os

from luc3d_live_remote import stats


def Table(path):
	with open(path) as f:
		return list(csv.DictReader(f))


def Whole(rows, gpu):
	"""Which rows were made from every camera's frame."""
	if rows and rows[0].get("cameras"):
		most = max(int(r["cameras"]) for r in rows)
		return [int(r["cameras"]) == most for r in rows]
	path = os.path.join(gpu, "campy-live.npy") if gpu else ""
	if not os.path.exists(path):
		raise SystemExit("rig-rows.csv has no cameras column: give --gpu, a folder with campy-live.npy")
	import numpy as np
	live = np.load(path)
	whole = dict(zip(live["frame"].tolist(), (live["cam_frame"] == live["frame"][:, None]).all(1).tolist()))
	return [whole.get(int(r["frame"]), False) for r in rows]


def Acks(sets, gpu, unit):
	"""Each acknowledged set's parts, ms: the wait before it was sent, there, decoding, back, and the whole ack."""
	offsets = {}
	if gpu:
		offsets = {int(r["set"]): float(r["offset_ms"] or 0) * 1e6 for r in Table(os.path.join(gpu, "gpu-sets.csv"))
			if int(r["unit"]) == unit}
	out = []
	for s in sets:
		n, host, sent, ack, recv, rings = (int(s[k]) for k in ("set", "last_host_ns", "sent_ns", "ack_ns", "gpu_recv_ns",
			"gpu_rings_ns"))
		o = offsets.get(n)
		out.append(dict(set=n, before=round((sent - host) / 1e6, 3), decode=round((rings - recv) / 1e6, 3),
			there=None if o is None else round((recv + o - sent) / 1e6, 3),
			back=None if o is None else round((ack - rings - o) / 1e6, 3), ack=round((ack - sent) / 1e6, 3)))
	return out


def Summary(folder, limit=50.0, frames=None, gpu="", unit=0, slow_ms=100.0):
	path = os.path.join(folder, "rig-summary.json")
	s = json.load(open(path)) if os.path.exists(path) else {}
	if frames is None:
		if "every_frame" not in s:
			raise SystemExit("{} doesn't say how many frames there were: give --frames".format(path))
		frames = s["every_frame"]["frames"]
	rows = [r for r in Table(os.path.join(folder, "rig-rows.csv")) if r["published"] == "1"]
	ms = [(int(r["published_ns"]) - int(r["last_host_ns"])) / 1e6 for r in rows]
	full = [m for m, w in zip(ms, Whole(rows, gpu)) if w]
	at = sorted(int(r["published_ns"]) for r in rows)
	acks = Acks([x for x in Table(os.path.join(folder, "rig-sets.csv")) if x["ack_ns"] and x["sent_ns"]], gpu, unit)
	within = sum(m <= limit for m in full)
	return dict(frames=frames, sets_sent=s.get("counts", {}).get("sets_sent", len(acks)), rows=len(rows),
		rows_all_cameras=len(full), limit_ms=limit, within_limit=sum(m <= limit for m in ms),
		within_limit_all_cameras=within,
		within_limit_all_cameras_percent=round(100 * within / frames, 2) if frames else None,
		frame_to_row_ms=stats.PercentilesOver(full, frames),
		longest_pause_ms=round(max((b - a for a, b in zip(at, at[1:])), default=0) / 1e6, 1),
		of_rows_that_came_ms=stats.Percentiles(ms),
		parts_ms={k: stats.Percentiles([a[k] for a in acks]) for k in ("before", "there", "decode", "back", "ack")},
		slow_acks=[a for a in acks if a["ack"] > slow_ms])


def Main():
	p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
	p.add_argument("folder")
	p.add_argument("--gpu", default="")
	p.add_argument("--unit", type=int, default=0, help="Which of the GPU side's units this folder is")
	p.add_argument("--limit", type=float, default=50)
	p.add_argument("--frames", type=int, default=None)
	a = p.parse_args()
	print(json.dumps(Summary(a.folder, a.limit, a.frames, a.gpu, a.unit), indent=1))


if __name__ == "__main__":
	Main()
