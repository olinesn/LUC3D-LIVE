import sys


def Main(argv=None):
	argv = sys.argv[1:] if argv is None else argv
	if not argv or argv[0] not in ("rig", "gpu", "replay", "relay"):
		raise SystemExit("usage: python -m luc3d_live_remote rig|gpu|replay|relay [options] (each has --help)")
	if argv[0] == "rig":
		from luc3d_live_remote.rig import Main as M
	elif argv[0] == "gpu":
		from luc3d_live_remote.gpu import Main as M
	elif argv[0] == "relay": # sshd runs it on the rig (tunnel.py)
		from luc3d_live_remote.relay import Main as M
	else:
		from luc3d_live_remote.replay import Main as M
	sys.exit(M(argv[1:]) or 0)


if __name__ == "__main__":
	Main()
