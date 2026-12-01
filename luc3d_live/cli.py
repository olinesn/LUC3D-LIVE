"""
luc3d-live: LUC3D-LIVE's own command.

  luc3d-live modules      the live modules installed in this environment, and what each one lacks
  luc3d-live check        the same, with the contract version, as JSON (--json) for campy-session
  luc3d-live register     record this environment's python and modules in ~/.campy/envs.json, so that
                          campy-session and the supervisor start them with it (run it once in each environment)
  luc3d-live run          the supervisor (supervisor.py): the live programs of a recording, restarted when they crash
"""

import argparse, json, sys


def Modules(argv=None):
	argparse.ArgumentParser(prog="luc3d-live modules", description="The live modules installed here.").parse_args(argv)
	from luc3d_feeds import modules
	found = modules.Describe()
	print("Contract version {} ({}).".format(".".join(map(str, found["contract"])), found["python"]))
	if not found["modules"]:
		print("No live modules installed here (pip install luc3d-live-pose, luc3d-live-ephys: README.md).")
	for name, m in found["modules"].items():
		print("  {:8} {:10} {}".format(name, m["kind"], m["description"]))
		print("           {}".format("ready" if not m["problem"] else "can't run here: " + m["problem"]))
	return 0


def Check(argv=None):
	p = argparse.ArgumentParser(prog="luc3d-live check", description="What this environment offers: the contract "
		"version and the modules, with what each lacks.")
	p.add_argument("--json", action="store_true", help="As one line of JSON (campy-session reads it)")
	args = p.parse_args(argv)
	from luc3d_feeds import modules
	found = modules.Describe()
	if args.json:
		print(json.dumps(found))
		return 0
	return Modules([])


def Register(argv=None):
	argparse.ArgumentParser(prog="luc3d-live register", description="Record this environment's python and its "
		"modules in ~/.campy/envs.json: campy-session starts campy-live, campy-live-view and campy-watch with it, and "
		"the supervisor each module with the environment that registered it.").parse_args(argv)
	from campy import session, strictjson
	from luc3d_feeds import modules
	code = session.Register([]) # campy-live's environment, as campy-session register-live records it
	found = modules.Describe()
	try:
		with open(session.EnvsFile()) as f:
			envs = strictjson.load(f)
	except (OSError, ValueError):
		envs = {}
	envs.setdefault("live", {})["contract"] = found["contract"]
	registered = envs.setdefault("modules", {})
	for name, m in found["modules"].items():
		if m["package"]:
			registered[name] = {"python": found["python"], "package": m["package"], "contract": found["contract"]}
			print("Module {}: {}{}".format(name, found["python"], "" if not m["problem"] else " (but " + m["problem"]
				+ ")"))
	session.WriteJson(session.EnvsFile(), envs)
	return code


def Main(argv=None):
	argv = sys.argv[1:] if argv is None else list(argv)
	commands = {"modules": Modules, "check": Check, "register": Register}
	if argv and argv[0] == "run":
		from luc3d_live import supervisor
		return supervisor.Main(argv[1:])
	if not argv or argv[0] not in commands:
		print(__doc__.strip())
		return 0 if argv[:1] in ([], ["-h"], ["--help"]) else 2
	return commands[argv[0]](argv[1:])
