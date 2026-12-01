"""
luc3d-live run: the supervisor. It starts the live programs a recording
needs, each in its own environment and process, watches them, and starts one
again when it crashes, so that one module failing stops nothing else.

  luc3d-live run --name campy-live --cameras 3 --watch --module ephys:"serve --sdk C:/SpikeGLX/sdk"

--watch runs campy-watch (livewatch.py) as one of them: the checks campy-live-view
shows in red (cameras out of step, lost frames, tracking lost), sent as alerts.
It ends on its own when the recording does, and the supervisor then ends the
others and itself. --module NAME[:ARGS] adds a module (luc3d_feeds/modules.py),
run with the python `luc3d-live register` recorded for it (~/.campy/envs.json),
else with this one, as `python -m <its package> ARGS`.

A program that ends with an error, or is killed, is started again after
RESTART_WAIT_S, at most --restarts times (default 3); past that, the supervisor
says so and leaves it stopped. One that ends cleanly (code 0) is left ended. A
module whose environment reads another contract version (another major
CONTRACT_VERSION) isn't started. Ctrl-C, or --stop-file appearing, ends them all.

Each program's output goes to <name>.log in --log-dir (the recording's logs/
folder when campy-session starts it), and the supervisor's own lines go to its
output. campy-session starts the supervisor with --watch in campy-live's
environment; campy-live itself is still started and restarted by campy-session
(its restarts are tied to the recording's parts).
"""

import argparse, os, shlex, subprocess, sys, time

RESTART_WAIT_S = 2.0 # before a crashed program is started again
POLL_S = 0.5
STOP_WAIT_S = 10.0 # for each program to end once asked, before it is killed


def Say(text):
	print("[{}] {}".format(time.strftime("%H:%M:%S"), text), flush=True)


class Program:
	"""One program the supervisor runs: its command, log, process and restarts."""

	def __init__(self, name, command, log, restarts, env=None, cwd=None):
		self.name, self.command, self.log, self.restarts = name, list(command), log, restarts
		self.env, self.cwd = env, cwd
		self.process = None
		self.started = 0 # how many times
		self.ended_at = None
		self.code = None
		self.gave_up = False

	def Start(self):
		from campy import children
		os.makedirs(os.path.dirname(os.path.abspath(self.log)), exist_ok=True)
		with open(self.log, "ab") as out:
			self.process = children.Child(self.command, stdout=out, stderr=subprocess.STDOUT,
				stdin=subprocess.DEVNULL, env=self.env, cwd=self.cwd)
		self.started += 1
		self.ended_at = self.code = None
		Say("{}: started{} (pid {}): {}".format(self.name, " again" if self.started > 1 else "", self.process.pid,
			" ".join(shlex.quote(c) for c in self.command)))

	def Running(self):
		return self.process is not None and self.process.poll() is None

	def Stop(self):
		if not self.Running():
			return
		self.process.terminate()
		try:
			self.process.wait(STOP_WAIT_S)
		except subprocess.TimeoutExpired:
			self.process.kill()
			self.process.wait()


def ModulePython(name, envs=None):
	"""
	(python, package, contract) for a module, from ~/.campy/envs.json (luc3d-live
	register), else this python, with its package from this environment's
	modules. None if neither knows it.
	"""
	entry = (envs or {}).get("modules", {}).get(name)
	if entry:
		return entry.get("python") or sys.executable, entry.get("package"), entry.get("contract")
	from luc3d_feeds import CONTRACT_VERSION, modules
	found, _ = modules.Installed()
	if name in found:
		return sys.executable, found[name].package, list(CONTRACT_VERSION)
	return None


def ReadEnvs():
	from campy import session, strictjson
	try:
		with open(session.EnvsFile()) as f:
			return strictjson.load(f)
	except (OSError, ValueError):
		return {}


def Plan(args, envs):
	"""The programs to run, and the problems that keep a module from being one."""
	from luc3d_feeds import Compatible
	log_dir = args.log_dir or os.getcwd()
	env = dict(os.environ, PYTHONUNBUFFERED="1")
	programs, problems = [], []
	if args.watch:
		command = [sys.executable, "-m", "luc3d_live.livewatch", "--name", args.name, "--cameras", str(args.cameras)]
		if args.stop_file:
			command += ["--stop-file", args.stop_file]
		if args.launcher_pid:
			command += ["--launcher-pid", str(args.launcher_pid)]
		programs.append(Program("campy-watch", command, os.path.join(log_dir, "campy-watch.log"), args.restarts, env))
	for spec in args.module:
		name, _, rest = spec.partition(":")
		found = ModulePython(name, envs)
		if found is None:
			problems.append("{}: no such module here or in ~/.campy/envs.json (luc3d-live register in its "
				"environment)".format(name))
			continue
		python, package, contract = found
		if contract is not None and not Compatible(contract):
			problems.append("{}: its environment ({}) reads contract version {}, this one {}: update "
				"luc3d-live-feeds there".format(name, python, ".".join(map(str, contract)), _Ours()))
			continue
		programs.append(Program(name, [python, "-m", package] + shlex.split(rest),
			os.path.join(log_dir, "{}.log".format(name)), args.restarts, env))
	return programs, problems


def _Ours():
	from luc3d_feeds import CONTRACT_VERSION
	return ".".join(map(str, CONTRACT_VERSION))


def Run(args, clock=time.monotonic, sleep=time.sleep):
	programs, problems = Plan(args, ReadEnvs())
	for problem in problems:
		Say("Not started: " + problem)
	if not programs:
		Say("Nothing to run.")
		return 1 if problems else 0
	for program in programs:
		program.Start()
	watch = next((p for p in programs if p.name == "campy-watch"), None)
	code = 0
	try:
		while True:
			if args.stop_file and os.path.exists(args.stop_file):
				Say("Stop file: ending them all.")
				break
			now = clock()
			for program in programs:
				if program.Running() or program.gave_up:
					continue
				if program.ended_at is None:
					program.code = program.process.returncode
					program.ended_at = now
					Say("{}: ended ({}).".format(program.name, program.code))
				if program is watch and program.code == 0:
					continue # the recording ended: handled below
				if program.code == 0:
					continue # ended cleanly: left ended
				if program.started > program.restarts:
					program.gave_up = True
					code = 1
					Say("{}: crashed {} times: left stopped (see {}).".format(program.name, program.started,
						program.log))
					continue
				if now - program.ended_at >= RESTART_WAIT_S:
					program.Start()
			if watch is not None and not watch.Running() and watch.code == 0:
				Say("campy-watch ended with the recording: ending the others.")
				break
			if all(not p.Running() for p in programs) and all(p.gave_up or p.code == 0 for p in programs):
				break
			sleep(POLL_S)
	except KeyboardInterrupt:
		Say("Ctrl-C: ending them all.")
	finally:
		for program in programs:
			program.Stop()
	return code


def Parser():
	p = argparse.ArgumentParser(prog="luc3d-live run", description="Start the live programs a recording needs, each "
		"in its own process and environment, and start one again when it crashes.")
	p.add_argument("--name", default="campy-live", help="campy's liveFeedName (default: campy-live)")
	p.add_argument("--cameras", type=int, default=3, help="How many cameras (default: 3)")
	p.add_argument("--watch", action="store_true", help="Run campy-watch too: alerts when the cameras or the tracking "
		"go wrong. The supervisor ends when it does (with the recording)")
	p.add_argument("--module", action="append", default=[], metavar="NAME[:ARGS]", help="A module to run (luc3d-live "
		"modules lists them), with its arguments after a colon. May be given more than once")
	p.add_argument("--restarts", type=int, default=3, help="How many times a crashed program is started again "
		"(default: 3)")
	p.add_argument("--log-dir", default="", help="Where each program's <name>.log goes (default: here)")
	p.add_argument("--stop-file", default="", help="End them all once this file is there (campy-session)")
	p.add_argument("--launcher-pid", type=int, default=0, help="Passed to campy-watch: stop waiting for the feed if "
		"this process ends first")
	return p


def Main(argv=None):
	return Run(Parser().parse_args(argv))
