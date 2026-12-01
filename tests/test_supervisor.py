"""
luc3d-live run (luc3d_live/supervisor.py): programs started each in its own
process, a crashed one started again (at most --restarts times), a clean end
left alone, the watch's end ending the rest, the stop file ending them all,
and a module of another contract version not started.
"""

import os, sys, threading, time

import pytest

from luc3d_feeds import CONTRACT_VERSION
from luc3d_live import supervisor


@pytest.fixture
def fast(monkeypatch, tmp_path):
	monkeypatch.setattr(supervisor, "RESTART_WAIT_S", 0.05)
	monkeypatch.setattr(supervisor, "POLL_S", 0.02)
	monkeypatch.setattr(supervisor, "ReadEnvs", lambda: {})
	return tmp_path


def args(tmp_path, *extra):
	return supervisor.Parser().parse_args(["--log-dir", str(tmp_path)] + list(extra))


def program(tmp_path, name, code, restarts=3):
	"""A program that counts its starts in <name>.count, then ends with code."""
	count = tmp_path / "{}.count".format(name)
	script = "import sys; p = {!r}; n = int(open(p).read()) if __import__('os').path.exists(p) else 0; " \
		"open(p, 'w').write(str(n + 1)); sys.exit({})".format(str(count), code)
	return supervisor.Program(name, [sys.executable, "-c", script], str(tmp_path / "{}.log".format(name)), restarts), \
		count


def run_programs(monkeypatch, a, programs):
	monkeypatch.setattr(supervisor, "Plan", lambda args, envs: (programs, []))
	t0 = time.monotonic()
	code = supervisor.Run(a)
	return code, time.monotonic() - t0


def test_a_crashed_program_is_started_again_then_left_stopped(fast, monkeypatch, capsys):
	crash, count = program(fast, "crash", 3, restarts=2)
	code, _ = run_programs(monkeypatch, args(fast), [crash])
	assert code == 1
	assert count.read_text() == "3" # started, then 2 restarts
	said = capsys.readouterr().out
	assert "crash: started again" in said and "crash: crashed 3 times: left stopped" in said


def test_a_program_that_ends_cleanly_is_left_ended(fast, monkeypatch):
	done, count = program(fast, "done", 0)
	code, _ = run_programs(monkeypatch, args(fast), [done])
	assert code == 0 and count.read_text() == "1"


def test_the_watch_ending_with_the_recording_ends_the_others(fast, monkeypatch, capsys):
	watch, _ = program(fast, "campy-watch", 0)
	slow = supervisor.Program("slow", [sys.executable, "-c", "import time; time.sleep(60)"], str(fast / "slow.log"), 3)
	code, seconds = run_programs(monkeypatch, args(fast), [watch, slow])
	assert code == 0 and seconds < 20
	assert not slow.Running()
	assert "campy-watch ended with the recording: ending the others" in capsys.readouterr().out


def test_the_stop_file_ends_them_all(fast, monkeypatch):
	stop = fast / "stop"
	slow = supervisor.Program("slow", [sys.executable, "-c", "import time; time.sleep(60)"], str(fast / "slow.log"), 3)
	threading.Timer(0.5, lambda: stop.write_text("")).start()
	code, seconds = run_programs(monkeypatch, args(fast, "--stop-file", str(stop)), [slow])
	assert code == 0 and seconds < 20 and not slow.Running()


def test_the_plan_runs_the_watch_and_each_module_with_its_registered_python(fast):
	envs = {"modules": {"pose": {"python": "/envs/live/python", "package": "luc3d_live_pose.live",
		"contract": list(CONTRACT_VERSION)},
		"old": {"python": "/envs/old/python", "package": "old_module", "contract": [CONTRACT_VERSION[0] + 1, 0]}}}
	a = args(fast, "--watch", "--name", "rig", "--cameras", "4", "--stop-file", "S", "--launcher-pid", "12",
		"--module", "pose:--cameras 4 --model none", "--module", "old", "--module", "nosuch")
	programs, problems = supervisor.Plan(a, envs)
	assert [p.name for p in programs] == ["campy-watch", "pose"]
	assert programs[0].command == [sys.executable, "-m", "luc3d_live.livewatch", "--name", "rig", "--cameras", "4",
		"--stop-file", "S", "--launcher-pid", "12"]
	assert programs[1].command == ["/envs/live/python", "-m", "luc3d_live_pose.live", "--cameras", "4", "--model",
		"none"]
	assert programs[1].log == os.path.join(str(fast), "pose.log")
	assert any(p.startswith("old: its environment (/envs/old/python) reads contract version") for p in problems)
	assert any(p.startswith("nosuch: no such module") for p in problems)


def test_a_module_installed_here_needs_no_registration(fast):
	programs, problems = supervisor.Plan(args(fast, "--module", "ephys:serve --replay x.bin"), {})
	assert not problems
	assert programs[0].command == [sys.executable, "-m", "luc3d_live_ephys.ephyslive", "serve", "--replay", "x.bin"]


def test_luc3d_live_run_with_nothing_to_run_says_so(fast, capsys):
	assert supervisor.Run(args(fast, "--module", "nosuch")) == 1
	said = capsys.readouterr().out
	assert "Not started: nosuch" in said and "Nothing to run." in said


def test_campy_watch_runs_under_the_supervisor_and_ends_with_its_stop_file(fast, monkeypatch):
	# The real watch, with no feed: its stop file ends it cleanly, and the supervisor with it
	stop = fast / "campy-watch.stop"
	threading.Timer(1.0, lambda: stop.write_text("")).start()
	a = args(fast, "--watch", "--name", "campy-test-none-{}".format(os.getpid()), "--cameras", "2", "--stop-file",
		str(stop))
	code = supervisor.Run(a)
	assert code == 0
	assert os.path.exists(fast / "campy-watch.log")
