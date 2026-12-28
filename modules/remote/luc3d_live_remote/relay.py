"""
The rig's end of the SSH link: sshd runs it as the GPU job's key's forced command (tunnel.py), and it joins the SSH
session's stdin and stdout to the rig side's 127.0.0.1:<port>, both ways, until either ends.

  restrict,command="<python> -m luc3d_live_remote relay 47400" ssh-ed25519 AAAA... luc3d-live-remote

With restrict and a forced command, the key can do nothing else, whatever the client asks: no shell, no port
forwarding in either direction (-L, -R, -D), no agent or X11 forwarding. The relay goes only to 127.0.0.1 and the port
the key's line names, never reads SSH_ORIGINAL_COMMAND (what the client asked to run), and reads nothing from the
client until the rig side has spoken first (its HELO): if it hasn't within --answer-s, the relay ends. Nothing here but
the standard library, so it starts in a few tens of milliseconds.
"""

import argparse, os, socket, sys, threading


def Main(argv=None):
	p = argparse.ArgumentParser(prog="luc3d-live-remote relay", description="The rig's end of the ssh link "
		"(run by sshd as the key's forced command)")
	p.add_argument("port", type=int, nargs="?", default=47400, help="The rig side's port on 127.0.0.1")
	p.add_argument("--answer-s", type=float, default=10.0, help="End unless the rig side speaks first within this")
	a = p.parse_args(argv)
	port = a.port
	try:
		sock = socket.create_connection(("127.0.0.1", port), timeout=5)
	except OSError as e:
		sys.stderr.write("luc3d-live-remote relay: nothing at 127.0.0.1:{} ({}); is the rig side running?\n".format(
			port, e))
		return 3
	sock.settimeout(None)
	sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
	if os.name == "nt":
		import msvcrt
		msvcrt.setmode(0, os.O_BINARY)
		msvcrt.setmode(1, os.O_BINARY)
	done = threading.Event()
	answered = threading.Event() # the rig side spoke first: until then, nothing is read from the client

	def In(): # the GPU side -> the rig side
		try:
			if not answered.wait(a.answer_s):
				sys.stderr.write("luc3d-live-remote relay: the rig side said nothing in {:g} s\n".format(a.answer_s))
				return
			while True:
				data = os.read(0, 1 << 20)
				if not data:
					break
				sock.sendall(data)
		except OSError:
			pass
		finally:
			done.set()

	def Out(): # the rig side -> the GPU side
		try:
			while True:
				data = sock.recv(1 << 20)
				if not data:
					break
				answered.set()
				view = memoryview(data)
				while view:
					view = view[os.write(1, view):]
		except OSError:
			pass
		finally:
			done.set()
	threading.Thread(target=In, daemon=True).start()
	threading.Thread(target=Out, daemon=True).start()
	done.wait()
	try:
		sock.shutdown(socket.SHUT_RDWR)
	except OSError:
		pass
	sock.close()
	return 0


if __name__ == "__main__":
	sys.exit(Main())
