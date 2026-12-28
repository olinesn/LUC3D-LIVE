"""
The GPU side's way to the rig through a firewall that lets only SSH through (as between a cluster's GPU nodes and a
lab's rigs). The GPU job runs ssh to the rig, and the rig's sshd runs the relay (relay.py) as the key's forced
command, which joins the session to the rig side's 127.0.0.1:<port>. The job dials out, so neither computer opens a
port, and the key opens no forward of any kind (port forwarding, even limited with permitopen, would let the key's
holder also listen on the rig's loopback with -R: permitlisten can narrow that to one port but not close it).

On the rig, in ~/.ssh/authorized_keys (Windows, for an administrator:
C:\\ProgramData\\ssh\\administrators_authorized_keys):

  restrict,command="<python> -m luc3d_live_remote relay 47400" ssh-ed25519 AAAA... luc3d-live-remote

The ssh process's stdin and stdout are one end of a socket pair, and the GPU side reads and writes the other as it
would a TCP connection. ServerAliveInterval 1 s, 3 missed = down (about 3 s); gpu.py's connect loop then runs a new
ssh.

On Windows too. Its ssh must be given a socket, not a pipe: with an open pipe as its input it passes nothing on until
the pipe has something to read (OpenSSH_for_Windows 9.5). There a socket pair is two TCP sockets on 127.0.0.1, so both
ends are set to send at once: Nagle's wait would hold up ssh's writes.
"""

import os, socket, subprocess

SSH = ["ssh"] # the command; the tests put a stand-in here

SSH_OPTIONS = ["-T", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=1", "-o", "ServerAliveCountMax=3",
	"-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=accept-new", "-o", "IPQoS=lowdelay throughput",
	"-o", "ClearAllForwardings=yes", "-o", "ForwardAgent=no", "-o", "ForwardX11=no"]


def Descriptor(sock):
	"""A file descriptor for the socket, for Popen, which then owns it: close it with os.close. On Windows a socket's
	number is a handle, which Popen doesn't take."""
	if os.name == "nt":
		import msvcrt
		return msvcrt.open_osfhandle(sock.detach(), os.O_BINARY)
	return sock.detach()


class Session:
	"""One ssh to the rig: .sock is this end of the link, .proc the ssh process (its errors go to log, a path)."""

	def __init__(self, target, key="", log="", extra=()):
		self.log = log
		mine, its = socket.socketpair()
		for s in (mine, its):
			if s.family != getattr(socket, "AF_UNIX", None):
				s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
		cmd = SSH + SSH_OPTIONS + list(extra)
		if key:
			cmd += ["-i", key, "-o", "IdentitiesOnly=yes"]
		cmd.append(target)
		err = open(log, "ab") if log else subprocess.DEVNULL
		fd = Descriptor(its)
		try:
			self.proc = subprocess.Popen(cmd, stdin=fd, stdout=fd, stderr=err, close_fds=True)
		finally:
			os.close(fd)
			if log:
				err.close()
		self.sock = mine

	def Why(self):
		"""The last thing ssh said (why it ended), if anything."""
		if not self.log:
			return ""
		try:
			with open(self.log, "rb") as f:
				lines = [x for x in f.read().decode("utf-8", "replace").splitlines() if x.strip()]
			return lines[-1][:200] if lines else ""
		except OSError:
			return ""

	def Close(self):
		try:
			self.sock.close()
		except OSError:
			pass
		if self.proc.poll() is None:
			self.proc.terminate()
			try:
				self.proc.wait(5)
			except subprocess.TimeoutExpired:
				self.proc.kill()
