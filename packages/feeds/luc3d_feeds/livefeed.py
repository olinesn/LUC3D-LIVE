"""
A live feed of each camera's frames, for programs that read them as campy
records (liveFeed, off by default): campy-live runs SLEAP on them.

With liveFeed True, each camera process also copies every frame it grabs into
a ring of shared memory of its own, named <liveFeedName>-<camera index>
("campy-live-0", "campy-live-1", ...), with the frame's number, its camera
timestamp and when it reached the computer. Writing is one copy of the frame
into the next slot: campy never waits for a reader, and a reader that falls
behind finds the frames it missed overwritten. Nothing in campy depends on the
feed: when it fails, the camera says so once and records on without it.

Frames of the same trigger pulse have the same frame number on every camera,
when every camera starts on the trigger's first pulse (campy starts the
trigger once all are grabbing) and none loses a frame before campy gets it.
A camera that loses one (flirFramesLost in metadata.csv) numbers its later
frames one lower than the others; readers can tell from the host times
(campy-live counts the sets whose host times are more than half a frame apart).

This module needs only numpy and Python's standard library, so a program in
another environment (one with torch and sleap-nn, but no camera drivers) can
read the feed: python -m luc3d_live_pose.live, or with campy's folder on PYTHONPATH.

Layout
------
All numbers little-endian. One ring holds a header and `slots` slots:

  offset  type        header field
  0       8 bytes     magic b"CAMPYLV1"
  8       uint32      layout version (1)
  12      uint32      header bytes (4096): the first slot starts here
  16      uint32      slots
  20      uint32[3]   frame height, width, channels
  32      8 bytes     frame dtype, numpy's dtype.str, NUL-padded ("|u1")
  40      uint64      slot bytes: from one slot to the next
  48      uint64      frame bytes
  56      int64       ring id: a random number, new for every ring made
  64      int64       state: 1 recording, 2 ended (the camera stopped), 3 lost
                      (the camera is gone, unplugged: campy waits for it
                      to be plugged back in, cameraReconnect, and then
                      writes its frames here again, state 1; from campy
                      after November 2026)
  72      int64       latest: the newest frame number written, 0 before the first
  80      float64     frame rate (frameRate)
  88      int64       camera index (n_cam)
  96      64 bytes    camera name, UTF-8, NUL-padded
  160     int64       frames written
  168     int64       frames not written (a frame of another size or type)
  176     uint32      description bytes (0: none)
  256     text        description, UTF-8, written before the state; at most
                      3840 bytes. A camera's ring: JSON, {"kind": "campy
                      camera", "folder": the camera's folder in the
                      recording (campy-live-view writes its bookmarks
                      beside it), "pid": the camera process's id,
                      "parent_pid": campy-acquire's}, or empty (from
                      campy before it said so; the pids from campy after
                      October 2026).
                      Other rings: what the ring holds (luc3d_feeds/liveresults.py)

The magic is written last, after every other header field (and a release
fence): a ring whose magic is there has its whole header. A ring being made
has no magic yet. A reader of its own should treat a ring without the magic,
or with a layout version, dtype, slots or slot bytes of 0, as not made yet and
look again (campy before 13 November 2026 wrote the magic first, so its rings
had the magic for a moment before the rest; campy's own readers wait).

Slot i starts at header bytes + i * slot bytes, and holds frame number n in
slot n % slots:

  offset  type        slot field
  0       int64       begin: the frame number, written before the frame
  8       int64       end: the frame number, written after the frame and the fields below
  16      int64       frame number
  24      int64       host time: as campy got the frame (as in hosttimes.npy:
                      luc3d_feeds/clock.py's HostNs, the same clock in every
                      process)
  32      float64     camera timestamp, seconds (the camera's clock)
  40      int64       written: time.perf_counter_ns() once the frame was copied
  64      frame       height x width x channels of dtype, C order

A frame is whole when end == begin == n, read in this order: end, then the
frame, then begin. The writer sets begin, copies the frame, then sets end, so
a frame read while it was being replaced has begin > n (RingReader.Read does
this). Both sides put a memory fence between those steps (_Release when
writing, _Acquire when reading), so other processes see them in that order on
any CPU: x86 keeps them in order anyway, but ARM (Apple Silicon, NVIDIA
Jetson) may make stores visible, and do loads, in another order. A reader of
its own must do the same, or it may take a frame being replaced for a whole
one (a mix of two frames; never in the recording, only in what it reads).

Reading one camera's newest frame from plain numpy (Linux, Python 3.13+;
before 3.13 see Attach for the resource tracker):

    from multiprocessing import shared_memory
    import numpy as np
    shm = shared_memory.SharedMemory("campy-live-0", track=False)
    h = np.frombuffer(shm.buf, np.uint8, 4096)
    slots, height, width, channels = h[16:32].view("<u4")
    slot_bytes = int(h[40:48].view("<u8")[0])
    n = int(h[72:80].view("<i8")[0])
    start = 4096 + (n % slots) * slot_bytes
    frame = np.frombuffer(shm.buf, np.uint8, height * width * channels, start + 64)\\
        .reshape(height, width, channels).copy()
"""

import ctypes, ctypes.util, json, os, platform, sys, threading, time
import numpy as np
from multiprocessing import shared_memory

from luc3d_feeds import strictjson

MAGIC = b"CAMPYLV1"
VERSION = 1
HEADER_BYTES = 4096
SLOT_HEADER_BYTES = 64
DEFAULT_NAME = "campy-live"
DEFAULT_SLOTS = 8
# Set by campy-acquire's main process for its camera processes, which read the config again: "1" turns the feed on
# whatever liveFeed says, for the campy-live-view window it opens itself (displayFrameRate, campy/acquireview.py)
FEED_ENV = "CAMPY_LIVE_FEED"

RECORDING, ENDED, LOST = 1, 2, 3

# Header fields: (offset, numpy type)
_HEADER = {
	"version": (8, "<u4"), "headerBytes": (12, "<u4"), "slots": (16, "<u4"),
	"height": (20, "<u4"), "width": (24, "<u4"), "channels": (28, "<u4"),
	"slotBytes": (40, "<u8"), "frameBytes": (48, "<u8"), "ringId": (56, "<i8"),
	"state": (64, "<i8"), "latest": (72, "<i8"), "frameRate": (80, "<f8"),
	"camera": (88, "<i8"), "written": (160, "<i8"), "notWritten": (168, "<i8"),
	"descriptionBytes": (176, "<u4"),
	}
_DTYPE_AT, _NAME_AT, _NAME_BYTES = 32, 96, 64
_DESCRIPTION_AT = 256
DESCRIPTION_BYTES = HEADER_BYTES - _DESCRIPTION_AT

# Slot fields, as int64 words (the camera timestamp is a float64 in word 4)
BEGIN, END, FRAME, HOST, STAMP, WRITTEN = range(6)
CAMERA_KIND = "campy camera" # a camera's ring's description says so


def _Fences():
	"""
	The memory fences around a slot's frame: (release, acquire, what they are).
	A release fence keeps the stores before it visible to other cores before
	the stores after it (begin before the frame, the frame before end); an
	acquire fence keeps the loads before it done before the loads after it
	(end before the frame, the frame before begin). Python and numpy have no
	fence of their own, so this calls C's atomic_thread_fence through ctypes,
	from the C library already there: macOS's libSystem, or libatomic on Linux
	(GCC's runtime, package libatomic1; nothing to compile). Called with the
	GIL held (PyDLL): about 0.1 us a call. On x86 the CPU keeps these in order
	itself (each fence is no instruction there), and a call into C is enough
	to keep the compiler from moving them, so no fence is called at all.
	Elsewhere without atomic_thread_fence (Windows on ARM, Linux without
	libatomic), taking and letting go of a lock of this process's own stands
	in: it is an atomic read-modify-write each way, which orders memory on the
	CPUs we know of, though C promises less for one no other thread takes.
	"""
	if platform.machine().lower() in ("x86_64", "amd64", "i386", "i486", "i586", "i686", "x86"):
		return _Nothing, _Nothing, "none needed (x86)"
	for path in (None, ctypes.util.find_library("atomic"), "libatomic.so.1"):
		try:
			fence = ctypes.PyDLL(path).atomic_thread_fence
		except (OSError, AttributeError, TypeError):
			continue
		fence.argtypes, fence.restype = [ctypes.c_int], None
		release, acquire = 3, 2 # C's memory_order_release, memory_order_acquire
		return (lambda: fence(release)), (lambda: fence(acquire)), "atomic_thread_fence ({})".format(path or "C library")
	lock = threading.Lock()

	def Fence():
		lock.acquire()
		lock.release()
	return Fence, Fence, "a lock (no atomic_thread_fence found)"


def _Nothing():
	pass


_Release, _Acquire, FENCE = _Fences()


def _Field(header, key):
	# A header field from a copy of the header (bytes)
	at, kind = _HEADER[key]
	return np.frombuffer(header, kind, 1, at)[0].item()


def RingName(prefix, n_cam):
	# Short: macOS allows 30 characters in a shared memory name
	return "{}-{}".format(prefix, n_cam)


def SlotBytes(frameBytes):
	# Each slot's frame starts 64 bytes in, and each slot on a 4 KiB page
	return -(-(SLOT_HEADER_BYTES + frameBytes) // 4096) * 4096


def RingBytes(shape, dtype, slots):
	return HEADER_BYTES + slots * SlotBytes(int(np.prod(shape)) * np.dtype(dtype).itemsize)


def FrameShape(img):
	# Every frame as height x width x channels: a mono frame has 1 channel
	img = np.asarray(img)
	if img.ndim == 2:
		return img.shape + (1,)
	if img.ndim == 3:
		return img.shape
	raise ValueError("a frame is height x width or height x width x channels, not {}".format(img.shape))


def Attach(name):
	"""
	Opens an existing ring's shared memory, without taking it over. Python
	before 3.13 registers every SharedMemory it opens with its resource
	tracker on POSIX, which removes it when that process ends: a reader that
	ended would take the ring's name away from campy and from the readers
	after it. There it is opened directly instead (SharedPosix).
	"""
	if sys.version_info >= (3, 13):
		return shared_memory.SharedMemory(name, track=False)
	if os.name == "posix":
		return SharedPosix(name)
	return shared_memory.SharedMemory(name)


class SharedPosix:
	"""POSIX shared memory opened as SharedMemory(name) would, but untracked."""

	def __init__(self, name):
		import _posixshmem, mmap
		self.name = name
		self._name = "/" + name # as SharedMemory names it
		fd = _posixshmem.shm_open(self._name, os.O_RDWR, mode=0o600)
		try:
			self.size = os.fstat(fd).st_size
			self._mmap = mmap.mmap(fd, self.size)
		finally:
			os.close(fd)
		self.buf = memoryview(self._mmap)

	def close(self):
		if self.buf is not None:
			self.buf.release()
			self.buf = None
			self._mmap.close()


def _Unlink(shm):
	# Removes the name of shared memory this process opened with Attach,
	# without telling the resource tracker, which was not told of it
	# (SharedMemory.unlink would, and it would print an error)
	import _posixshmem
	_posixshmem.shm_unlink(shm._name)


class Ring:
	"""
	The numpy views of one ring's shared memory. RingWriter makes and writes
	one; RingReader reads one.
	"""

	def __init__(self, shm):
		self.shm = shm
		buf = shm.buf
		# Checked on a copy, before any view of the memory is made: shared memory with a view
		# open cannot close, so a ring refused here could not be let go of
		head = bytes(buf[:16]) if len(buf) >= HEADER_BYTES else b""
		if head[:8] != MAGIC:
			# Also a ring still being made: its header not written yet
			raise ValueError("{} is not a campy live feed ring".format(shm.name))
		# MAGIC is written last (RingWriter): the fields are read after it, past an acquire fence, and
		# again from a copy, so that a ring refused here leaves no view open
		_Acquire()
		head = bytes(buf[:HEADER_BYTES])
		version = int(np.frombuffer(head, "<u4", 1, 8)[0])
		if version == 0 or not head[_DTYPE_AT:_DTYPE_AT + 8].rstrip(b"\0") or not _Field(head, "slots") \
				or not _Field(head, "slotBytes"):
			# A writer of this campy never shows MAGIC before the rest; one from before 13 November 2026
			# did, so its ring may look like this for a moment while it is made
			raise ValueError("{} is not a campy live feed ring yet: its header is being written".format(shm.name))
		if version != VERSION:
			raise ValueError("{} has layout version {}; this campy reads version {}".format(
				shm.name, version, VERSION))
		self.header = np.frombuffer(buf, np.uint8, HEADER_BYTES)
		self.slots = int(self.Get("slots"))
		self.shape = (int(self.Get("height")), int(self.Get("width")), int(self.Get("channels")))
		self.dtype = np.dtype(bytes(self.header[_DTYPE_AT:_DTYPE_AT + 8]).rstrip(b"\0").decode("ascii"))
		self.slotBytes = int(self.Get("slotBytes"))
		self.cameraName = bytes(self.header[_NAME_AT:_NAME_AT + _NAME_BYTES]).rstrip(b"\0").decode("utf-8", "replace")
		self.ringId = int(self.Get("ringId"))
		# Each slot's fields, and its frame
		self.slotFields = np.ndarray((self.slots, 8), "<i8", buf, HEADER_BYTES, (self.slotBytes, 8))
		self.stamps = np.ndarray((self.slots,), "<f8", buf, HEADER_BYTES + 8 * STAMP, (self.slotBytes,))
		height, width, channels = self.shape
		size = self.dtype.itemsize
		self.frames = np.ndarray((self.slots,) + self.shape, self.dtype, buf, HEADER_BYTES + SLOT_HEADER_BYTES,
			(self.slotBytes, width * channels * size, channels * size, size))
		self.fields = {key: np.ndarray((1,), kind, buf, at) for key, (at, kind) in _HEADER.items()}

	def Get(self, key):
		at, kind = _HEADER[key]
		return np.frombuffer(self.header, kind, 1, at)[0].item()

	def Description(self):
		n = min(int(self.Get("descriptionBytes")), DESCRIPTION_BYTES)
		return bytes(self.header[_DESCRIPTION_AT:_DESCRIPTION_AT + n]).decode("utf-8", "replace")

	def Set(self, key, value):
		self.fields[key][0] = value

	def Release(self):
		# The views go first: shared memory with views open cannot close
		self.header = self.slotFields = self.stamps = self.frames = None
		self.fields = {}
		try:
			self.shm.close()
		except Exception:
			pass


class RingWriter:
	"""
	One camera's ring, made by its camera process. Write copies a frame in,
	and never waits; Close marks the ring ended and removes its name.
	"""

	def __init__(self, name, shape, dtype, slots=DEFAULT_SLOTS, frameRate=0.0, camera=0, cameraName="",
			description=""):
		if len(shape) == 2:
			shape = tuple(shape) + (1,)
		dtype = np.dtype(dtype)
		slots = int(slots)
		if slots < 2:
			raise ValueError("a ring needs at least 2 slots, not {}".format(slots))
		description = str(description).encode("utf-8")
		if len(description) > DESCRIPTION_BYTES:
			raise ValueError("a ring's description is at most {} bytes, not {}".format(DESCRIPTION_BYTES,
				len(description)))
		self.name = name
		size = RingBytes(shape, dtype, slots)
		self.shm = self._Make(name, size)
		# The header, with state 0 until it is complete. Its first 8 bytes (MAGIC) are written last, after
		# a release fence: a reader that sees them sees every field (on Windows, reused memory may hold an
		# old ring's header, so all of it is zeroed first). A reader that attached between MAGIC and the
		# rest, as campy-live once did on a CI runner, read an empty dtype and failed
		header = np.frombuffer(self.shm.buf, np.uint8, HEADER_BYTES)
		header[:] = 0
		frameBytes = int(np.prod(shape)) * dtype.itemsize
		values = {"version": VERSION, "headerBytes": HEADER_BYTES, "slots": slots,
			"height": shape[0], "width": shape[1], "channels": shape[2],
			"slotBytes": SlotBytes(frameBytes), "frameBytes": frameBytes,
			# Random, not the time: Windows' clock moves in steps of ms, and a
			# ring made again within one (_Make) must still look new to readers
			"ringId": int.from_bytes(os.urandom(8), "little") >> 1,
			"frameRate": float(frameRate), "camera": int(camera)}
		for key, value in values.items():
			at, kind = _HEADER[key]
			np.ndarray((1,), kind, self.shm.buf, at)[0] = value
		text = dtype.str.encode("ascii")[:8]
		header[_DTYPE_AT:_DTYPE_AT + len(text)] = np.frombuffer(text, np.uint8)
		text = str(cameraName).encode("utf-8")[:_NAME_BYTES]
		header[_NAME_AT:_NAME_AT + len(text)] = np.frombuffer(text, np.uint8)
		header[_DESCRIPTION_AT:_DESCRIPTION_AT + len(description)] = np.frombuffer(description, np.uint8)
		np.ndarray((1,), "<u4", self.shm.buf, _HEADER["descriptionBytes"][0])[0] = len(description)
		_Release() # every field is seen before MAGIC
		header[:8] = np.frombuffer(MAGIC, np.uint8)
		del header
		self.ring = Ring(self.shm)
		self.ring.slotFields[:] = 0
		self.ring.Set("state", RECORDING)
		self.written = 0
		self.notWritten = 0
		self.lost = False # state LOST: the camera is gone, until its next frame

	def Lost(self):
		# Its camera is gone (unplugged), and campy waits for it: readers see state LOST until its next frame
		if self.ring is not None:
			self.lost = True
			self.ring.Set("state", LOST)

	@staticmethod
	def _Make(name, size):
		try:
			return shared_memory.SharedMemory(name, create=True, size=size)
		except FileExistsError:
			pass
		# A ring of that name is there: an earlier campy's that did not end
		# (killed), or one a reader still holds open. Its readers are told it
		# ended. On POSIX its name goes and a new one is made. On Windows, the
		# memory goes with its last handle: a new one is made once no reader
		# holds the old one, or else the old one is used again, if large enough.
		old = Attach(name)
		try:
			ring = Ring(old)
		except ValueError:
			old.close()
			raise FileExistsError("shared memory {} is there, and is not a campy live feed".format(name))
		ring.Set("state", ENDED)
		ring.Release() # closes old
		if os.name == "posix":
			_Unlink(old)
		try:
			return shared_memory.SharedMemory(name, create=True, size=size)
		except FileExistsError:
			if os.name == "posix":
				raise
		old = Attach(name)
		if old.size >= size:
			return old
		old.close()
		raise FileExistsError("an earlier live feed {} is still open, too small for these frames "
			"(a program reading it?)".format(name))

	def Write(self, img, frameNumber, hostTime, timeStamp=float("nan")):
		"""
		Copies one frame into its slot. Returns False, without writing, for a
		frame of another size or type than the ring's.
		"""
		ring = self.ring
		img = np.asarray(img)
		if img.dtype != ring.dtype or FrameShape(img) != ring.shape:
			self.notWritten += 1
			ring.Set("notWritten", self.notWritten)
			return False
		n = int(frameNumber)
		s = n % ring.slots
		fields = ring.slotFields[s]
		fields[BEGIN] = n
		_Release() # begin is seen to change before the frame does
		np.copyto(ring.frames[s], img.reshape(ring.shape))
		fields[FRAME] = n
		fields[HOST] = int(hostTime)
		ring.stamps[s] = timeStamp
		fields[WRITTEN] = time.perf_counter_ns()
		_Release() # and the frame and its fields before end
		fields[END] = n
		ring.Set("latest", n)
		if self.lost:
			self.lost = False
			ring.Set("state", RECORDING) # its camera is back
		self.written += 1
		ring.Set("written", self.written)
		return True

	def Close(self):
		# Readers see the ring end, and keep what they have open; the name
		# goes, unless a newer ring has it now (on Windows, the memory goes
		# with its last handle)
		if self.ring is None:
			return
		ringId = self.ring.ringId
		try:
			self.ring.Set("state", ENDED)
		finally:
			self.ring.Release()
			self.ring = None
			if os.name == "posix":
				try:
					if self._Named(ringId):
						self.shm.unlink()
					else:
						from multiprocessing import resource_tracker
						resource_tracker.unregister(self.shm._name, "shared_memory")
				except Exception:
					pass

	def _Named(self, ringId):
		# Whether the name is still this ring's
		try:
			shm = Attach(self.name)
		except FileNotFoundError:
			return False
		try:
			ring = Ring(shm)
			mine = ring.ringId == ringId
			ring.Release()
			return mine
		except ValueError:
			shm.close()
			return False


class Frame:
	"""One frame read from a ring: the image and its fields."""
	__slots__ = ("image", "frameNumber", "hostTime", "timeStamp", "written")

	def __init__(self, image, frameNumber, hostTime, timeStamp, written):
		self.image, self.frameNumber, self.hostTime = image, frameNumber, hostTime
		self.timeStamp, self.written = timeStamp, written


class RingReader:
	"""
	Reads a camera's ring, as another process: Latest says the newest frame
	number, and Read copies a frame out, if the ring still holds it whole.
	"""

	def __init__(self, name):
		self.name = name
		self.shm = Attach(name)
		try:
			self.ring = Ring(self.shm)
		except BaseException:
			self.shm.close()
			raise
		self.shape, self.dtype, self.slots = self.ring.shape, self.ring.dtype, self.ring.slots
		self.cameraName = self.ring.cameraName
		self.ringId = self.ring.ringId

	def Latest(self):
		return int(self.ring.fields["latest"][0])

	def State(self):
		return int(self.ring.fields["state"][0])

	def Ended(self):
		return self.State() == ENDED

	def Lost(self):
		# Its camera is gone (unplugged) and campy waits for it: frames may come again (state LOST)
		return self.State() == LOST

	def Replaced(self):
		# Windows: a new recording reused this ring's memory (RingWriter._Make)
		return int(self.ring.fields["ringId"][0]) != self.ringId

	def Info(self, key):
		return self.ring.Get(key)

	def Description(self):
		# What the ring's writer said it holds (a camera's: CAMERA_KIND, and its folder; "" from an older campy)
		return self.ring.Description()

	def Slots(self):
		"""
		The fields of every slot the ring holds whole, without their frames:
		frame numbers, host times, camera timestamps and written times (each an
		array, oldest frame first). A few microseconds: campy-live-view reads
		them about 20 times a second, to tell how each camera keeps up
		(luc3d_feeds/livehealth.py).
		"""
		ring = self.ring
		end = ring.slotFields[:, END].copy()
		_Acquire() # end read before the fields
		fields = ring.slotFields.copy()
		stamps = ring.stamps.copy()
		_Acquire() # and them before begin
		begin = ring.slotFields[:, BEGIN].copy() # again: a slot the writer began on since is left out
		n = fields[:, FRAME]
		whole = (n > 0) & (end == n) & (fields[:, BEGIN] == n) & (begin == n)
		order = np.argsort(n[whole], kind="stable")
		return n[whole][order], fields[whole, HOST][order], stamps[whole][order], fields[whole, WRITTEN][order]

	def HostTime(self, frameNumber):
		# Frame frameNumber's host time, without copying the frame; None when the ring does not hold it
		n = int(frameNumber)
		fields = self.ring.slotFields[n % self.ring.slots]
		if fields[END] != n:
			return None
		_Acquire()
		hostTime = int(fields[HOST])
		_Acquire()
		return hostTime if fields[BEGIN] == n else None

	def Read(self, frameNumber, out=None):
		"""
		Frame frameNumber, copied into out (an array of the ring's frame shape
		and type) or a new array. None when the ring does not hold it: not
		written yet, already replaced, or replaced while it was being copied.
		"""
		ring = self.ring
		n = int(frameNumber)
		s = n % ring.slots
		fields = ring.slotFields[s]
		if fields[END] != n:
			return None
		_Acquire() # end read before the frame and its fields
		frameNumber, hostTime, written = int(fields[FRAME]), int(fields[HOST]), int(fields[WRITTEN])
		timeStamp = float(ring.stamps[s])
		if out is None:
			out = np.empty(ring.shape, ring.dtype)
		np.copyto(out, ring.frames[s])
		_Acquire() # and them before begin
		if fields[BEGIN] != n:
			return None # the writer started on this slot again as it was copied
		return Frame(out, frameNumber, hostTime, timeStamp, written)

	def Region(self, x, y, w, h):
		"""
		A region of this ring's frames, to read a part of a frame as Read
		reads a whole one (Region.Read). A ValueError when it isn't inside the
		frames. Close it before the reader: it holds views into the ring.
		"""
		return Region(self, x, y, w, h)

	def Close(self):
		if self.ring is not None:
			self.ring.Release()
			self.ring = None


class Region:
	"""
	The region [x, y, w, h] (whole pixels) of each frame of a camera's ring,
	read as RingReader.Read reads a whole frame: the slot's end must be the
	frame's number, then the region is copied, then the slot's begin must
	still be. A slot the camera began writing again as it was copied gives
	None, never a region half from one frame and half from the next. Copies
	only the region (a few microseconds for a small one): campy-rules' light
	conditions read one each set (campy/rules.py).
	"""

	def __init__(self, reader, x, y, w, h):
		height, width = reader.shape[:2]
		if min(x, y) < 0 or min(w, h) < 1 or x + w > width or y + h > height:
			raise ValueError("the region [{}, {}, {}, {}] is outside the frames ({} x {} pixels)".format(
				x, y, w, h, width, height))
		self.reader, self.roi = reader, (x, y, w, h)
		frames = reader.ring.frames
		self.views = [frames[s, y:y + h, x:x + w] for s in range(reader.slots)]
		self.out = np.empty((h, w) + tuple(reader.shape[2:]), reader.dtype)
		self.why = None  # why the last Read gave None
		self.held = None # the frame number its slot held then (its end, or its begin when replaced as it was read)

	def Read(self, frameNumber):
		"""
		Frame frameNumber's region (an array the next Read overwrites), or None
		when the ring doesn't hold that frame whole; why then says why:
		"not_yet" (its slot holds an earlier frame, or none), "replaced" (a
		later frame) or "replaced_while_read" (the camera began writing that
		slot again as the region was copied), and held which frame its slot
		held.
		"""
		ring = self.reader.ring
		n = int(frameNumber)
		s = n % ring.slots
		fields = ring.slotFields[s]
		end = int(fields[END])
		if end != n:
			self.why, self.held = ("replaced" if end > n else "not_yet"), end
			return None
		_Acquire() # end read before the region
		np.copyto(self.out, self.views[s])
		_Acquire() # and the region before begin
		begin = int(fields[BEGIN])
		if begin != n:
			self.why, self.held = "replaced_while_read", begin
			return None
		self.why, self.held = None, n
		return self.out

	def Close(self):
		# Before its ring closes: shared memory can't close while views into it are open
		self.views = self.out = None


# The frames a camera sends for each pixelFormatInput, as far as it says:
# channels per pixel (of uint8). Others are learned from the first frame.
CHANNELS = {"gray": 1, "bayer_bggr8": 1, "bayer_rggb8": 1, "bayer_gbrg8": 1, "bayer_grbg8": 1,
	"rgb24": 3, "bgr24": 3}


def Processes(readers):
	"""
	campy-acquire's processes, as its cameras' feeds say them (their
	descriptions' pid and parent_pid): each camera process, and the main one.
	Empty from a campy from before they said them.
	"""
	pids = set()
	for reader in readers:
		try:
			d = strictjson.loads(reader.Description() or "{}")
			pids.update(int(d[k]) for k in ("pid", "parent_pid") if d.get(k))
		except (ValueError, TypeError, AttributeError):
			continue
	return sorted(pids)


class Feed:
	"""
	A camera process's live feed (liveFeed): its ring, made as the camera
	starts grabbing (Prepare), from the frame size it opened with, or else
	from the first frame; and written with every frame. A frame of another
	size or type makes a new ring of its size. Whatever goes wrong is said
	once, and the feed stops; the recording goes on.
	"""

	def __init__(self, cam_params, say=print):
		self.on = bool(cam_params.get("liveFeed", False)) or os.environ.get(FEED_ENV) == "1"
		self.cameraName = cam_params.get("cameraName", "")
		self.name = RingName(str(cam_params.get("liveFeedName", DEFAULT_NAME)), cam_params.get("n_cam", 0))
		self.slots = int(cam_params.get("liveFeedSlots", DEFAULT_SLOTS))
		self.frameRate = float(cam_params.get("frameRate", 0) or 0)
		self.camera = int(cam_params.get("n_cam", 0))
		# The camera's folder in the recording, said in the ring's description: where the recording is
		folder = cam_params.get("videoFolder")
		self.folder = os.path.abspath(os.path.join(str(folder), str(self.cameraName))) if folder else None
		# What the camera sends (pixelFormatInput), said in the description too: campy-live-view demosaics Bayer frames
		self.pixelFormat = str(cam_params.get("pixelFormatInput", "") or "")
		# Whether it takes a frame at each trigger pulse (as unicam.Triggered): campy-acquire's recording watch says
		# when such a camera is slow, so campy-watch does not
		self.triggered = str(cam_params.get("cameraTrigger", "None")) != "None" and cam_params.get("cameraMake") != "ratcam"
		self.say = say
		self.writer = None

	def Prepare(self, cam_params):
		# The ring, before the first frame, when the camera says what it sends
		channels = CHANNELS.get(str(cam_params.get("pixelFormatInput")))
		if not self.on or channels is None:
			return
		self._Do(lambda: self._Make((int(cam_params["frameHeight"]), int(cam_params["frameWidth"]), channels),
			np.uint8), "as it started")

	def Description(self):
		# The ring's: the camera's folder, and the processes that record it (this camera process, and campy-acquire's
		# main one, its parent), for campy-live and campy-live-view to put on the efficiency cores (campy/cpus.py);
		# and the camera's pixel format (pixelFormatInput: gray, bayer_rggb8, rgb24...), for campy-live-view's colours;
		# and whether it is triggered, for campy-watch
		description = {"kind": CAMERA_KIND, "pid": os.getpid(), "parent_pid": os.getppid()}
		if self.pixelFormat:
			description["pixelFormat"] = self.pixelFormat
		if self.triggered:
			description["triggered"] = True
		if self.folder and len(self.folder.encode("utf-8")) < DESCRIPTION_BYTES - 200:
			description["folder"] = self.folder # a path of over 3 kB: said nowhere rather than cut
		return strictjson.dumps(description)

	def _Make(self, shape, dtype):
		self.Close()
		self.writer = RingWriter(self.name, shape, dtype, self.slots, self.frameRate, self.camera, self.cameraName,
			self.Description())
		self.say("{}: live feed in shared memory {} ({} slots of {}x{}x{} {}).".format(
			self.cameraName, self.name, self.slots, *(tuple(shape) + (np.dtype(dtype),))))

	def _Do(self, step, when):
		try:
			step()
		except Exception as e:
			self.on = False
			self.say("{}: the live feed stopped, {}: {}. The recording goes on.".format(self.cameraName, when, e))
			self.Close()

	def Lost(self):
		# The camera is gone (unplugged), and campy waits for it (unicam's cameraReconnect): the ring says so to its
		# readers until the camera's next frame
		if self.on and self.writer is not None:
			self._Do(self.writer.Lost, "as its camera was lost")

	def Write(self, img, frameNumber, hostTime, timeStamp):
		if self.on:
			self._Do(lambda: self._Write(img, frameNumber, hostTime, timeStamp), "at frame {}".format(frameNumber))

	def _Write(self, img, frameNumber, hostTime, timeStamp):
		img = np.asarray(img)
		writer = self.writer
		if writer is None or img.dtype != writer.ring.dtype or FrameShape(img) != writer.ring.shape:
			self._Make(FrameShape(img), img.dtype)
		self.writer.Write(img, frameNumber, hostTime, timeStamp)

	def Close(self):
		writer, self.writer = self.writer, None
		if writer is not None:
			try:
				writer.Close()
			except Exception:
				pass


def PixelFormat(reader):
	"""
	The camera's pixel format (pixelFormatInput), as its feed's description
	says it (Feed.Description), or "" from a campy from before it said it.
	"""
	try:
		return str(strictjson.loads(reader.Description() or "{}").get("pixelFormat") or "")
	except (ValueError, AttributeError, TypeError):
		return ""


def Triggered(reader):
	"""
	Whether the camera takes a frame at each trigger pulse, as its feed's
	description says (Feed.Description). False from a campy from before it
	said it.
	"""
	try:
		return bool(strictjson.loads(reader.Description() or "{}").get("triggered"))
	except (ValueError, AttributeError, TypeError):
		return False


def RecordingFolder(readers):
	"""
	The recording's folder: the one the cameras' folders are in, as their
	feeds say (livefeed.Feed's description). None when one does not say (a
	campy from before), or they say different ones.
	"""
	folders = set()
	for reader in readers:
		try:
			folder = strictjson.loads(reader.Description() or "{}").get("folder")
		except (ValueError, AttributeError):
			folder = None
		if not folder:
			return None
		folders.add(os.path.dirname(os.path.normpath(folder)))
	return folders.pop() if len(folders) == 1 else None
