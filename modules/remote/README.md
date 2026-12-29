# Remote module: campy-live on a GPU somewhere else

Runs campy-live on a GPU that isn't in the rig's computer (a shared cluster's node, a server down the hall) and
publishes its rows on the rig as if it ran there: `<feed>-results`, in campy-live's own layout, so campy-live-view,
the rules and the panel read it unchanged. A campy-live on the rig's own GPU can stand by: a frame whose remote row is
late gets its row instead.

```
rig computer                                              GPU computer
campy ──rings──▶ rig side ──JPEG sets──▶ (SSH tunnel) ──▶ GPU side ──rings──▶ campy-live
                     │   ◀──────────── rows ─────────────────┘   ◀──results ring──┘
                     ▼
            <feed>-results  ◀── fallback: campy-live here (--fallback-results)
```

- **Rig side** (`luc3d-live-remote rig`): reads the camera rings, encodes each newest whole set (JPEG, or raw), sends
  it, and publishes the rows that come back. Like campy-live it never queues: a set that comes while `--in-flight`
  sets are still on their way is skipped and counted. It listens on its own `127.0.0.1` only.
- **GPU side** (`luc3d-live-remote gpu`): starts campy-live at once (models loaded and warmed before the recording),
  connects to the rig side, writes the frames into camera rings there with the rig's frame numbers and host times,
  and sends each row campy-live makes back. It reconnects by itself, and ends at `--until` or when the rig's
  recording ends.
- **Replay** (`luc3d-live-remote replay`): plays recorded videos into camera rings at their frame rate, for testing
  the whole chain before any live session.

## Through a firewall that passes only SSH

The GPU side dials out: `--ssh user@rig` runs `ssh` to the rig, and the rig's sshd runs the relay
(`luc3d-live-remote relay`) as the key's forced command, joining the session to the rig side's `127.0.0.1:47400`.
Neither computer opens a port. On the rig, accept the job's key for the relay and nothing else
(`~/.ssh/authorized_keys`; on Windows, for an administrator, `C:\ProgramData\ssh\administrators_authorized_keys`),
with the full path of a Python that has this module:

```
from="<address the GPU computers connect from>",restrict,command="/path/to/python -m luc3d_live_remote relay 47400" ssh-ed25519 AAAA... luc3d-live-remote
```

`from=` makes a copied key useless anywhere else: take the address from the rig's sshd log of a first connection
(a cluster's nodes usually reach the campus through one outbound address).

`restrict` turns off every kind of forwarding, and the forced command runs instead of whatever the client asks: the key can't
open a shell, run another command, or forward a port either way. The relay goes only to the port the line names, and
reads nothing from the GPU side until the rig side has spoken first. (Port forwarding with `permitopen` would also let
the key's holder listen on the rig's loopback with `-R`: `permitlisten` narrows that to one port, but can't close it.)

## Running it

On the GPU computer, before the session (a batch job that starts before it and ends after it):

```bash
luc3d-live-remote gpu --ssh user@rig --key ~/.ssh/luc3d_remote --cameras 8 --until 18:00 --out remote-logs \
  -- --model sleap --centroid <centroid model> --instance <instance model> --calibration <calibration.toml> \
     --animals 2 --frame-shape 1024x1280x1
```

On the rig, beside campy (with a lighter campy-live on the rig's GPU as the fallback, if it has one):

```bash
campy-live --rings live-0,live-1,... --name live-local ...                  # optional fallback
luc3d-live-remote rig --feed live --cameras 8 --fallback-results live-local-results --calibration <calibration.toml>
```

Both sides take the same campy-live outputs: the fallback must be started with the same cameras, animals, skeleton
and 3D (or none), or its rows are counted and not published (one ring, one row layout).

## Camera units: several small computers into one GPU

A rig with no GPU can be built from camera units: each a small Linux computer (a PoE single-board computer) with its
own camera or two, every unit's cameras triggered together. Each unit runs the rig side on its own cameras with a
video stream codec, and one GPU side (a lab server, or a cluster job) takes them all:

```
unit 1: campy ──rings──▶ rig side ──HEVC──┐
unit 2: campy ──rings──▶ rig side ──HEVC──┼──▶ GPU side ──rings──▶ campy-live (all cameras) ──▶ rows to every unit
unit 3: ...                               ┘
```

- **Streams, not pictures** (`--codec hevc` or `h264`): each camera is one low-latency video stream (`stream.py`), about
  35 times fewer bytes than JPEG, for units on a shared network. No B-frames and no lookahead: each frame's packet comes
  back from the encoder as soon as it has the frame, and the GPU side decodes it as soon as it has the packet. Each new
  connection starts new encoders, so its first frame is a keyframe; `--keyint` (3600, once a minute at 60 fps) adds one
  every so many frames. Once a second, the keyframes made the slowest 1 % of the rows that came back ~9 ms later. TCP
  delivers every packet in order, so a decoder needs none sooner; but a packet lost on the way holds back everything
  behind it until it is sent again, and the sets skipped meanwhile get no row (`every_frame`, under Logs).
- **The encoder is campy's own**, as a recording on that computer encodes: ffmpeg with campy's settings
  (`campy.writer.EncoderArgs`: libx265 on the CPU, `--gpu-make vaapi` for AMD and Intel graphics and VA-API boards,
  `nvidia`, ...), or on a Jetson GStreamer (`--encoder gst`), made low-latency. On a Jetson each gray frame goes
  into the encoder as NV12 by default (`--gst-path nv12`, its gray levels as Y), at the quantizer campy's chain
  would use; `--gst-path campy` runs campy's own chain for it (`JetsonEncoderArgs`), as a recording encodes, which
  takes longer. Frames stay full range: the GPU side's frames are the cameras' own gray levels. Needs ffmpeg 6.1 or
  newer on the unit, and PyAV on the GPU side. On an ARM unit, libx265 4.x runs in plain C (`asm=0`), because its
  ARM assembly gives wrong frames (a block that turns from white to black stays white); that is several times
  slower, so an ARM unit should encode on its hardware.
- **A Jetson's encoder slows down when it has little to do**, and 2 cameras are little: a Jetson AGX Orin's then runs
  at about 195 of its 998 MHz, and each frame waits for it. So beside a Jetson's own encoder the rig side also encodes
  blank 256 x 256 pictures without a pause while the GPU side is connected (`gst_awake.py`), which brings the clock to
  about 415 MHz: a set in to its packets out 8.2 ms median and 8.9 ms p99, against 14.4 and 17.1 ms, with the same
  pictures, for about 1 W more and about 0.6 of a CPU core. A recording on the same Jetson doesn't make it needless:
  with campy's recorder encoding the 2 cameras too, 99.6 % of the frames had their row within 35 ms with it and 91.5 %
  without, and the recordings were whole. `--gst-awake 0` turns it off; `--gst-awake 1280` gives 6.0 and 6.9 ms for
  about 3.4 W more. No setting of the encoder's own did this. If it ends by itself, the cameras' streams go on,
  slower, and the logs say so (`awake stream ended`; `awake_ended` in `rig-summary.json`).
- **Sets go into the encoders while earlier ones encode** (`--encode-depth`, 3): a set is sent once all its
  cameras' packets are out, and the next sets go in meanwhile, so an encoder slower than a frame interval still keeps
  the cameras' rate (a Jetson's takes 14-20 ms a 1280 x 1024 frame, and keeps 60 fps for 2 cameras this way). A set
  that comes while the encoders hold that many is skipped and counted, as with `--in-flight`. No packets for
  `--encode-timeout-ms` (5000): new encoders.
- **One clock**: campy-live pairs the cameras' frames by host time, and each unit has its own clock. The GPU side
  learns each unit's offset from its own clock (the PING/PONG with the shortest round trip of the last 40) and writes
  each frame's host time on its own clock; each row goes back with that offset, so the unit publishes it on its own
  clock. Frame numbers need not agree across units: each row is matched to the unit's own set by its first camera's
  frame number (`cam_frame`). The units' triggers must fire together (a shared trigger, or PTP-scheduled pulses):
  that is not this module's.
- **A unit that drops out**: campy-live leaves its cameras out of the sets after `--stall-ms`, and the other units'
  results keep coming. Give campy-live a short one for units (`-- --stall-ms 50`; the default, 1 s, is for cameras
  that write their rings on the same computer). It takes them back when their frames come again.
- **Camera names** must differ across units: a unit whose cameras' names another unit has is refused, and told why.

On each unit:

```bash
luc3d-live-remote rig --feed live --cameras 2 --codec hevc --gpu-make vaapi --quality 26 --unit-name unit3 \
  --listen 0.0.0.0:47400        # or 127.0.0.1:47400 behind the relay
```

On the GPU computer, the units in camera order (`#2`: that unit's cameras):

```bash
luc3d-live-remote gpu --unit tcp:unit1:47400#2 --unit tcp:unit2:47400#2 --unit ssh:user@unit3#2 --cameras 6 \
  --key ~/.ssh/luc3d_remote --until 18:00 --out remote-logs -- --stall-ms 50 --model sleap ...
```

To check a setup end to end, `replay --stamp` writes each frame's number into its top-left corner and
`gpu --check-stamps` reads it back after decoding. To play on several units as one trigger would, one replay leads
(`replay --lead <this unit's address>:47401`) and the others follow it (`replay --follow <that address>:47401`): they
start together and keep to its clock (UDP). `--start-at <unix time>` only starts them together, and only as well as the
computers' own clocks agree.

## When the link fails

| What happens | What the rig publishes | What is logged |
|---|---|---|
| A remote row is later than `--deadline-ms` (50) after its set's last frame | the fallback's row for that frame | the row as late (`rig-rows.csv`) |
| No remote row on time for `--switch-ms` (100), or the connection drops | the fallback's rows as they come | a `switch` event |
| `--recover-sets` (30) remote rows in a row on time again | the remote rows | a `switch` event |
| No fallback | the remote rows whenever they come | each `gap` longer than `--gap-frames` (2.5) frames |
| The GPU job is preempted or ends | the fallback's rows (the rig side keeps listening; a new job connects) | `no connection` |

Logs, on the rig (`--out`): `rig-sets.csv` (each set sent: read, encoded, sent, acknowledged), `rig-rows.csv` (each row
received, from either source, published or not), `rig-events.jsonl` and `rig-summary.json` (latency percentiles per
source, the parts of the delay, counts, gaps; on a unit also `set_to_row_ms`, from the set's last frame on any unit).
Those percentiles are of the rows that came back. `every_frame` in `rig-summary.json` counts every frame the cameras
gave: how many were sent, came back, came back from every camera and did so within `--deadline-ms`, the longest pause
between rows, and the delay's percentiles with each frame that has no row, or a row without some camera, as a miss
(null when a percentile falls on a miss).
On the GPU computer: `gpu-sets.csv`, `gpu-events.jsonl`, `gpu-summary.json` (with units: each unit's counts, decode
times and clock offset) and campy-live's own folder.

Each log is written by a thread of its own, so a slow disk delays no row: the lines wait in memory and get to the file
once the disk takes them. Normally a CSV's line is in the file within about a second, an event at once, and every line
when the program ends. A full disk costs log lines (said once on the console), not rows.

## Tests

`tests/remote/test_remote_bridge.py` runs both sides and a stand-in for campy-live on one computer: rows come back
through JPEG and raw with the frames' own pixels and host times; with no GPU side the fallback's rows are published;
through a relay that stalls for 0.5 s and then drops the connection, every frame gets a row within the deadline, in
order, and the GPU side's rows take over again once it reconnects; and through ssh to an sshd of the test's own on
loopback, with the key restricted to the relay, rows come back and the key gets no `-R`, no `-W` and no command.

`tests/remote/test_remote_logs.py` blocks the disk under each log: every row, ACK and set still goes through, and every
line is in the file once the disk is back.

`tests/remote/test_remote_units.py` runs two units, each with its own cameras, frame numbers and a clock 300 ms ahead
or 250 ms behind, into one GPU side, with a stand-in for campy-live that pairs the cameras by host time: each unit's
clock is learnt, every stamped frame number reads back after decoding, the sets pair across units, each unit's rows
come back matched to its own sets and on its own clock, a unit whose connection is cut comes back with new streams,
and two units with the same camera names are refused. The stream codecs on their own: one packet a frame, each
decoded from its own packet, a keyframe at each start (on a Jetson, both `--gst-path`s, and a coarser quality
giving a smaller stream on each, and the `--gst-awake` stream raising the encoder's clock while the cameras'
streams stay the same bytes). `tests/test_live_stall_ms.py`:
campy-live leaves out a unit held for 300 ms after `--stall-ms 50`, and with the default waits the whole 300 ms.

For measurements, not tests: `tests/remote/unit_rows.py` counts a finished run again from its logs, over every frame,
and splits each set's acknowledgement into the way there, the decoding and the way back. `tests/remote/encode_latency.py` times a unit's encoders frame in to packet out as
`rig.py` feeds them (pipelined, at the cameras' rate) and compares the decoded frames with the originals, for
several encoder settings in turn. `tests/remote/encode_replay.py` encodes the replay's frames as a unit's streams (every
camera at once, at a set's pace) at several qualities and times it; the replay plays those streams back
(`--videos <camera>.hevc`). `tests/remote/bench_decoders.py` times the GPU side's decoders, one camera alone against
every camera at once.
