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
source, the parts of the delay, counts, gaps). On the GPU computer: `gpu-sets.csv`, `gpu-events.jsonl`,
`gpu-summary.json` and campy-live's own folder.

## Tests

`tests/remote/test_remote_bridge.py` runs both sides and a stand-in for campy-live on one computer: rows come back
through JPEG and raw with the frames' own pixels and host times; with no GPU side the fallback's rows are published;
through a relay that stalls for 0.5 s and then drops the connection, every frame gets a row within the deadline, in
order, and the GPU side's rows take over again once it reconnects; and through ssh to an sshd of the test's own on
loopback, with the key restricted to the relay, rows come back and the key gets no `-R`, no `-W` and no command.
