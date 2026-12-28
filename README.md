<p align="center">
  <img src="assets/logo/lucid-live-wordmark@2x.png" alt="LUC3D-LIVE" width="382">
</p>

<p align="center"><b>Live, closed-loop behavioral neuroscience.</b></p>

LUC3D-LIVE tracks animals in 3D while they are being recorded. It is the live
companion to [LUC3D](https://github.com/talmolab/luc3d), the 3D pose annotation app.

[campy](https://github.com/olinesn/campy) records the cameras and hands every
frame to LUC3D-LIVE through shared memory, as it arrives. LUC3D-LIVE then:

- finds each animal's body parts in every camera with SLEAP models (sleap-nn),
  on the GPU, a few milliseconds per set of frames;
- puts them together in 3D from the cameras' calibration, and keeps track of
  which animal is which;
- shows the cameras and the tracking in one window as they record;
- writes everything to a log, and shares its results as they come. Closed-loop
  outputs (campy-rules) and the recording panel use them to act on what the
  animals do, within a known delay.

It also reads a Neuropixels probe live from SpikeGLX, and sorts spikes as they
come in (`campy-ephys`).

## How it fits together

LUC3D-LIVE is a platform: each kind of live work is a **module**, a program of its own in an environment of its own
(CUDA and sleap-nn for poses, SpikeGLX's for ephys), and one crashing stops nothing else. They talk only through
shared-memory rings: campy's cameras in, each module's results out. One repository, five packages:

| Folder | Package | What it is |
|---|---|---|
| `packages/feeds` | `luc3d-live-feeds` (`luc3d_feeds`) | **The contract**: the rings (`livefeed`, `liveresults`), their health checks, the host clock, and how a module describes itself. numpy only. campy depends on it and on nothing else here, so campy records without LUC3D-LIVE |
| `.` | `luc3d-live` (`luc3d_live`) | **The core**: the supervisor (`luc3d-live run`), the modules' registry, the live view, alerts, the frames to label next |
| `modules/pose` | `luc3d-live-pose` (`luc3d_live_pose`) | **Pose**: campy-live, SLEAP poses in 2D and 3D |
| `modules/ephys` | `luc3d-live-ephys` (`luc3d_live_ephys`) | **Ephys**: campy-ephys, a Neuropixels probe from SpikeGLX, with a live sorter |
| `modules/remote` | `luc3d-live-remote` (`luc3d_live_remote`) | **Remote**: campy-live on a GPU in another computer (a cluster node), its rows published on the rig, with the rig's own GPU as the fallback; or one GPU for several camera units (small computers with a camera or two each), their cameras as low-latency video streams |

`modules/usv` (DAS and Vocalocator) and `modules/photometry` are next: their READMEs say what they will read and
publish. A module says what it is through an entry point in the `luc3d_live.modules` group
(`packages/feeds/luc3d_feeds/modules.py`), and the contract's version (`CONTRACT_VERSION`) is checked before the
supervisor starts it.

## The commands

| Command | Package | What it does |
|---|---|---|
| `campy-live` | pose | Tracks the cameras' frames live: SLEAP inference, then 3D and identities |
| `campy-live-view` | core | One window for every camera, with the tracking drawn on top |
| `campy-live-flag` | core | After a recording, picks the moments campy-live probably got wrong, to label next |
| `campy-watch` | core | Watches the cameras and the tracking, and sends alerts when they go wrong |
| `campy-ephys` | ephys | Live ephys from SpikeGLX: the signal, threshold spikes, and a sorter trained on a Kilosort 4 sort |
| `luc3d-live-remote` | remote | `rig` and `gpu`: campy-live on another computer's GPU, through an SSH tunnel; `replay`: recorded videos into camera rings at their frame rate |
| `luc3d-live` | core | `modules` (what's installed here), `check`, `register` (once per environment), `run` (the supervisor) |

The commands keep the names they had in campy, so rig profiles, launchers and the campy-session panel work
unchanged.

## Installing

Install the contract, then campy, from their repositories (the `campy` package on PyPI is a different one), then
the core and the modules this environment runs:

```bash
git clone https://github.com/olinesn/LUC3D-LIVE.git
git clone https://github.com/olinesn/campy.git
pip install -e ./LUC3D-LIVE/packages/feeds
pip install -e ./campy
pip install -e ./LUC3D-LIVE -e ./LUC3D-LIVE/modules/pose      # the inference environment
pip install -e ./LUC3D-LIVE/modules/ephys                      # where campy-ephys runs
pip install -e ./LUC3D-LIVE/modules/remote                     # campy-live on another computer's GPU: both computers
luc3d-live register                                            # once in each environment with modules
```

The core needs [aravis-cameras](https://github.com/olinesn/aravis-cameras), the library campy reads FLIR cameras
with through open-source Aravis (no Spinnaker needed). campy installs it from git; it isn't on PyPI.

In the inference environment, install campy with `--no-deps` (its camera drivers aren't needed there), and PyTorch
and sleap-nn for your GPU (NVIDIA CUDA, AMD ROCm, Intel XPU or a Jetson). campy's
[live tracking guide](https://github.com/olinesn/campy/blob/dev/docs/live-tracking.md) covers the two environments
and each kind of GPU. Since campy's requirements aren't installed there, install aravis-cameras before the core, at
the tag campy's `setup.py` names:

```bash
pip install "aravis-cameras @ git+https://github.com/olinesn/aravis-cameras@v0.1.4"
```

## Documentation

For now the guides are still in campy's wiki:

- [Live tracking](https://github.com/olinesn/campy/blob/dev/docs/live-tracking.md): `campy-live`, the models, speed on each rig, 3D
- [The live view](https://github.com/olinesn/campy/blob/dev/docs/live-view.md): `campy-live-view` and its keys
- [Live ephys](https://github.com/olinesn/campy/blob/dev/docs/live-ephys.md): `campy-ephys`

## Development

The tests use campy's test set-up and helpers, from the campy checkout you
installed (`tests/conftest.py`):

```bash
pip install pytest pytest-xdist hypothesis==6.170.24 sleap-io numba
python -m pytest -n 4 tests
```

The tests cover all five packages, so install all five.

The code moved here from campy with its history (`git log` goes back to campy-live's
first commit). Pull request numbers in older commit messages are campy's
(`olinesn/campy#123`).

## License

MIT (see [LICENSE](LICENSE)), as campy.
