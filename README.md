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

## The commands

| Command | What it does |
|---|---|
| `campy-live` | Tracks the cameras' frames live: SLEAP inference, then 3D and identities |
| `campy-live-view` | One window for every camera, with the tracking drawn on top. campy-acquire opens it to show its cameras too |
| `campy-live-flag` | After a recording, picks the moments campy-live probably got wrong, to label next |
| `campy-watch` | Watches the live tracking, and sends alerts when cameras drift apart or tracking is lost |
| `campy-ephys` | Live ephys from SpikeGLX: the signal, threshold spikes, and a sorter trained on a Kilosort 4 sort |

The commands keep the names they had in campy, so existing rig configs,
launchers and the campy-session panel work unchanged.

## Installing

LUC3D-LIVE runs on top of campy, and needs it installed in the same Python
environment, from campy's repository. (The `campy` package on PyPI is a
different one.)

```bash
git clone https://github.com/olinesn/campy.git
git clone https://github.com/olinesn/LUC3D-LIVE.git
pip install -e ./campy
pip install -e ./LUC3D-LIVE
```

Live tracking also needs the inference environment: PyTorch and sleap-nn for
your GPU (NVIDIA CUDA, AMD ROCm, Intel XPU or a Jetson). campy's
[live tracking guide](https://github.com/olinesn/campy/blob/dev/docs/live-tracking.md)
covers the two-environment setup, registering the environment with
`campy-session register-live`, and each kind of GPU.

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

The code moved here from campy with its history (`git log` goes back to campy-live's
first commit). Pull request numbers in older commit messages are campy's
(`olinesn/campy#123`).

## License

MIT (see [LICENSE](LICENSE)), as campy.
