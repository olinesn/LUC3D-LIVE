# luc3d-live-feeds: the contract

The shared-memory rings that campy, LUC3D-LIVE and every live module talk through: the cameras' frames (`livefeed`),
a module's results (`liveresults`), the checks on them (`livehealth`), the host clock (`clock`), and how a module
describes itself (`modules`). numpy only, so any module's environment can install it.

campy depends on this package and on nothing else of LUC3D-LIVE: `campy.livefeed`, `campy.liveresults`,
`campy.livehealth`, `campy.clock` and `campy.strictjson` are these modules under campy's old names.

```bash
pip install "luc3d-live-feeds @ git+https://github.com/olinesn/LUC3D-LIVE.git#subdirectory=packages/feeds"
```

`CONTRACT_VERSION` (in `luc3d_feeds/__init__.py`) is (major, minor). The major number is the rings' layout version;
change it, and every reader, campy and each module, needs the new package.
