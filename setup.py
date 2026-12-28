from setuptools import setup, find_packages

# LUC3D-LIVE's core. The repository holds three more packages, each installed on its own: the contract
# (packages/feeds, luc3d-live-feeds) and the modules (modules/pose, luc3d-live-pose; modules/ephys, luc3d-live-ephys).
setup(
	name="luc3d-live",
	version="1.0.0",
	description="LUC3D-LIVE: live, closed-loop behavioral neuroscience (the supervisor, the live view, the modules' "
		"registry)",
	url="https://github.com/olinesn/LUC3D-LIVE",
	license="MIT",
	packages=find_packages(include=["luc3d_live", "luc3d_live.*"]),
	python_requires=">=3.12",
	install_requires=[
		# The contract: the rings campy, the core and every module talk through
		"luc3d-live-feeds>=1.1", # livefeed.Triggered (campy-watch)
		# campy (github.com/olinesn/campy) for the view's 3D and cage pieces (pose3d, cagegrid, bookmarks) and the
		# alerts (notify). Install campy first, from its repository (README.md): the "campy" on PyPI is another
		# package, older than 2.9, and pip won't take it in its place
		"campy>=2.9",
		# The cameras without their makers' software (github.com/olinesn/aravis-cameras), as campy uses them. By name,
		# not from git: campy installs it from git at its own tag, and pip refuses two different tags of one package.
		# Where campy goes in with --no-deps (the inference environment), install it first from git (README.md)
		"aravis-cameras>=0.1.1",
		"numpy",
		"opencv-python-headless",
	],
	entry_points={
		"console_scripts": [
			"luc3d-live = luc3d_live.cli:Main",
			"campy-live-view = luc3d_live.liveview:Main",
			"campy-live-flag = luc3d_live.liveflag:Main",
			"campy-watch = luc3d_live.livewatch:Main",
		]
	},
)
