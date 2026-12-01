from setuptools import setup, find_packages

setup(
	name="luc3d-live",
	version="1.0.0",
	description="LUC3D-LIVE: live, closed-loop behavioral neuroscience (live 3D pose tracking for campy's cameras)",
	url="https://github.com/olinesn/LUC3D-LIVE",
	license="MIT",
	packages=find_packages(include=["luc3d_live", "luc3d_live.*"]),
	python_requires=">=3.12",
	install_requires=[
		# campy (github.com/olinesn/campy) writes the cameras' live feed that LUC3D-LIVE reads, and has the shared
		# pieces: the feed and results protocol, the 3D step (pose3d), the clocks, the panel. Install campy first,
		# from its repository (README.md): the "campy" on PyPI is another package, older than 2.9, and pip won't
		# take it in its place
		"campy>=2.9",
		"numpy",
		"opencv-python-headless",
	],
	extras_require={
		# The 3D step and campy-ephys's template matching in numba's compiled loops: the same numbers, faster
		"fast3d": ["numba"],
	},
	entry_points={
		"console_scripts": [
			"campy-live = luc3d_live.live:Main",
			"campy-live-view = luc3d_live.liveview:Main",
			"campy-live-flag = luc3d_live.liveflag:Main",
			"campy-watch = luc3d_live.livewatch:Main",
			"campy-ephys = luc3d_live.ephyslive:Main",
		]
	},
)
