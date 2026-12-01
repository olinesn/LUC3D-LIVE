from setuptools import setup, find_packages

setup(
	name="luc3d-live-pose",
	version="1.0.0",
	description="LUC3D-LIVE's pose module: campy-live, SLEAP poses in 2D and 3D from campy's cameras as they record",
	url="https://github.com/olinesn/LUC3D-LIVE",
	license="MIT",
	packages=find_packages(include=["luc3d_live_pose", "luc3d_live_pose.*"]),
	python_requires=">=3.12",
	# torch and sleap-nn are yours to install, for your GPU (README.md). campy for its 3D step (pose3d) and its
	# helpers, installed --no-deps in this environment as before (its camera drivers aren't needed here)
	install_requires=["luc3d-live-feeds", "campy>=2.9", "numpy"],
	extras_require={"fast3d": ["numba"]},
	entry_points={
		"luc3d_live.modules": ["pose = luc3d_live_pose.module:MODULE"],
		"console_scripts": ["campy-live = luc3d_live_pose.live:Main"],
	},
)
