from setuptools import setup, find_packages

setup(
	name="luc3d-live-remote",
	version="0.1.0",
	description="LUC3D-LIVE's remote module: campy-live on a cluster GPU, its results back on the rig",
	url="https://github.com/olinesn/LUC3D-LIVE",
	license="MIT",
	packages=find_packages(include=["luc3d_live_remote", "luc3d_live_remote.*"]),
	python_requires=">=3.11",
	# The GPU side also needs the pose module (campy-live) in its environment; the stream codecs (camera units,
	# --codec hevc/h264) need campy on the unit (its encoder settings) and ffmpeg 6.1 or newer there, and PyAV on
	# the GPU side to decode
	install_requires=["luc3d-live-feeds", "numpy", "opencv-python-headless", "av"],
	entry_points={
		"luc3d_live.modules": ["remote = luc3d_live_remote.module:MODULE"],
		"console_scripts": ["luc3d-live-remote = luc3d_live_remote.__main__:Main"],
	},
)
