from setuptools import setup, find_packages

setup(
	name="luc3d-live-ephys",
	version="1.0.0",
	description="LUC3D-LIVE's ephys module: campy-ephys, a Neuropixels probe from SpikeGLX, live",
	url="https://github.com/olinesn/LUC3D-LIVE",
	license="MIT",
	packages=find_packages(include=["luc3d_live_ephys", "luc3d_live_ephys.*"]),
	python_requires=">=3.11",
	# campy for its SpikeGLX reader (campy.spikeglx) and Ctrl-C handling, as the panel that starts it has
	install_requires=["luc3d-live-feeds", "campy>=2.9", "numpy"],
	extras_require={"fast": ["numba"]},
	entry_points={
		"luc3d_live.modules": ["ephys = luc3d_live_ephys.module:MODULE"],
		"console_scripts": ["campy-ephys = luc3d_live_ephys.ephyslive:Main"],
	},
)
