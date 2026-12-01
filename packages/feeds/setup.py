from setuptools import setup, find_packages

setup(
	name="luc3d-live-feeds",
	version="1.0.0",
	description="LUC3D-LIVE's contract: the shared-memory rings campy, LUC3D-LIVE and its modules talk through",
	url="https://github.com/olinesn/LUC3D-LIVE",
	license="MIT",
	packages=find_packages(include=["luc3d_feeds", "luc3d_feeds.*"]),
	python_requires=">=3.11",
	install_requires=["numpy"],
)
