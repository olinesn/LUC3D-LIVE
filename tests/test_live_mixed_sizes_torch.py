"""
Cameras of different sizes through campy-live's models (campy/live.py:
CameraFit in TopDown and FixedCrops): each camera's frame fitted into the
shared frame exactly as sleap-nn's sizematcher fits a frame, and the same
animals found, on each camera's own pixels, by sleap-nn's own top-down
layer and by --fixed-crops (on the CPU, and with a GPU recorded as one CUDA
graph). Needs torch and sleap-nn.
"""
import numpy as np
import pytest

from luc3d_live_pose import live

torch = pytest.importorskip("torch")
pytest.importorskip("sleap_nn")

from test_live_fixed_crops import Sharp # noqa: E402

GPU = torch.cuda.is_available()
needs_gpu = pytest.mark.skipif(not GPU, reason="needs a CUDA (or ROCm) GPU")
MOST = 2


def Model(device, shapes, fit_args=(), fixed=True, graphs=False):
	# As live.Prepare makes it, without its warm-up: the instance model replaced by Sharp before any set (a CUDA
	# graph records the models of its first set)
	text = ",".join("x".join(str(v) for v in s) for s in shapes)
	args = live.ParseArgs(["--model", "random", "--device", device, "--frame-shape", text,
		"--max-instances", str(MOST), "--animals", str(MOST), "--nodes", "6", "--engine", "eager",
		"--fixed-crops", "on" if fixed else "off", "--cuda-graphs", "on" if graphs else "off"] + list(fit_args))
	model = live.MODELS["random"](args, len(shapes), [tuple(s) for s in shapes])
	backend = model.layer.centered_instance_layer.backend
	backend.model = Sharp(6, model.layer.centered_instance_layer.output_stride).to(device)
	raw = (max(s[0] for s in shapes), max(s[1] for s in shapes), shapes[0][2])
	host = live.HostBuffer(True, (len(shapes),) + raw, np.uint8)
	host.array[:] = 0
	return model, host


def Peaks(model, where):
	# The centroid model's output: one peak per (x, y) in where (pixels of the shared frame), the same in every
	# camera's frame
	blobs = model.layer.centroid_layer.backend.model.blobs
	_, _, h, w = blobs.shape
	stride = model.layer.centroid_layer.output_stride / model.layer.centroid_layer.preprocess_config.scale
	yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
	new = torch.zeros(blobs.shape)
	for i, (x, y) in enumerate(where):
		new[:, 0] += (1 - 0.1 * i) * torch.exp(-((xx - x / stride) ** 2 + (yy - y / stride) ** 2) / 8)
	blobs.copy_(new.to(blobs.device))


def Scene(h, w, seed=3):
	# A slope across the frame with noise: each crop's keypoints depend on where it was cut
	rng = np.random.default_rng(seed)
	slope = np.linspace(20, 230, w)[None, :, None]
	return np.clip(slope + rng.normal(0, 15, (h, w, 1)), 0, 255).astype(np.uint8)


def test_each_camera_is_fitted_as_sleap_nns_sizematcher_fits_a_frame():
	# Apply against sleap-nn's own apply_sizematcher, camera by camera: the same pixels, padded with black
	from sleap_nn.data.resizing import apply_sizematcher
	shapes = [(64, 80, 1), (96, 160, 1), (64, 80, 1)]
	fit = live.CameraFit(shapes, (64, 80))
	raw = torch.zeros((3, 96, 160, 1), dtype=torch.uint8)
	rng = np.random.default_rng(0)
	for k, (h, w, _) in enumerate(shapes):
		raw[k, :h, :w] = torch.from_numpy(rng.integers(0, 255, (h, w, 1), dtype=np.uint8))
	out = fit.Apply(raw)
	assert tuple(out.shape) == (3, 64, 80, 1)
	for k, (h, w, _) in enumerate(shapes):
		want, eff = apply_sizematcher(raw[k, :h, :w].permute(2, 0, 1), 64, 80)
		assert eff == pytest.approx(fit.scales[k])
		assert torch.equal(out[k].permute(2, 0, 1), want)


@pytest.mark.parametrize("fixed", [False, True], ids=["sleap-nn", "fixed-crops"])
def test_a_camera_with_twice_the_pixels_gives_twice_the_coordinates(fixed):
	# Camera 1 shows camera 0's scene with twice its pixels (each pixel 2 x 2), at --camera-scale 0.5: fitted, it
	# is about camera 0's frame, so the same animals and keypoints, given back at twice the coordinates (sleap-nn's
	# x * scale convention); camera 2, half camera 0's size, padded: the animal in its black padding is dropped
	shapes = [(128, 160, 1), (256, 320, 1), (64, 80, 1)]
	model, host = Model("cpu", shapes, ["--camera-scale", "1,0.5,1"], fixed=fixed)
	assert model.cameraFit is not None and model.cameraFit.canvas == (128, 160)
	scene = Scene(128, 160)
	views = live.HostViews(host, shapes)
	views[0][...] = scene
	views[1][...] = scene.repeat(2, axis=0).repeat(2, axis=1)
	views[2][...] = scene[:64, :80]
	Peaks(model, [(40.3, 30.2), (120.6, 90.4)]) # the second beyond camera 2's 80 x 64
	r = model.Predict(model.Upload(host.tensor))
	cents = r["centroids"]
	order = np.argsort(cents[0, :, 0])
	# (the peaks as found: integral refinement pulls a broad peak toward its whole pixel, so a few px off)
	assert np.isfinite(cents[0]).all() and np.allclose(cents[0, order], [[40.3, 30.2], [120.6, 90.4]], atol=8)
	assert np.allclose(np.sort(cents[1, :, 0]), 2 * np.sort(cents[0, :, 0]), atol=1.5)
	kept = np.isfinite(cents[2, :, 0])
	assert kept.sum() == 1 and np.allclose(cents[2, kept][0], cents[0, order[0]], atol=0.6)
	# the keypoints too: the same ones found, within 2 px of twice camera 0's (the fitted frame is camera 0's,
	# give or take the resize)
	kp0 = r["keypoints"][0][order]
	kp1 = r["keypoints"][1][np.argsort(cents[1, :, 0])]
	assert np.isfinite(kp0).sum() >= 8 and np.array_equal(np.isfinite(kp0), np.isfinite(kp1))
	assert np.nanmax(np.abs(kp1 - 2 * kp0)) < 2.0
	# camera 2: its one animal's keypoints found (its crop half black: other keypoints than camera 0's), the
	# dropped animal's none
	assert np.isfinite(r["keypoints"][2][kept]).any() and np.isnan(r["keypoints"][2][~kept]).all()


def test_fixed_crops_and_sleap_nns_layer_agree_on_cameras_of_different_sizes():
	shapes = [(128, 160, 1), (192, 256, 1)]
	got = {}
	for fixed in (False, True):
		model, host = Model("cpu", shapes, ["--camera-fit", "pixels"], fixed=fixed)
		views = live.HostViews(host, shapes)
		for k, (h, w, _) in enumerate(shapes):
			views[k][...] = Scene(h, w, seed=k)
		Peaks(model, [(50.2, 40.3), (200.4, 150.1)])
		got[fixed] = model.Predict(model.Upload(host.tensor))
	a, b = got[False], got[True]
	for k in range(2):
		ia, ib = np.argsort(np.nan_to_num(a["centroids"][k, :, 0], nan=1e9)), np.argsort(
			np.nan_to_num(b["centroids"][k, :, 0], nan=1e9))
		assert np.allclose(a["centroids"][k][ia], b["centroids"][k][ib], atol=1e-3, equal_nan=True)
		assert np.allclose(a["keypoints"][k][ia], b["keypoints"][k][ib], atol=1e-3, equal_nan=True)
	# camera 0 (128 x 160) doesn't reach (200, 150): one animal; camera 1, both
	assert np.isfinite(b["centroids"][0, :, 0]).sum() == 1 and np.isfinite(b["centroids"][1, :, 0]).sum() == 2


def test_pixels_takes_a_trained_models_frame_size_out_of_its_frozen_config():
	# sleap-nn's PreprocessConfig is frozen (attrs): --camera-fit pixels puts a copy without max_height and
	# max_width in the centroid layer's place (it stopped campy-live with FrozenInstanceError on the Dell
	# Precision 7875, with the rig's trained models)
	import attrs
	model, _ = Model("cpu", [(64, 80, 1)] * 2)
	layer = model.layer.centroid_layer
	layer.preprocess_config = attrs.evolve(layer.preprocess_config, max_height=64, max_width=80)
	with pytest.raises(attrs.exceptions.FrozenInstanceError):
		layer.preprocess_config.max_height = None
	model.shapes = [(64, 80, 1), (96, 160, 1)]
	fit = model.Fit("pixels", None)
	assert fit is not None and fit.canvas == (96, 160) and not fit.keepsSizematcher
	cfg = layer.preprocess_config
	assert cfg.max_height is None and cfg.max_width is None and cfg.scale == 0.25 and model.shape == (96, 160, 1)


@needs_gpu
def test_cameras_of_different_sizes_in_one_cuda_graph():
	# The fit inside the set's one CUDA graph (--fixed-crops, --cuda-graphs): the same animals and keypoints as
	# sleap-nn's own layer on the same GPU, set after set, the host buffer refilled in place (TensorRT engines:
	# only for trained models, checked with them on the rigs)
	shapes = [(128, 160, 1), (256, 320, 1), (64, 80, 1)]
	plain, plainHost = Model("cuda", shapes, ["--camera-scale", "1,0.5,1"], fixed=False)
	graph, graphHost = Model("cuda", shapes, ["--camera-scale", "1,0.5,1"], graphs=True)
	for seed in range(3):
		scene = Scene(128, 160, seed)
		for host in (plainHost, graphHost):
			views = live.HostViews(host, shapes)
			views[0][...] = scene
			views[1][...] = scene.repeat(2, axis=0).repeat(2, axis=1)
			views[2][...] = scene[:64, :80]
		for model in (plain, graph):
			Peaks(model, [(40.3 + seed, 30.2), (120.6, 90.4 - seed)])
		a = plain.Predict(plain.Upload(plainHost.tensor))
		b = graph.Predict(graph.Upload(graphHost.tensor))
		for k in range(3):
			ia = np.argsort(np.nan_to_num(a["centroids"][k, :, 0], nan=1e9))
			ib = np.argsort(np.nan_to_num(b["centroids"][k, :, 0], nan=1e9))
			assert np.allclose(a["centroids"][k][ia], b["centroids"][k][ib], atol=1e-3, equal_nan=True)
			assert np.allclose(a["keypoints"][k][ia], b["keypoints"][k][ib], atol=1e-3, equal_nan=True)
		assert np.isfinite(b["centroids"][2, :, 0]).sum() == 1 # camera 2's second animal: in its padding
	assert graph.fixed.graph not in (None, False) # recorded, and replayed
