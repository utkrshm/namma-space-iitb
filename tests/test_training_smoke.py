"""Opt-in real gsplat CUDA optimization and TSDF integration on a small RGB-D scene."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src.camera_contracts import Camera
from src.geometry import fuse_rgbd
from src.training.model import render
from src.training.partition import train_in_blocks
from src.training.train import _initial_model, train_splat

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_TRAINING_SMOKE") != "1", reason="opt-in real CUDA/RGB-D smoke"
)


def scene(tmp_path):
    """Analytic textured plane at camera-Z 2; data, not a substitute implementation."""
    selected = tmp_path / "depth" / "selected"
    selected.mkdir(parents=True)
    cameras, paths = [], []
    for index, x in enumerate([-0.1, 0.1]):
        pose = np.eye(4)
        pose[0, 3] = -x
        camera = Camera(
            f"view{index}.png", 32, 32, np.array([[30, 0, 15.5], [0, 30, 15.5], [0, 0, 1]]), pose
        )
        cameras.append(camera)
        rgb = np.full((32, 32, 3), [160, 90, 60], dtype=np.uint8)
        path = tmp_path / camera.name
        Image.fromarray(rgb).save(path)
        paths.append(path)
        np.savez(
            selected / f"{path.stem}.npz",
            depth=np.full((32, 32), 2, np.float32),
            confidence=np.ones((32, 32), np.float32),
        )
    yy, xx = np.meshgrid(np.linspace(-0.8, 0.8, 10), np.linspace(-0.8, 0.8, 10))
    points = np.column_stack([xx.ravel(), yy.ravel(), np.full(100, 2.0)]).astype(np.float32)
    colors = np.tile(np.array([160, 90, 60], np.float32) / 255, (len(points), 1))
    return SimpleNamespace(
        cameras=cameras,
        image_paths=paths,
        points=points,
        colors=colors,
        point_views=[np.array([0, 1]) for _ in points],
    )


def test_real_cuda_optimization_densifies_and_writes_standard_ply(tmp_path):
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    data = scene(tmp_path)
    initial = _initial_model(data.points, data.colors, 100, 0, "cuda")
    before = initial.params["means"].detach().clone()
    rgb, depth, alpha, _ = render(
        initial,
        torch.eye(4, device="cuda"),
        torch.tensor(data.cameras[0].intrinsics, device="cuda").float(),
        32,
        32,
    )
    assert torch.isfinite(rgb).all()
    assert (alpha > 0.1).any()
    torch.testing.assert_close(depth[alpha > 0.1], torch.full_like(depth[alpha > 0.1], 2.0))
    rgb.mean().backward()
    assert initial.params["means"].grad.abs().sum() > 0
    initial.zero_grad(set_to_none=True)
    trained = train_splat(
        data.cameras,
        data.image_paths,
        data.points,
        data.colors,
        tmp_path / "training",
        {
            "steps": 8,
            "sh_degree": 0,
            "gaussian_count": 125,
            "resolution": 32,
            "refine_start": 0,
            "refine_stop": 6,
            "refine_every": 1,
            "noise_lr": 0,
        },
        tmp_path / "depth",
        initial=initial,
    )
    assert 100 < trained.count <= 125
    assert not torch.equal(trained.params["means"][:100], before)
    assert all(torch.isfinite(value).all() for value in trained.params.values())
    from plyfile import PlyData

    assert len(PlyData.read(tmp_path / "training" / "scene.ply")["vertex"]) == trained.count
    assert len(json.loads((tmp_path / "training" / "cameras.json").read_text())) == 2
    report = json.loads((tmp_path / "training" / "manifest.json").read_text())
    assert report["final_loss"] < report["initial_loss"]


def test_real_cuda_render_uses_cached_extension_without_jit():
    """Importing the cached gsplat extension with CUDA_HOME must not run JIT load."""
    assert torch.cuda.is_available()
    script = r"""\
import torch
import torch.utils.cpp_extension as cpp
cpp.load = lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected gsplat JIT"))
cpp._jit_compile = cpp.load
from src.training.raster import ensure_cuda_extension
ensure_cuda_extension()
from gsplat.cuda import _backend
assert _backend._C is not None
assert hasattr(_backend._C, "CameraModelType")
from src.training.model import GaussianModel, render
model = GaussianModel({
    "means": torch.tensor([[0.1, 0., 2.]], device="cuda"),
    "quats": torch.tensor([[1., 0., 0., 0.]], device="cuda"),
    "scales": torch.full((1, 3), -2., device="cuda"),
    "opacities": torch.zeros(1, device="cuda"),
    "sh0": torch.ones(1, 1, 3, device="cuda"),
    "shn": torch.empty(1, 0, 3, device="cuda"),
}, 0)
rgb, depth, alpha, _ = render(
    model, torch.eye(4, device="cuda"),
    torch.tensor([[20., 0., 15.5], [0., 20., 15.5], [0., 0., 1.]], device="cuda"),
    32, 32,
)
assert torch.isfinite(rgb).all() and (alpha > 0).any()
(rgb.mean() + depth.mean()).backward()
torch.cuda.synchronize()
assert model.params["means"].grad.abs().sum() > 0
print("cached extension imported without JIT")
"""
    env = os.environ.copy()
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cached extension imported without JIT" in result.stdout


def test_real_rgbd_fusion_preserves_depth_and_color(tmp_path):
    import open3d as o3d

    data = scene(tmp_path)
    # Exercise real RGB/intrinsic resizing: input RGB/cameras are 64px; depth stays 32px.
    data.cameras = [camera.resized(64, 64) for camera in data.cameras]
    for path in data.image_paths:
        with Image.open(path) as source:
            resized = source.resize((64, 64))
        resized.save(path)
    output = tmp_path / "geometry"
    fuse_rgbd(
        data.cameras,
        data.image_paths,
        tmp_path / "depth",
        output,
        {"voxel_size": 0.06, "truncation": 0.18, "max_depth": 3},
    )
    mesh = o3d.io.read_triangle_mesh(str(output / "mesh.ply"))
    vertices = np.asarray(mesh.vertices)
    assert len(mesh.triangles) > 0
    assert np.max(np.abs(vertices[:, 2] - 2)) < 0.03
    np.testing.assert_allclose(
        np.asarray(mesh.vertex_colors).mean(axis=0), np.array([160, 90, 60]) / 255, atol=0.02
    )
    assert (output / "mesh.glb").stat().st_size > 100


def test_real_blocks_then_joint_training(tmp_path, monkeypatch):
    from plyfile import PlyData

    import src.training.train as training

    make_strategy = training._make_strategy
    strategies = []

    def record_strategy(*args, **kwargs):
        strategy = make_strategy(*args, **kwargs)
        strategies.append(strategy)
        return strategy

    monkeypatch.setattr(training, "_make_strategy", record_strategy)
    data = scene(tmp_path)
    model = train_in_blocks(
        data,
        tmp_path / "training",
        {
            "steps": 2,
            "gaussian_count": 100,
            "sh_degree": 0,
            "resolution": 32,
            "noise_lr": 0,
            "blocks": {"count": 2, "steps": 2},
            "joint": {"steps": 2},
        },
        tmp_path / "depth",
    )
    assert strategies[0] is not None and strategies[1] is not None and strategies[2] is None
    blocks = [
        PlyData.read(tmp_path / "training" / "blocks" / str(i) / "scene.ply") for i in range(2)
    ]
    merged = PlyData.read(tmp_path / "training" / "blocks" / "merged.ply")
    assert model.count == len(merged["vertex"]) == sum(len(block["vertex"]) for block in blocks)
    assert 0 < model.count <= 200
    merged_x = np.asarray(merged["vertex"]["x"])
    assert not np.array_equal(model.params["means"][:, 0].detach().cpu().numpy(), merged_x)
    assert (tmp_path / "training" / "blocks" / "merged.ply").is_file()
    assert len(json.loads((tmp_path / "training" / "cameras.json").read_text())) == 2


def test_real_fixed_count_preserves_low_opacity_gaussians_with_relocation_enabled(tmp_path):
    from plyfile import PlyData

    data = scene(tmp_path)
    initial = _initial_model(data.points, data.colors, 100, 0, "cpu")
    with torch.no_grad():
        initial.params["opacities"].fill_(-8)
    original_count = initial.count
    output = tmp_path / "joint"

    trained = train_splat(
        data.cameras,
        data.image_paths,
        data.points,
        data.colors,
        output,
        {
            "gaussian_count": 200,
            "sh_degree": 0,
            "resolution": 32,
            "depth_weight": 0,
            "mcmc_relocation": True,
            "refine_start": 0,
            "refine_stop": 10,
            "refine_every": 1,
            "min_opacity": 0.005,
        },
        None,
        initial=initial,
        fixed_count=True,
        steps=3,
    )

    assert trained.count == original_count
    vertices = PlyData.read(output / "scene.ply")["vertex"]
    assert len(vertices) == original_count
    assert np.all(vertices["opacity"] < np.log(0.005 / (1 - 0.005)))


def test_real_cuda_pose_and_appearance_refinement(tmp_path):
    """Per-camera pose and colour corrections receive gradients and keep the model finite."""
    assert torch.cuda.is_available()
    data = scene(tmp_path)
    trained = train_splat(
        data.cameras,
        data.image_paths,
        data.points,
        data.colors,
        tmp_path / "training",
        {
            "steps": 20,
            "sh_degree": 0,
            "gaussian_count": 125,
            "resolution": 32,
            "refine_start": 0,
            "refine_stop": 10,
            "refine_every": 2,
            "noise_lr": 0,
            "pose_opt": True,
            "pose_opt_start": 5,
            "pose_opt_lr": 1e-3,
            "appearance_opt": True,
            "appearance_start": 5,
        },
        tmp_path / "depth",
    )
    assert all(torch.isfinite(value).all() for value in trained.params.values())
    rows = json.loads((tmp_path / "training" / "cameras.json").read_text())
    moved = [
        np.abs(np.asarray(row["camera_to_world"]) - camera.camera_to_world).max()
        for row, camera in zip(rows, data.cameras, strict=True)
    ]
    assert 0 < max(moved) < 0.1
    for row in rows:
        rotation = np.asarray(row["camera_to_world"])[:3, :3]
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-4)
