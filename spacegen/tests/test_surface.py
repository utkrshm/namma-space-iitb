"""Surface model (`spacegen.splat.surface`): disc normals, flattening, depth–normal
consistency and the depth-spread term, on real renders (gsplat on the GPU, the PyTorch
rasteriser on the CPU) and real short trainings of synthetic walls. Seeded throughout."""

import math

import cv2
import numpy as np
import pytest
import torch

from spacegen.config import SplatConfig
from spacegen.contracts import Camera, look_at
from spacegen.splat.model import SH_C0, GaussianModel, load_ply, render_camera
from spacegen.splat.surface import (
    flatten_penalty,
    gaussian_normals,
    quaternion_matrix,
    ramp,
    render_surface,
)
from spacegen.splat.train import textureless_weight, train_splat

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def textured_wall(device, count=60, offset=0.0, opacity_logit=4.0) -> GaussianModel:
    """A 2 × 2 wall in the x-z plane at y = ``offset``: flat discs (thin along y) with a
    checker pattern fine enough that a misplaced surface shows in other views."""
    u, v = np.meshgrid(np.linspace(-1, 1, count), np.linspace(-1, 1, count))
    means = np.stack((u.ravel(), np.full(u.size, offset), v.ravel() + 1), axis=1)
    checker = ((np.floor(u * 6) + np.floor(v * 6)) % 2).ravel()
    colours = np.stack((0.2 + 0.6 * checker, 0.3 + 0.2 * (1 - checker), 0.5 * np.ones(u.size)), 1)
    spacing = 2 / (count - 1)
    scales = np.log(np.tile([spacing * 0.7, spacing * 0.05, spacing * 0.7], (u.size, 1)))
    tensors = {
        "means": torch.tensor(means, dtype=torch.float32),
        "scales": torch.tensor(scales, dtype=torch.float32),
        "quats": torch.tensor(np.tile([1.0, 0, 0, 0], (u.size, 1)), dtype=torch.float32),
        "opacities": torch.full((u.size,), opacity_logit),
        "sh0": torch.tensor((colours - 0.5) / SH_C0, dtype=torch.float32)[:, None],
        "shn": torch.zeros((u.size, 15, 3)),
    }
    return GaussianModel(tensors, 3).to(device)


def camera_at(eye, target=(0, 0, 1), size=(160, 120), name="c") -> Camera:
    width, height = size
    focal = 0.9 * width
    k = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    return Camera(
        name, width, height, k, look_at(np.asarray(eye, float), np.asarray(target, float))
    )


def oblique_cameras(count=30):
    """Cameras 40–65° off the wall's normal, on both sides, at varying heights."""
    cameras = []
    for number in range(count):
        side = 1 if number % 2 else -1
        angle = math.radians(side * (40 + 25 * (number // 2) / (count // 2 - 1)))
        eye = (2.2 * math.sin(angle), -2.2 * math.cos(angle), 1.0 + 0.3 * math.sin(number))
        target = (0.3 * math.sin(2 * number), 0, 1 + 0.2 * math.cos(3 * number))
        cameras.append(camera_at(eye, target, name=f"{number:03d}"))
    return cameras


def write_views(truth, cameras, folder):
    paths = []
    for camera in cameras:
        with torch.no_grad():
            rgb, _, _, _ = render_camera(truth, camera)
        path = folder / f"{camera.name}.png"
        cv2.imwrite(str(path), (rgb.clamp(0, 1) * 255).round().byte().cpu().numpy()[..., ::-1])
        paths.append(path)
    return paths


def short_config(**changes) -> SplatConfig:
    settings = dict(
        steps=1500,
        max_gaussians=20_000,
        resolution_schedule=((0, 1),),
        holdout_every=0,
        pose_refinement=False,
        appearance=False,
        depth_prior_weight=0.0,
        refine_stop=1200,
        evaluate_every=10**9,
        checkpoint_every=10**9,
        log_every=500,
    )
    settings.update(changes)
    return SplatConfig(**settings)


def wall_geometry(model, cameras, indices):
    """Over held-out views, pixels where the wall is rendered (alpha > 0.5): RMS of the
    rendered depth's distance from the true plane y = 0 relative to depth, the median
    angle (degrees) of the rendered disc normals from the wall normal, and the median
    relative depth spread E[z²]/E[z]² − 1."""
    residuals, angles, spreads = [], [], []
    for index in indices:
        camera = cameras[index]
        w2c = torch.tensor(camera.world_to_camera, dtype=torch.float32, device=model.device)
        k = torch.tensor(camera.intrinsics, dtype=torch.float32, device=model.device)
        with torch.no_grad():
            surface = render_surface(model, w2c, k, camera.width, camera.height, "antialiased")
        covered = surface.alpha > 0.5
        ys, xs = torch.meshgrid(
            torch.arange(camera.height, device=k.device, dtype=torch.float32),
            torch.arange(camera.width, device=k.device, dtype=torch.float32),
            indexing="ij",
        )
        z = surface.depth
        local = torch.stack(((xs - k[0, 2]) / k[0, 0] * z, (ys - k[1, 2]) / k[1, 1] * z, z), -1)
        c2w = torch.linalg.inv(w2c)
        world = local @ c2w[:3, :3].T + c2w[:3, 3]
        residuals.append((world[..., 1] / z)[covered])
        wall_normal = torch.tensor([0.0, -1.0, 0.0], device=k.device) @ w2c[:3, :3].T
        cosine = (surface.unit_normals()[covered] @ wall_normal).clamp(-1, 1)
        angles.append(torch.rad2deg(torch.acos(cosine)))
        spread = (surface.depth_squared / z.square().clamp_min(1e-12) - 1).clamp_min(0)
        spreads.append(spread[covered])
    residual = torch.cat(residuals)
    return (
        float(residual.square().mean().sqrt()),
        float(torch.cat(angles).median()),
        float(torch.cat(spreads).median()),
    )


def test_disc_normal_is_the_shortest_axis_facing_the_camera():
    """Against gsplat's own covariance (PyTorch reference): the normal is the covariance's
    eigenvector of the smallest eigenvalue, and it faces the camera."""
    from gsplat.cuda._torch_impl import _quat_scale_to_covar_preci

    generator = torch.Generator().manual_seed(0)
    count = 500
    quats = torch.randn(count, 4, generator=generator)
    log_scales = torch.randn(count, 3, generator=generator)
    params = {
        "means": torch.randn(count, 3, generator=generator) + torch.tensor([0, 0, 6.0]),
        "quats": quats,
        "scales": log_scales,
    }
    world_to_camera = torch.eye(4)
    normals, centres = gaussian_normals(params, world_to_camera)

    covariance, _ = _quat_scale_to_covar_preci(quats, log_scales.exp(), compute_preci=False)
    _, vectors = torch.linalg.eigh(covariance)
    smallest = vectors[..., 0]
    assert torch.allclose(normals.norm(dim=-1), torch.ones(count), atol=1e-5)
    assert ((normals * smallest).sum(-1).abs() > 1 - 1e-4).all()
    assert ((normals * centres).sum(-1) < 0).all()
    rotation = quaternion_matrix(quats)
    identity = torch.eye(3).expand(count, 3, 3)
    assert torch.allclose(rotation @ rotation.transpose(1, 2), identity, atol=1e-5)


def test_flatten_penalty_and_ramp():
    discs = torch.log(torch.tensor([[1.0, 0.01, 1.0], [0.5, 0.5, 0.005]]))
    balls = torch.zeros(4, 3)
    assert flatten_penalty(discs) < 0.02
    assert flatten_penalty(balls) == pytest.approx(1.0)
    discs.requires_grad_(True)
    flatten_penalty(discs).backward()
    # Only the shortest axis is pushed; the disc never widens to look flatter.
    assert discs.grad[0, 1] > 0 and discs.grad[0, 0] == 0 and discs.grad[0, 2] == 0
    assert ramp(0, 1000, 0.1, 0.1) == 0 and ramp(150, 1000, 0.1, 0.1) == pytest.approx(0.5)
    assert ramp(900, 1000, 0.1, 0.1) == 1 and ramp(100, 1000, 0.1, 0.0) == 1


def test_relative_texture_sees_dark_grain():
    """Dark wood: grain of 30% relative contrast at grey 0.12 is blank to the absolute
    gradient rule and textured to the relative one; a bright blank wall is blank to both."""
    columns = torch.arange(64, dtype=torch.float32)
    dark = (0.12 * (1 + 0.3 * torch.sin(columns / 1.5)))[None, :, None].expand(64, 64, 3)
    bright = torch.full((64, 64, 3), 0.8)
    assert textureless_weight(dark, 0.05)[8:-8, 8:-8].mean() > 0.8
    assert textureless_weight(dark, 0.1, relative=True)[8:-8, 8:-8].mean() < 0.2
    assert textureless_weight(bright, 0.1, relative=True).min() > 0.99


def test_surface_pass_matches_on_cpu_and_gpu():
    """The CPU rasteriser renders the same features (normals, z²) as gsplat."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    camera = camera_at((0.6, -2.0, 1.3))
    renders = []
    for device in ("cpu", "cuda:0"):
        wall = textured_wall(device, count=30)
        w2c = torch.tensor(camera.world_to_camera, dtype=torch.float32, device=device)
        k = torch.tensor(camera.intrinsics, dtype=torch.float32, device=device)
        with torch.no_grad():
            renders.append(render_surface(wall, w2c, k, camera.width, camera.height, "classic"))
    cpu, gpu = renders
    covered = gpu.alpha.cpu() > 0.5
    assert covered.float().mean() > 0.3
    for name in ("normals", "depth", "depth_squared", "alpha"):
        a, b = getattr(cpu, name), getattr(gpu, name).cpu()
        assert (a - b)[covered].abs().max() < 1e-3 * max(1.0, float(b.abs().max())), name


@cuda
@pytest.mark.cuda
def test_surface_terms_flatten_an_oblique_wall(tmp_path):
    """A textured wall seen only obliquely, trained from noisy points (±5% of the camera
    distance across the wall): with flat Gaussians and depth–normal consistency the
    rendered depth lies closer to the true plane and the rendered disc normals align
    better with the wall, at no more than 1.2 dB held-out PSNR."""
    truth = textured_wall("cuda:0")
    cameras = oblique_cameras(30)
    paths = write_views(truth, cameras, tmp_path)
    rng = np.random.default_rng(0)
    points = np.c_[rng.uniform(-1, 1, 600), rng.normal(0, 0.1, 600), rng.uniform(0, 2, 600)]
    train = [i for i in range(30) if i % 5]
    val = [i for i in range(30) if i % 5 == 0]

    def run(name, **changes):
        metrics = train_splat(
            cameras,
            paths,
            points.astype(np.float32),
            np.full((len(points), 3), 0.5, np.float32),
            tmp_path / name,
            short_config(**changes),
            train_indices=train,
            val_indices=val,
            log=lambda _: None,
        )
        model = load_ply(tmp_path / name / "scene.ply")
        return metrics["val"]["psnr"], *wall_geometry(model, cameras, val)

    off = run("off")
    on = run(
        "on",
        flatten_weight=0.1,
        flatten_start=0.2,
        depth_normal_weight=0.05,
        depth_normal_start=0.2,
    )
    psnr_off, rms_off, angle_off, _ = off
    psnr_on, rms_on, angle_on, _ = on
    assert rms_on < 0.85 * rms_off, (on, off)
    assert angle_on < 0.85 * angle_off, (on, off)
    # The consistency term trades some photometric fit for geometry (0.6–0.7 dB here).
    assert psnr_on > psnr_off - 1.2, (on, off)


@cuda
@pytest.mark.cuda
def test_depth_spread_collapses_two_layers(tmp_path):
    """A textured wall initialised as two half-transparent copies 0.25 apart (about 10% of
    the camera distance). With the depth-spread term much less depth spread is left along
    the rays, the depth is no further from the wall, and held-out PSNR drops by at most
    0.5 dB. (On a blank wall without a depth prior the term may keep the front layer
    instead: nothing tells it which layer is right.)"""
    truth = textured_wall("cuda:0")
    cameras = oblique_cameras(30)
    paths = write_views(truth, cameras, tmp_path)
    train = [i for i in range(30) if i % 5]
    val = [i for i in range(30) if i % 5 == 0]

    def run(name, **changes):
        layers = GaussianModel.concatenate(
            [
                textured_wall("cuda:0", count=40, offset=0.0, opacity_logit=0.0),
                textured_wall("cuda:0", count=40, offset=-0.25, opacity_logit=0.0),
            ]
        )
        metrics = train_splat(
            cameras,
            paths,
            np.zeros((1, 3), np.float32),
            np.zeros((1, 3), np.float32),
            tmp_path / name,
            short_config(steps=1000, refine_stop=800, **changes),
            train_indices=train,
            val_indices=val,
            initial=layers,
            log=lambda _: None,
        )
        model = load_ply(tmp_path / name / "scene.ply")
        return metrics["val"]["psnr"], *wall_geometry(model, cameras, val)

    off = run("off")
    on = run("on", depth_spread_weight=10.0, depth_spread_start=0.0)
    psnr_off, rms_off, _, spread_off = off
    psnr_on, rms_on, _, spread_on = on
    assert spread_on < 0.6 * spread_off, (on, off)
    assert rms_on < 1.1 * rms_off, (on, off)
    assert psnr_on > psnr_off - 0.5, (on, off)
