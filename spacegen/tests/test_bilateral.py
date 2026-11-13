"""Bilateral grid trained as in gsplat's example (`SplatConfig.bilateral_gsplat`)."""

import cv2
import numpy as np
import pytest
import torch
from test_cuda import front_cameras, textured_wall

from spacegen.config import SplatConfig
from spacegen.splat.model import render_camera
from spacegen.splat.train import Corrections, bilateral_rate, grid_start, train_splat


def gsplat_total_variation(x: torch.Tensor) -> torch.Tensor:
    """gsplat 1.5.3 examples/lib_bilagrid.py ``total_variation_loss``, transcribed."""
    batch_size = x.shape[0]
    tv = 0
    for i in range(2, len(x.shape)):
        n_res = x.shape[i]
        x1 = x.index_select(i, torch.arange(1, n_res))
        x2 = x.index_select(i, torch.arange(0, n_res - 1))
        count = max(torch.prod(torch.tensor(x1.size()[1:]).float()).item(), 1.0)
        tv += torch.pow(x1 - x2, 2).sum() / count
    return tv / batch_size


def test_grid_variation_is_gsplats_and_constant_grids_stay_constant():
    torch.manual_seed(0)
    corrections = Corrections(5, (4, 8, 8))
    with torch.no_grad():
        corrections.grid.normal_(0, 0.1)
    train = torch.tensor([0, 2, 3])
    expected = gsplat_total_variation(corrections.grid.detach()[train])
    assert corrections.grid_variation(train).item() == pytest.approx(expected.item(), rel=1e-5)

    # Before the grid is let free, every cell gets the same update: it stays one affine map.
    flat = Corrections(5, (4, 8, 8))
    optimizer = torch.optim.Adam([flat.grid], lr=1e-2)
    rgb = torch.rand(16, 16, 3, generator=torch.Generator().manual_seed(1))
    for _ in range(5):
        loss = (flat.apply_colour(2, rgb, constant=True) - rgb * 0.7).square().mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    cells = flat.grid.detach()[2].flatten(1)
    assert cells.abs().max() > 1e-2
    assert (cells - cells[:, :1]).abs().max() < 1e-6
    # A constant grid sliced bilaterally is the same affine map.
    sliced = flat.apply_colour(2, rgb)
    assert torch.allclose(sliced, flat.apply_colour(2, rgb, constant=True), atol=1e-5)


def test_bilateral_rate_schedule():
    config = SplatConfig(steps=10_000, bilateral_grid=(8, 16, 16), bilateral_gsplat=True)
    assert grid_start(config) == 4000
    assert bilateral_rate(config, 3999) == config.appearance_lr
    assert bilateral_rate(config, 4000) == pytest.approx(0.01 * config.bilateral_lr)
    assert bilateral_rate(config, 5000) == pytest.approx(config.bilateral_lr * 0.01 ** (1 / 6))
    assert bilateral_rate(config, 10_000) == pytest.approx(0.01 * config.bilateral_lr)
    assert grid_start(SplatConfig(resolution_schedule=((0, 2),))) == 0


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_gsplat_grid_trains_smooth_and_recovers_the_wall(tmp_path):
    """With local tone mapping in a third of the images, the gsplat-style grid recovers
    the wall on held-out views, is free after the full-resolution switch, and is far
    smoother than a grid trained by the earlier rule."""
    truth = textured_wall()
    cameras = front_cameras(30)
    paths = []
    for number, camera in enumerate(cameras):
        with torch.no_grad():
            rgb, _, _, _ = render_camera(truth, camera)
        if number % 3 == 0:
            rgb = rgb + 0.15 * rgb.clamp(0, 1) ** 2
        path = tmp_path / f"{camera.name}.png"
        cv2.imwrite(str(path), (rgb.clamp(0, 1) * 255).round().byte().cpu().numpy()[..., ::-1])
        paths.append(path)
    rng = np.random.default_rng(0)
    points = np.c_[rng.uniform(-1, 1, 400), rng.normal(0, 0.02, 400), rng.uniform(0, 2, 400)]
    train = [i for i in range(30) if i % 5]
    val = [i for i in range(30) if i % 5 == 0 and i % 3]

    def run(name, gsplat):
        config = SplatConfig(
            steps=1500,
            max_gaussians=20_000,
            resolution_schedule=((0, 2), (500, 1)),
            holdout_every=0,
            pose_refinement=False,
            appearance=True,
            bilateral_grid=(4, 8, 8),
            bilateral_gsplat=gsplat,
            depth_prior_weight=0.0,
            refine_stop=1200,
            evaluate_every=10**9,
            checkpoint_every=10**9,
            log_every=500,
        )
        metrics = train_splat(
            cameras,
            paths,
            points.astype(np.float32),
            np.full((400, 3), 0.5, np.float32),
            tmp_path / name,
            config,
            train_indices=train,
            val_indices=val,
            log=lambda _: None,
        )
        state = torch.load(tmp_path / name / "checkpoint.pt", weights_only=True)["corrections"]
        corrections = Corrections.for_state(state)
        corrections.load_state_dict(state)
        return metrics, corrections

    new, smooth = run("gsplat", True)
    _, legacy = run("legacy", False)
    assert new["val"]["psnr"] > 24, new["val"]
    chosen = torch.tensor(train)
    cells = smooth.grid.detach()[chosen].flatten(2)
    assert (cells - cells[..., :1]).abs().max() > 1e-4  # free after step 500
    variation = smooth.grid_variation(chosen).item()
    assert variation < 0.2 * legacy.grid_variation(chosen).item()
