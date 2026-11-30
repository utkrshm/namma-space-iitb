"""Stage adapter for CUDA 3DGS training and selected-depth regularization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .model import GaussianModel, render, save_ply
from .train import train_splat

__all__ = ["GaussianModel", "render", "run", "save_ply", "train_splat"]


def _scene_data(ctx):
    solution = ctx.load_solution()
    # Engine solution objects provide cameras, image_paths, points and colors.
    if not solution.cameras:
        raise ValueError("training requires registered SfM cameras")
    if len(solution.cameras) != len(solution.image_paths):
        raise ValueError("SfM camera and image path counts differ")
    if len(solution.points) == 0:
        raise ValueError("training requires SfM points to initialize Gaussians")
    return solution


def run(ctx) -> None:
    """Train and publish scene/training/scene.ply and camera metadata."""
    config = ctx.config.get("training", {})
    scene = Path(ctx.output_root)
    output = ctx.stage_dir("training")
    solution = _scene_data(ctx)
    image_paths = [Path(path) for path in solution.image_paths]
    missing = [path for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"training image is missing: {missing[0]}")
    ctx.logger.info("training on %d registered RGB views", len(image_paths))
    depth_root = scene / "depth"
    if float(config.get("depth_weight", 0.06)) > 0 and not (depth_root / "selected").is_dir():
        raise FileNotFoundError(
            f"required selected depth directory is missing: {depth_root / 'selected'}"
        )
    block_config = config.get("blocks", {})
    mode = "blocks" if block_config.get("enabled", False) else config.get("mode", "single")
    if mode not in ("single", "blocks"):
        raise ValueError("training.mode must be 'single' or 'blocks'")
    if mode == "blocks":
        from .partition import train_in_blocks

        model = train_in_blocks(solution, output, config, depth_root, ctx.logger.info)
    else:
        model = train_splat(
            solution.cameras,
            image_paths,
            np.asarray(solution.points),
            np.asarray(solution.colors),
            output,
            config,
            depth_root,
            logger=ctx.logger.info,
        )
    ctx.logger.info("saved trained Gaussian model with %d primitives", model.count)
    manifest = json.loads((output / "manifest.json").read_text())
    manifest["views"] = len(image_paths)
    manifest["source"] = "original RGB frames and solved SfM cameras"
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
