"""Train an isolated Vyas Room MCMC splat without WP1 or WP3 processing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DEPTH_CHECKOUT = Path("/home/utkarsh/r2-wt/depth/spacegen")
GSPLAT_ADAPTER = Path(
    "/home/utkarsh/r2-wt/openings/experiments/mirror-seg-n-depth/splat-adapter/cached_gsplat.py"
)
SOURCE_RUN = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/vyas_room_r2")
OUTPUT = Path(
    "/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/"
    "vyas-room-mcmc-direct-20261128/splat-job"
)


def check_depth_maps(solution, depth_dir: Path) -> dict:
    """Validate frozen WP2 inputs and summarize where raw/fallback depths can contribute."""
    missing_da2 = []
    invalid = []
    raw_frames = 0
    raw_pixels = 0
    fallback_candidate_frames = 0
    fallback_ready_frames = 0
    alignment_path = depth_dir / "alignment.json"
    alignment = json.loads(alignment_path.read_text()) if alignment_path.is_file() else {}
    for image in solution.image_paths:
        da2_path = depth_dir / f"{image.stem}.npy"
        if not da2_path.is_file():
            missing_da2.append(da2_path.name)
            continue
        try:
            da2 = np.load(da2_path, allow_pickle=False)
            if da2.ndim != 2 or not np.isfinite(da2).all() or np.any(da2 < 0):
                raise ValueError("expected finite, non-negative 2D depth")
            if not np.any(da2 > 0):
                raise ValueError("DA2 map has no positive depth")
            mvsa_path = depth_dir / "mvsa" / da2_path.name
            if mvsa_path.is_file():
                mvsa = np.load(mvsa_path, allow_pickle=False)
                if mvsa.shape != da2.shape or mvsa.ndim != 2:
                    raise ValueError("raw MVSAnywhere grid differs from DA2 grid")
                valid = np.isfinite(mvsa) & (mvsa > 0)
                if not np.isfinite(mvsa).all() or np.any(mvsa < 0):
                    raise ValueError("raw MVSAnywhere values must be finite and non-negative")
                if valid.any():
                    raw_frames += 1
                    raw_pixels += int(valid.sum())
                if (~valid).any():
                    fallback_candidate_frames += 1
                    fit = alignment.get(image.stem, {})
                    coefficients = fit.get("tilt") or fit
                    needed = "abcd" if fit.get("tilt") else "ab"
                    if (
                        all(key in coefficients and np.isfinite(coefficients[key]) for key in needed)
                        and coefficients.get("a", 0) > 0
                    ):
                        fallback_ready_frames += 1
        except (OSError, ValueError) as error:
            invalid.append(f"{image.stem}: {error}")
    if missing_da2 or invalid:
        details = "; ".join(missing_da2 + invalid)
        raise ValueError(f"Depth preflight failed: {details}")
    if raw_frames == 0:
        raise ValueError("Depth preflight failed: no valid depth found under depth/mvsa")
    if fallback_candidate_frames and fallback_ready_frames == 0:
        raise ValueError("Depth preflight failed: MVSA holes exist but no aligned DA2 fallback is available")
    return {
        "raw_source": "depth/mvsa",
        "fallback_source": "depth/<stem>.npy + alignment.json",
        "raw_frames": raw_frames,
        "raw_pixels": raw_pixels,
        "fallback_candidate_frames": fallback_candidate_frames,
        "fallback_ready_frames": fallback_ready_frames,
    }


def make_config(steps: int) -> object:
    """Return the WP2-only MCMC configuration; WP3 terms and WP1 scale are disabled."""
    from spacegen.config import SplatConfig

    return SplatConfig(
        steps=steps,
        holdout_every=8,
        depth_fusion=True,
        stereo_source="mvsanywhere",
        planar_prior=False,
        pose_refinement=False,
        scale_regularization_unit="world",
        reflections=False,
        glass_reflectors=False,
        floor_reflector=False,
        carve_reflections=False,
        flatten_weight=0.0,
        depth_normal_weight=0.0,
        depth_spread_weight=0.0,
        depth_seed_points=0,
        mvs_seed_points=0,
        gap_seed_points=0,
        max_gaussians=1_500_000,
    )


def ensure_gsplat_extension() -> dict:
    """Bootstrap and verify the installed or cached gsplat CUDA extension."""
    import importlib.util

    if not GSPLAT_ADAPTER.is_file():
        raise FileNotFoundError(f"gsplat extension adapter missing: {GSPLAT_ADAPTER}")
    spec = importlib.util.spec_from_file_location("vyas_cached_gsplat", GSPLAT_ADAPTER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load gsplat extension adapter: {GSPLAT_ADAPTER}")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    report = adapter.ensure_extension()

    from gsplat.cuda import _backend

    if _backend._C is None:
        raise RuntimeError("gsplat extension bootstrap completed without loading its backend")
    return report


def reserve_output(output: Path) -> None:
    """Atomically claim a new output path before doing any preflight work."""
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(f"Refusing to replace or share existing job output: {output}") from error


def run(output: Path = OUTPUT, steps: int = 30_000, device: str = "cuda:0") -> dict:
    reserve_output(output)
    if str(DEPTH_CHECKOUT / "src") not in sys.path:
        sys.path.insert(0, str(DEPTH_CHECKOUT / "src"))

    # Load gsplat's compiled backend before the trainer or any render path can use it.
    extension_report = ensure_gsplat_extension()

    from spacegen.sfm import load_solution
    from spacegen.splat import train as train_module
    from gsplat.strategy import MCMCStrategy

    del MCMCStrategy

    source = SOURCE_RUN
    solution = load_solution(source / "sfm", source / "frames", min_points=0)
    depth_dir = source / "depth"
    depth_report = check_depth_maps(solution, depth_dir)

    # Keep the trainer's real MVSAnywhere + DA2 fallback prior. Only skip its WP1-derived
    # camera height; world-unit scale regularization remains active.
    train_module._camera_height = lambda cameras, points: None

    every = 8
    validation = [
        i for i, frame in enumerate(solution.frames)
        if frame.get("position", frame["index"]) % every == 0
    ]
    held_out = set(validation)
    training = [i for i in range(len(solution.cameras)) if i not in held_out]
    config = make_config(steps)
    if config.planar_prior or config.pose_refinement or any(
        (config.flatten_weight, config.depth_normal_weight, config.depth_spread_weight)
    ):
        raise ValueError("Pose refinement and WP3 planar/surface terms must stay disabled")
    print(f"Depth sources: {json.dumps(depth_report, sort_keys=True)}")
    print(f"gsplat extension: {json.dumps(extension_report, sort_keys=True)}")
    result = train_module.train_splat(
        solution.cameras,
        solution.image_paths,
        solution.points,
        solution.colors,
        output,
        config,
        depth_dir=depth_dir,
        train_indices=training,
        val_indices=validation,
        reflectors=None,
        device=device,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    result = run(args.output, args.steps, args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
