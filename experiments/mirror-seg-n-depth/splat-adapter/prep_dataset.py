"""CPU-only 3DRef preparation for the frozen 250-pixel splat experiment.

Run with the r2/world-planes spacegen environment. See --help for inputs. The
output report is the dataset contract; no labels or reference depths are read.
"""

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from adapter import gray_surface, select_depth

ROOT = Path(__file__).resolve().parents[3]
OPENINGS = ROOT / "outputs/openings"
BASE = OPENINGS / "wp-baseline"
SILICA = OPENINGS / "silica/seq1/splat-all-frames"
SIX = OPENINGS / "silica/seq1/known-pose-mvsa-six"
SANITIZED = OPENINGS / "reflective-splat-mvsa-train-only/depth"
SIX_FILTERED = OPENINGS / "reflective-splat-mvsa-six-train-only"
GRID = (250, 250)
WP2_MODULE = Path("/home/utkarsh/r2-wt/depth/spacegen/src/spacegen/depth_fusion.py")


def paint_reflective(
    rgb, depth, mask, intrinsics, camera_to_world, *, cell_m=0.05, low=169, high=211
):
    """Paint valid surfaces with world grain and invalid surfaces constant gray."""
    valid_surface = mask & np.isfinite(depth) & (depth > 0)
    result = gray_surface(
        rgb,
        depth,
        valid_surface,
        intrinsics,
        camera_to_world,
        cell_m=cell_m,
        low=low,
        high=high,
    )
    constant = mask & ~valid_surface
    result[constant] = high if (low, high) == (169, 211) else (low + high) // 2
    return result, int(valid_surface.sum()), int(constant.sum())


def fit_depth(disparity, observed, mask, max_depth, min_support=100):
    """OLS inverse-depth fit on raw, bounded, predicted non-reflective samples."""
    if disparity.shape != observed.shape or mask.shape != observed.shape:
        raise ValueError("fit grids differ")
    valid = (
        np.isfinite(disparity)
        & (disparity > 0)
        & np.isfinite(observed)
        & (observed > 0)
        & (observed <= max_depth)
        & ~mask
    )
    x = disparity[valid].astype(np.float64)
    y = 1 / observed[valid].astype(np.float64)
    if len(x) < min_support or np.var(x) < 1e-12:
        raise ValueError("insufficient or degenerate observed fit support")
    scale = float(np.mean((x - x.mean()) * (y - y.mean())) / np.var(x))
    shift = float(y.mean() - scale * x.mean())
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(shift):
        raise ValueError("nonpositive or invalid fit scale")
    inverse = scale * disparity.astype(np.float64) + shift
    good = (
        np.isfinite(disparity) & (disparity > 0) & np.isfinite(inverse) & (inverse >= 1 / max_depth)
    )
    depth = np.full(disparity.shape, np.nan, np.float32)
    depth[good] = (1 / inverse[good]).astype(np.float32)
    return depth, {
        "scale": scale,
        "shift": shift,
        "support": len(x),
        "rmse_inverse_m": float(np.sqrt(np.mean((scale * x + shift - y) ** 2))),
    }


def source_safe(target, sources, positions):
    """Training MVSA must have known, distinct, non-holdout source views."""
    if len(sources) < 2 or len(sources) != len(set(sources)) or target in sources:
        return False
    return all(s in positions and positions[s] % 8 != 0 for s in sources)


def read_mask(path, threshold=1):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"missing predicted mask: {path}")
    if image.ndim != 2 or image.shape != (1000, 1000):
        raise ValueError(f"expected 1000x1000 single-channel predicted mask: {path}")
    return cv2.resize(
        (image >= threshold).astype(np.uint8), GRID, interpolation=cv2.INTER_NEAREST
    ).astype(bool)


def job_sources(path):
    with np.load(path, allow_pickle=False) as job:
        stems = [str(s) for s in job["stems"]]
        indices = job["sources"]
        if len(stems) != len(set(stems)) or indices.ndim != 2 or len(indices) != len(stems):
            raise ValueError("invalid MVSA job")
        result = {}
        for stem, row in zip(stems, indices, strict=True):
            if (
                not np.issubdtype(row.dtype, np.integer)
                or np.any(row < -1)
                or np.any(row >= len(stems))
            ):
                raise ValueError("invalid MVSA source indices")
            result[stem] = [stems[int(i)] for i in row if i >= 0]
        return result


def six_sources(policy_path, job_path):
    with np.load(job_path, allow_pickle=False) as job:
        stems = [Path(str(path)).stem for path in job["paths"]]
    if len(stems) != len(set(stems)):
        raise ValueError("duplicate six-job image IDs")
    result = {}
    for row in json.loads(policy_path.read_text()):
        stem, indices = row["id"], row["sources"]
        if stem in result or any(
            not isinstance(i, int) or i < 0 or i >= len(stems) for i in indices
        ):
            raise ValueError("invalid six-frame source policy")
        result[stem] = [stems[i] for i in indices]
    return result


def load_wp2():
    """Load frozen WP2 alongside the WP3a Solution without altering either checkout."""
    spec = importlib.util.spec_from_file_location("spacegen.frozen_wp2_depth_fusion", WP2_MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def wp2_prior(module, stem, observed, image, fits, max_depth):
    """Feed bounded raw MVSA and original mono/fit to the frozen WP2 routine."""
    raw = np.where(np.isfinite(observed) & (observed > 0) & (observed <= max_depth), observed, 0)
    mono = BASE / "depth" / f"{stem}.npy"
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "mvsa").mkdir()
        np.save(root / "mvsa" / f"{stem}.npy", raw)
        if mono.is_file():
            (root / f"{stem}.npy").symlink_to(mono.resolve())
        prior = module.splat_depth_prior(root, stem, image=image, fit=fits.get(stem, {}))
    if prior is None or prior.depth.shape != GRID:
        raise ValueError("frozen WP2 prior unavailable or wrong grid")
    depth = prior.depth.astype(np.float32)
    outlier = np.isfinite(observed) & (observed > max_depth)
    valid = np.isfinite(depth) & (depth > 0) & (depth <= max_depth) & ~outlier
    depth[~valid] = np.nan
    confidence = np.where(valid, prior.confidence, 0).astype(np.float32)
    return depth, confidence, prior.stereo_mask & valid, prior.fallback_mask & valid


def prepare(args):
    import pycolmap
    from spacegen.sfm.solve import load_solution

    output = args.output.resolve()
    if not output.is_relative_to(OPENINGS.resolve()) or output == OPENINGS.resolve():
        raise ValueError("output must be a new path below outputs/openings")
    if output.exists():
        raise FileExistsError(output)
    if not np.isfinite(args.max_depth) or args.max_depth <= 0:
        raise ValueError("max depth must be finite and positive")
    if not (0 <= args.gray_low <= args.gray_high <= 255) or not (
        np.isfinite(args.grain_cell_m) and args.grain_cell_m > 0
    ):
        raise ValueError("invalid gray values or grain size")

    baseline = load_solution(BASE / "sfm", BASE / "frames")
    solution = load_solution(BASE / "sfm", BASE / "frames", min_points=0)
    if len(baseline.cameras) != 459:
        raise ValueError(f"expected 459 baseline cameras, got {len(baseline.cameras)}")
    baseline_ids = {p.stem for p in baseline.image_paths}
    six_rows = json.loads((SIX / "selection.json").read_text())["frames"]
    six_ids = {row["id"] for row in six_rows}
    if len(six_ids) != 6 or baseline_ids & six_ids:
        raise ValueError("expected six distinct bypass frames outside baseline")
    if json.loads((BASE / "scene_frame.json").read_text())["scale"]["metres_per_unit"] != 1:
        raise ValueError("expected metric supplied-pose scale")
    ids = [p.stem for p in solution.image_paths]
    positions = {
        p.stem: int(f["position"])
        for p, f in zip(solution.image_paths, solution.frames, strict=True)
    }
    if len(positions) != len(solution.image_paths) or len(set(positions.values())) != len(
        positions
    ):
        raise ValueError("duplicate source IDs or positions")
    if not (baseline_ids | six_ids) <= positions.keys():
        raise ValueError("baseline or bypass frame missing from unfiltered solution")
    known = pycolmap.Reconstruction(str(BASE / "sfm/known_poses"))
    supplied = {Path(im.name).stem: im for im in known.images.values()}
    for camera, stem in zip(solution.cameras, ids, strict=True):
        if stem not in baseline_ids | six_ids:
            continue
        if stem not in supplied:
            raise ValueError(f"missing supplied pose {stem}")
        pose = np.eye(4)
        pose[:3] = supplied[stem].cam_from_world().matrix()
        if (camera.width, camera.height) != (1000, 1000):
            raise ValueError(f"expected 1000x1000 camera: {stem}")
        if not np.allclose(pose, camera.world_to_camera, atol=1e-5, rtol=0):
            raise ValueError(f"solution pose differs from supplied pose: {stem}")

    sources = job_sources(args.mvsa_job)
    six = six_sources(args.six_selection, SIX / "job.npz")
    wp2 = load_wp2()
    fits = json.loads((BASE / "depth/alignment.json").read_text())
    output.mkdir(parents=True)
    (output / "priors").mkdir()
    (output / "images").mkdir()
    frames = []
    for camera, image, record in zip(
        solution.cameras, solution.image_paths, solution.frames, strict=True
    ):
        stem = image.stem
        if stem not in baseline_ids | six_ids:
            continue
        holdout = positions[stem] % 8 == 0
        row = {
            "id": stem,
            "source_position": positions[stem],
            "timestamp_s": record.get("timestamp_s"),
            "split": "holdout" if holdout else "train",
        }
        frames.append(row)
        candidates = (
            [
                (
                    args.six_mvsa_dir / f"{stem}.npy",
                    six.get(stem),
                    "filtered known-pose-six (not frozen WP2)",
                )
            ]
            if stem in six_ids
            else [(args.mvsa_dir / f"{stem}.npy", sources.get(stem), "sanitized MVSA job")]
        )
        candidate = next(
            (
                (p, src, label)
                for p, src, label in candidates
                if p.is_file() and src and source_safe(stem, src, positions)
            ),
            None,
        )
        if candidate is None:
            row["status"] = "missing MVSA or unsafe/unknown source provenance"
            continue
        path, src, label = candidate
        row.update(depth_source=str(path), depth_source_kind=label, mvsa_sources=src)
        try:
            glass = read_mask(SILICA / "segmentation" / f"{stem}.jpg", 128)
            mirror = np.zeros_like(glass)
            mask = glass
            disparity = np.load(SILICA / "depth_np" / f"{stem}.npy", allow_pickle=False)
            observed = np.load(path, allow_pickle=False).astype(np.float32)
            if disparity.shape != (1000, 1000) or observed.shape != GRID:
                raise ValueError("unexpected disparity or MVSA grid")
            disparity = cv2.resize(
                disparity.astype(np.float32), GRID, interpolation=cv2.INTER_NEAREST
            )
            aligned, stats = fit_depth(disparity, observed, mask, args.max_depth)
            if stem in six_ids:
                baseline_depth = np.full(GRID, np.nan, np.float32)
                confidence = np.zeros(GRID, np.float32)
                stereo = fallback = np.zeros(GRID, bool)
            else:
                baseline_depth, confidence, stereo, fallback = wp2_prior(
                    wp2, stem, observed, image, fits, args.max_depth
                )
            depth = select_depth(baseline_depth, aligned, mask)
            rgb = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if rgb is None or rgb.shape[:2] != (camera.height, camera.width):
                raise ValueError("missing RGB or camera grid mismatch")
            rgb_grid = (args.rgb_size, args.rgb_size)
            rgb = cv2.cvtColor(
                cv2.resize(rgb, rgb_grid, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
            )
            small = camera.resized(*GRID)
            rgb_camera = camera.resized(*rgb_grid)
            rgb_mask = cv2.resize(
                mask.astype(np.uint8), rgb_grid, interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            rgb_depth = cv2.resize(depth, rgb_grid, interpolation=cv2.INTER_NEAREST)
            grain, grain_count, constant_count = paint_reflective(
                rgb,
                rgb_depth,
                rgb_mask,
                rgb_camera.intrinsics,
                camera.camera_to_world,
                cell_m=args.grain_cell_m,
                low=args.gray_low,
                high=args.gray_high,
            )
            np.savez_compressed(
                output / "priors" / f"{stem}.npz",
                mask=mask,
                depth=depth,
                wp2_depth=baseline_depth,
                wp2_confidence=confidence,
                wp2_stereo=stereo,
                wp2_fallback=fallback,
            )
            if not cv2.imwrite(
                str(output / "images" / f"{stem}.png"), cv2.cvtColor(grain, cv2.COLOR_RGB2BGR)
            ):
                raise OSError("failed to write RGB")
            row.update(
                status="prepared",
                fit=stats,
                glass_pixels=int(glass.sum()),
                mirror_pixels=int(mirror.sum()),
                reflective_pixels=int(mask.sum()),
                painted_pixels=grain_count + constant_count,
                grain_painted_pixels=grain_count,
                constant_painted_pixels=constant_count,
                valid_depth_pixels=int(np.isfinite(depth).sum()),
                wp2_valid_pixels=int(np.isfinite(baseline_depth).sum()),
                wp2_stereo_pixels=int(stereo.sum()),
                wp2_fallback_pixels=int(fallback.sum()),
                intrinsics=small.intrinsics.tolist(),
                camera_to_world=camera.camera_to_world.tolist(),
                original_rgb=str(image),
            )
        except (OSError, ValueError) as exc:
            row["status"] = f"rejected: {exc}"

    report = {
        "grid": [250, 250],
        "rgb_grid": [args.rgb_size, args.rgb_size],
        "mask_source": args.mask_source,
        "gray_low": args.gray_low,
        "gray_high": args.gray_high,
        "grain_cell_m": args.grain_cell_m,
        "max_depth_m": args.max_depth,
        "policy": [
            "camera-Z in metres, OpenCV camera axes; supplied camera-to-world in original world frame",
            "integer-centre camera intrinsics resized with half-pixel convention; RGB area resize; 1000-to-250 predictions nearest (registration approximate); SILICA lossy JPEG masks threshold >=128; mirror PNG threshold >0",
            f"fit positive affine SILICA disparity on finite positive bounded raw MVSA outside {args.mask_source} predicted mask; nonreflective uses frozen splat_depth_prior with sanitized raw MVSA and original mono/fit",
            "invalid selected depth or depth above max_depth_m becomes NaN, never clipped; reflective invalid depth is never substituted; empty masks retained",
            f"reflective pixels with valid depth use {args.grain_cell_m} m world-voxel grain with gray values {args.gray_low}/{args.gray_high}; invalid-depth pixels use constant gray without depth supervision",
            "WP2 fallback fills ordinary raw MVSA holes by its frozen algorithm; raw values above the bound are quarantined even if fallback could fill them",
            "training target MVSA sources must contain at least two distinct registered non-holdout views; six bypass maps require their own filtered source manifest and are not frozen WP2; bypass non-reflective depth is unsupervised",
            "holdout outputs are evaluation only; source filtering does not establish an independent evaluation or sanitize upstream geometry/trainer inputs",
        ],
        "mvsa_job": str(args.mvsa_job),
        "six_selection": str(args.six_selection) if args.six_selection else None,
        "mirror_masks": None,
        "frames": frames,
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "registered": len(frames),
                "prepared": sum(r["status"] == "prepared" for r in frames),
                "train_prepared": sum(
                    r["status"] == "prepared" and r["split"] == "train" for r in frames
                ),
                "holdout_prepared": sum(
                    r["status"] == "prepared" and r["split"] == "holdout" for r in frames
                ),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mirror-masks",
        type=Path,
        help="deprecated; ignored because only SILICA masks are used",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory under outputs/openings"
    )
    parser.add_argument(
        "--max-depth",
        type=float,
        required=True,
        help="conservative maximum camera-Z in metres; values above are invalid",
    )
    parser.add_argument("--rgb-size", type=int, default=250, choices=(250, 512))
    parser.add_argument(
        "--mask-source", choices=("silica",), default="silica"
    )
    parser.add_argument("--gray-low", type=int, default=169)
    parser.add_argument("--gray-high", type=int, default=211)
    parser.add_argument("--grain-cell-m", type=float, default=0.05)
    parser.add_argument(
        "--mvsa-job",
        type=Path,
        default=SANITIZED / "mvsa_job.npz",
        help="job that produced --mvsa-dir",
    )
    parser.add_argument(
        "--mvsa-dir",
        type=Path,
        default=SANITIZED / "mvsa",
        help="raw MVSA maps corresponding to --mvsa-job",
    )
    parser.add_argument(
        "--six-mvsa-dir",
        type=Path,
        default=SIX_FILTERED / "depth/mvsa",
        help="filtered known-pose six-frame raw MVSA maps",
    )
    parser.add_argument(
        "--six-selection",
        type=Path,
        default=SIX_FILTERED / "source-policy.json",
        help="matching policy with indices into the original six-frame job",
    )
    args = parser.parse_args()
    prepare(args)


if __name__ == "__main__":
    main()
