"""Prepare fresh-SfM reflective targets from official SILICA and fresh MVSA."""

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np


def fit_disparity(disparity, mvsa, mask, max_depth=None, min_support=32):
    """Fit positive affine inverse depth using raw MVSA pixels outside SILICA mask."""
    if disparity.shape != mvsa.shape or mask.shape != mvsa.shape:
        raise ValueError("disparity, MVSA, and mask grids must match")
    valid = ~mask & np.isfinite(disparity) & (disparity > 0) & np.isfinite(mvsa) & (mvsa > 0)
    if max_depth is not None:
        valid &= mvsa <= max_depth
    x, y = disparity[valid].astype(np.float64), 1 / mvsa[valid].astype(np.float64)
    if len(x) < min_support or np.var(x) <= 1e-12:
        raise ValueError(f"insufficient/degenerate MVSA fit support: {len(x)}")
    scale = float(np.mean((x - x.mean()) * (y - y.mean())) / np.var(x))
    shift = float(y.mean() - scale * x.mean())
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(shift):
        raise ValueError("invalid disparity fit")
    inverse = scale * disparity.astype(np.float64) + shift
    good = np.isfinite(disparity) & (disparity > 0) & np.isfinite(inverse) & (inverse > 0)
    result = np.full(disparity.shape, np.nan, dtype=np.float32)
    result[good] = (1 / inverse[good]).astype(np.float32)
    return result, {
        "scale": scale,
        "shift": shift,
        "support": len(x),
        "inverse_depth_rmse": float(np.sqrt(np.mean((scale * x + shift - y) ** 2))),
    }


def find_prediction(folder, stem, extensions):
    for extension in extensions:
        path = folder / f"{stem}{extension}"
        if path.is_file():
            return path
    raise FileNotFoundError(f"no prediction for {stem} under {folder}")


def load_predictions(prediction_root, stem):
    """Load exact upstream output products; fail clearly on missing outputs."""
    disparity_path = find_prediction(prediction_root / "depth_np", stem, (".npy",))
    mask_path = find_prediction(
        prediction_root / "segmentation", stem, (".jpg", ".jpeg", ".JPEG", ".JPG", ".png")
    )
    disparity = np.load(disparity_path, allow_pickle=False).astype(np.float32)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if disparity.ndim != 2 or mask is None or mask.ndim != 2:
        raise ValueError(f"invalid SILICA products for {stem}")
    if mask.shape != disparity.shape:
        mask = cv2.resize(mask, disparity.shape[::-1], interpolation=cv2.INTER_NEAREST)
    return disparity, mask > 127, {"disparity": str(disparity_path), "mask": str(mask_path)}


def load_wp2_module(depth_source):
    """Import the actual WP2 implementation from the supplied depth checkout."""
    source = (depth_source / "src/spacegen/depth_fusion.py").resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    package = types.ModuleType("fresh_wp2")
    package.__path__ = [str(source.parent)]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location("fresh_wp2.depth_fusion", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.splat_depth_prior


def resize_depth(array, shape):
    """Resize depth maps without interpolating through invalid pixels."""
    valid = np.isfinite(array) & (array > 0)
    if array.shape == shape:
        return np.where(valid, array, 0).astype(np.float32)
    size = (shape[1], shape[0])
    values = cv2.resize(
        np.where(valid, array, 0).astype(np.float32), size, interpolation=cv2.INTER_LINEAR
    )
    weights = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    return np.where(weights > 0.999, values / np.maximum(weights, 1e-8), 0).astype(np.float32)


def load_da2_map(depth_dir, stem):
    """Load the required DA2 map; its per-frame SfM alignment may be unavailable."""
    path = Path(depth_dir) / f"{stem}.npy"
    if not path.is_file():
        raise FileNotFoundError(f"missing required fresh DA2 map: {path}")
    depth = np.load(path, allow_pickle=False).astype(np.float32)
    if depth.ndim != 2:
        raise ValueError(f"fresh DA2 map must be 2D: {path}")
    return depth


def frame_depth_targets(
    disparity,
    reflective,
    raw_mvsa,
    depth_prior,
    depth_dir,
    stem,
    *,
    image=None,
    fit=None,
    min_support=32,
):
    """Fit SILICA where possible and always ask WP2 for its available fresh target.

    A missing DA2 alignment must not discard stereo. The actual ``splat_depth_prior``
    accepts ``fit=None`` and returns raw MVSA unchanged when there is no DA2 fit.
    """
    if disparity.ndim != 2 or reflective.shape != disparity.shape:
        raise ValueError("SILICA disparity and mask must share a 2D grid")
    raw = (
        np.zeros(disparity.shape, np.float32)
        if raw_mvsa is None
        else np.asarray(raw_mvsa, dtype=np.float32)
    )
    if raw.shape != disparity.shape:
        raise ValueError("raw MVSA and SILICA predictions must share a grid")

    try:
        silica_depth, fit_report = fit_disparity(
            disparity, raw, reflective, min_support=min_support
        )
    except ValueError as exc:
        silica_depth = np.full(disparity.shape, np.nan, np.float32)
        fit_report = {
            "failure": str(exc),
            "support": int(
                (
                    ~reflective
                    & np.isfinite(disparity)
                    & (disparity > 0)
                    & np.isfinite(raw)
                    & (raw > 0)
                ).sum()
            ),
        }

    # Do not skip this call when ``fit`` is absent: raw-only WP2 is still valid.
    wp2 = depth_prior(depth_dir, stem, image=image, fit=fit)
    if wp2 is None:
        wp2_depth = np.zeros(disparity.shape, np.float32)
        confidence = np.zeros(disparity.shape, np.float32)
        stereo = fallback = np.zeros(disparity.shape, bool)
        wp2_report = {"available": False, "reason": "no raw MVSA or DA2 prior"}
    else:
        if wp2.depth.shape != disparity.shape:
            raise ValueError("WP2 depth and SILICA prediction grids differ")
        wp2_depth = np.asarray(wp2.depth, dtype=np.float32)
        confidence = np.asarray(wp2.confidence, dtype=np.float32)
        stereo = np.asarray(wp2.stereo_mask, dtype=bool)
        fallback = np.asarray(wp2.fallback_mask, dtype=bool)
        wp2_report = {
            "available": bool(np.any(wp2_depth > 0)),
            "fallback_activated": bool(wp2.fallback_activated),
            "raw_pixels": int(stereo.sum()),
            "fallback_pixels": int(fallback.sum()),
            "unresolved_pixels": int((wp2_depth <= 0).sum()),
        }

    selected = np.where(reflective, silica_depth, wp2_depth).astype(np.float32)
    selected[~np.isfinite(selected) | (selected <= 0)] = np.nan
    return selected, wp2_depth, confidence, stereo, fallback, fit_report, wp2_report


def write_dataset(run, prediction_root, output, depth_source, rgb_size=512, min_support=32):
    """Align all fresh frames, invoke fresh WP2 fallback, and write trainer handoff."""
    from spacegen.scene_frame import SceneFrame
    from spacegen.sfm.solve import load_solution

    adapter = Path(__file__).resolve().parents[1] / "splat-adapter"
    sys.path.insert(0, str(adapter))
    from adapter import gray_surface

    run, prediction_root, output = map(Path.resolve, (run, prediction_root, output))
    if output.exists():
        raise FileExistsError(output)
    solution = load_solution(
        run / "sfm", run / "frames", min_points=0, admission_policy="all_registered"
    )
    scene = SceneFrame.load(run / "scene_frame.json")
    if not np.isfinite(scene.metres_per_unit) or scene.metres_per_unit <= 0:
        raise ValueError("scene_frame metres_per_unit must be finite and positive")
    depth_dir = run / "depth"
    splat_depth_prior = load_wp2_module(depth_source)
    alignment_module = __import__("spacegen.depth", fromlist=["align_depth_maps"])
    # This is the project's real SfM-point DA2 alignment; it uses no supplied poses.
    fits = alignment_module.align_depth_maps(solution, depth_dir)
    grid = None
    output.mkdir(parents=True)
    (output / "images").mkdir()
    (output / "priors").mkdir()
    rows, failures = [], []
    positions = {
        path.stem: record.get("position", i)
        for i, (path, record) in enumerate(zip(solution.image_paths, solution.frames, strict=True))
    }

    for camera, image_path, frame in zip(
        solution.cameras, solution.image_paths, solution.frames, strict=True
    ):
        stem = image_path.stem
        holdout = int(positions[stem]) % 8 == 0
        row = {
            "id": stem,
            "split": "holdout" if holdout else "train",
            "source_position": int(positions[stem]),
            "timestamp_s": frame.get("timestamp_s"),
            "status": "pending",
            "original_rgb": str(image_path),
            "da2_map_available": (depth_dir / f"{stem}.npy").is_file(),
            "da2_alignment": "available" if stem in fits else "unavailable",
        }
        if not row["da2_map_available"]:
            row["warning"] = "required fresh DA2 map is missing; frame is unprepared"
        elif stem not in fits:
            row["warning"] = (
                "DA2 alignment unavailable; raw MVSA is retained without DA2 hole filling"
            )
        rows.append(row)
        try:
            disparity, reflective, prediction_files = load_predictions(prediction_root, stem)
            raw_path = depth_dir / "mvsa" / f"{stem}.npy"
            raw = (
                np.load(raw_path, allow_pickle=False).astype(np.float32)
                if raw_path.is_file()
                else None
            )
            mono = load_da2_map(depth_dir, stem)
            if raw is not None and raw.ndim != 2:
                raise ValueError("raw MVSA map must be 2D")
            shape = mono.shape
            if grid is None:
                grid = list(shape)
            elif grid != list(shape):
                raise ValueError(f"depth grid {shape} differs from dataset grid {grid}")
            da2_fit = fits.get(stem)
            row["da2_map_available"] = True
            row["da2_alignment"] = "available" if da2_fit is not None else "unavailable"
            if da2_fit is None:
                row["warning"] = (
                    "DA2 alignment unavailable; use raw MVSA and SILICA fit where valid; "
                    "DA2 hole filling is unavailable"
                )
            disparity = (
                cv2.resize(disparity, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
                if disparity.shape != shape
                else disparity
            )
            reflective = (
                cv2.resize(
                    reflective.astype(np.uint8),
                    (shape[1], shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                if reflective.shape != shape
                else reflective
            )
            if raw is not None:
                if raw.shape != shape:
                    raise ValueError(f"fresh MVSA grid {raw.shape} differs from DA2 grid {shape}")
                raw = resize_depth(raw, shape)
                raw_path = raw_path.resolve()
            else:
                raw = np.zeros(shape, np.float32)
            if raw is not None and raw.shape != shape:
                raise ValueError(f"fresh MVSA grid {raw.shape} differs from dataset grid {shape}")
            if mono.shape != shape:
                raise ValueError(f"fresh DA2 grid {mono.shape} differs from dataset grid {shape}")
            (selected, wp2_depth, confidence, stereo, fallback, fit_report, wp2_report) = (
                frame_depth_targets(
                    disparity,
                    reflective,
                    raw,
                    splat_depth_prior,
                    depth_dir,
                    stem,
                    image=image_path,
                    fit=da2_fit,
                    min_support=min_support,
                )
            )
            no_targets = int(np.isfinite(selected).sum()) == 0
            if no_targets:
                row["warning"] = (
                    "no valid depth target for this frame; retained as failed/unprepared"
                )
                row["status"] = "unprepared: no valid aligned SILICA or WP2/DA2 depth"
                row["da2_alignment"] = "available" if da2_fit is not None else "unavailable"
                row["wp2"] = wp2_report
                failures.append({"id": stem, "error": row["status"]})
                continue
            if holdout:
                row.update(
                    status="prepared",
                    valid_depth_pixels=int(np.isfinite(selected).sum()),
                    prediction_files=prediction_files,
                    fit=fit_report,
                    da2_alignment="available" if da2_fit is not None else "unavailable",
                    wp2=wp2_report,
                )
                continue

            rgb = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if rgb is None:
                raise FileNotFoundError(image_path)
            height, width = rgb.shape[:2]
            out_size = (
                round(width * rgb_size / max(height, width)),
                round(height * rgb_size / max(height, width)),
            )
            rgb = cv2.cvtColor(
                cv2.resize(rgb, out_size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
            )
            out_shape = (out_size[1], out_size[0])
            resized_camera = camera.resized(*out_size)
            rgb_mask = cv2.resize(
                reflective.astype(np.uint8), out_size, interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            rgb_depth_m = (
                cv2.resize(
                    np.nan_to_num(selected, nan=0), out_size, interpolation=cv2.INTER_NEAREST
                )
                * scene.metres_per_unit
            )
            valid_reflective = rgb_mask & np.isfinite(rgb_depth_m) & (rgb_depth_m > 0)
            world_from_camera_m = camera.camera_to_world.copy()
            world_from_camera_m[:3, 3] *= scene.metres_per_unit
            depth_for_color = np.where(valid_reflective, rgb_depth_m, 1.0).astype(np.float32)
            paint_mask = valid_reflective
            painted = gray_surface(
                rgb,
                depth_for_color,
                paint_mask,
                resized_camera.intrinsics,
                world_from_camera_m,
                cell_m=0.025,
                low=169,
                high=211,
            )
            painted[rgb_mask & ~valid_reflective] = 211
            if not cv2.imwrite(
                str(output / "images" / f"{stem}.png"), cv2.cvtColor(painted, cv2.COLOR_RGB2BGR)
            ):
                raise OSError(f"failed to write target RGB for {stem}")
            np.savez_compressed(
                output / "priors" / f"{stem}.npz",
                mask=reflective,
                depth=selected,
                wp2_depth=wp2_depth,
                wp2_confidence=np.clip(confidence, 0, 1),
                wp2_stereo=stereo,
                wp2_fallback=fallback,
            )
            row.update(
                status="prepared",
                depth_source={
                    "raw_mvsa": str(raw_path) if raw_path.is_file() else None,
                    "da2_fallback_available": bool(da2_fit is not None and mono is not None),
                    "wp2_fallback_pixels": int(fallback.sum()),
                },
                da2_alignment="available" if da2_fit is not None else "unavailable",
                wp2=wp2_report,
                raw_mvsa=str(raw_path) if raw_path.is_file() else None,
                fit=fit_report,
                prediction_files=prediction_files,
                wp2_valid_pixels=int(np.count_nonzero(wp2_depth)),
                wp2_stereo_pixels=int(stereo.sum()),
                wp2_fallback_pixels=int(fallback.sum()),
                reflective_pixels=int(reflective.sum()),
                valid_depth_pixels=int(np.isfinite(selected).sum()),
                rgb_grid=list(out_shape),
                intrinsics=resized_camera.intrinsics.tolist(),
                camera_to_world=camera.camera_to_world.tolist(),
                image_transform={
                    "silica_input": str(image_path),
                    "silica_prediction_to_prior_grid": "nearest-neighbour resize from official full-input-resolution output",
                    "original_rgb_to_training_grid": "OpenCV area resize; aspect preserved, long side 512",
                    "training_intrinsics": resized_camera.intrinsics.tolist(),
                    "world_to_camera": camera.world_to_camera.tolist(),
                    "depth_units": "fresh SfM scene units; colorization multiplies by metres_per_unit",
                },
            )
        except Exception as exc:  # noqa: BLE001 - retain a diagnostic row for every camera
            row["status"] = f"unprepared: {type(exc).__name__}: {exc}"
            failures.append({"id": stem, "error": row["status"]})

    report = {
        "grid": grid or [],
        "rgb_grid": [rgb_size, rgb_size],
        "scene_units": "fresh SfM units",
        "metres_per_unit": scene.metres_per_unit,
        "gray_low": 169,
        "gray_high": 211,
        "grain_cell_m": 0.025,
        "mask_source": "official SILICA predicted glass mask",
        "depth_source": "fresh MVSA; holes filled by fresh SfM-aligned DA2 via splat_depth_prior",
        "fit_policy": "positive affine inverse-depth fit on raw fresh MVSA outside mask; no fixed depth cutoff",
        "admission_policy": "all_registered (finite pose/intrinsics; video-isolated poses excluded)",
        "admitted_camera_count": len(rows),
        "failures": failures,
        "frames": rows,
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if failures:
        print(f"WARNING: {len(failures)} frames failed; see {output / 'manifest.json'}")
    if not any(row["status"] == "prepared" and row["split"] == "train" for row in rows):
        raise RuntimeError(
            f"no training frame has usable depth; details: {output / 'manifest.json'}"
        )
    return report


def run_silica(images, output, upstream, environment, weights, resolution=768):
    """Invoke the pinned official SILICA CLI in its isolated existing uv project."""
    infer = upstream / "src/silica_core/infer.py"
    if not infer.is_file() or not (environment / "pyproject.toml").is_file():
        raise FileNotFoundError("SILICA upstream or isolated environment not found")
    if not weights.exists():
        raise FileNotFoundError(f"SILICA weights unavailable: {weights}")
    import subprocess

    # Preserve the upstream's supported module entry point and its exact flags.
    command = [
        "uv",
        "run",
        "--project",
        str(environment),
        "--locked",
        "--group",
        "reflectives",
        "python",
        "-m",
        "silica_core.infer",
        "--pretrained_model_name_or_path",
        str(weights),
        "--input_dir",
        str(images),
        "--output_dir",
        str(output),
        "--processing_res",
        str(resolution),
        "--seed",
        "42",
    ]
    import os

    env = os.environ.copy()
    env["PYTHONPATH"] = str(upstream / "src") + os.pathsep + env.get("PYTHONPATH", "")
    output.mkdir(parents=True, exist_ok=False)
    subprocess.run(command, cwd=environment, env=env, check=True)
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("silica", "align"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--environment", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--predictions", type=Path, help="official SILICA output root for align")
    parser.add_argument(
        "--depth-source",
        type=Path,
        help="spacegen checkout containing src/spacegen/depth_fusion.py",
    )
    parser.add_argument("--rgb-size", type=int, default=512)
    parser.add_argument("--min-support", type=int, default=32)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.stage == "silica":
        if args.weights is None:
            parser.error("silica requires --weights")
        if args.upstream is None or args.environment is None:
            parser.error("silica requires --upstream and --environment")
        command = run_silica(
            run / "sfm/undistorted/images",
            args.output.resolve(),
            args.upstream.resolve(),
            args.environment.resolve(),
            args.weights.resolve(),
        )
        (args.output / "invocation.json").write_text(
            json.dumps({"command": command}, indent=2) + "\n"
        )
        return
    if args.depth_source is None:
        parser.error("align requires --depth-source")
    if args.predictions is None:
        parser.error("align requires --predictions")
    report = write_dataset(
        run,
        args.predictions.resolve(),
        args.output.resolve(),
        args.depth_source.resolve(),
        args.rgb_size,
        args.min_support,
    )
    print(
        json.dumps(
            {
                "dataset": str(args.output.resolve()),
                "frames": len(report["frames"]),
                "failures": len(report["failures"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
