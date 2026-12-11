"""Prepare fresh New Home depth priors while preserving source RGB exactly.

CPU-only preparation; this module never launches inference or training. Dependencies
are numpy, opencv-python, and the existing ``spacegen`` checkout with its SfM/depth
dependencies. Example depth-source argument: ``/home/utkarsh/r2-wt/depth/spacegen``.
SILICA/MVSA predictions are inputs.
"""

from __future__ import annotations

import argparse
import importlib.util
import hashlib
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np


REFERENCE = Path(__file__).resolve().parents[1] / "mirror-seg-n-depth/full-sfm-3dgs/fresh_targets.py"


def reference_helpers():
    """Reuse the established prediction loading and depth-target fitting helpers."""
    spec = importlib.util.spec_from_file_location("new_home_fresh_targets", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_wp2_module(depth_source: Path):
    """Load the actual WP2 implementation from the supplied depth checkout."""
    source = depth_source / "src/spacegen/depth_fusion.py"
    if not source.is_file():
        source = depth_source / "depth_fusion.py"
    if not source.is_file():
        raise FileNotFoundError(source)
    package = types.ModuleType("new_home_wp2")
    package.__path__ = [str(source.parent)]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location("new_home_wp2.depth_fusion", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.splat_depth_prior


def original_rgb(path: Path, size: int):
    """Read RGB unchanged, applying only aspect-preserving area resize if requested."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    if max(height, width) > size:
        dimensions = (round(width * size / max(height, width)), round(height * size / max(height, width)))
        rgb = cv2.resize(rgb, dimensions, interpolation=cv2.INTER_AREA)
    return rgb


def file_identity(path: Path):
    """Bind a source file to its exact content and stat identity."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "sha256": digest.hexdigest()}


def camera_sha256(camera):
    """Return the trainer's exact canonical hash for the source camera record."""
    serialized = json.dumps(camera.to_dict(), sort_keys=True, separators=(",", ":"),
                            allow_nan=False).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def prediction_provenance(prediction_root: Path, run: Path):
    """Require a SILICA invocation or orchestrator source manifest tied to this run."""
    invocation_path = prediction_root / "invocation.json"
    source_path = prediction_root / "source_manifest.json"
    expected_input = (run / "sfm/undistorted/images").resolve()
    if invocation_path.is_file():
        invocation = json.loads(invocation_path.read_text())
        command = invocation.get("command")
        if not isinstance(command, list):
            raise ValueError(f"invalid SILICA invocation provenance: {invocation_path}")
        try:
            input_dir = Path(command[command.index("--input_dir") + 1]).resolve()
            out_dir = Path(command[command.index("--output_dir") + 1]).resolve()
        except (ValueError, IndexError) as exc:
            raise ValueError("SILICA invocation lacks input/output directory arguments") from exc
        if input_dir != expected_input or out_dir != prediction_root.resolve():
            raise ValueError("SILICA invocation provenance does not match this run and prediction directory")
        return {"kind": "official_silica_invocation", "path": str(invocation_path.resolve()),
                "sha256": file_identity(invocation_path)["sha256"], "input_dir": str(input_dir)}
    if source_path.is_file():
        source = json.loads(source_path.read_text())
        if Path(source.get("input_dir", "")).resolve() != expected_input:
            raise ValueError("SILICA source manifest does not match this run's undistorted images")
        return {"kind": "orchestrator_source_manifest", "path": str(source_path.resolve()),
                "sha256": file_identity(source_path)["sha256"], "input_dir": str(expected_input)}
    raise FileNotFoundError(
        f"missing prediction provenance: expected {invocation_path} or {source_path}; "
        "refusing predictions without run binding"
    )


def run_fingerprint(run: Path, solution, scene):
    """Hash SfM/camera records, scene frame, and exact registered RGB source files."""
    camera_rows = []
    for camera, image in zip(solution.cameras, solution.image_paths, strict=True):
        camera_rows.append({"image": file_identity(image),
                            "intrinsics": np.asarray(camera.intrinsics).tolist(),
                            "camera_to_world": np.asarray(camera.camera_to_world).tolist()})
    sfm_files = sorted((run / "sfm").glob("**/*"))
    model_files = [file_identity(path) for path in sfm_files if path.is_file()]
    identity = {"sfm_model_files": model_files, "registered_cameras_and_images": camera_rows,
                "scene_frame": {"metres_per_unit": float(scene.metres_per_unit),
                                "file": file_identity(run / "scene_frame.json")}}
    serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    identity["sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return identity


def write_dataset(run: Path, prediction_root: Path, output: Path, depth_source: Path,
                  rgb_size: int = 512, min_support: int = 32):
    """Write priors on the DA2 grid and untouched-color PNGs on training grid."""
    from spacegen.scene_frame import SceneFrame
    from spacegen.sfm.solve import load_solution

    helper = reference_helpers()
    run, output = run.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    solution = load_solution(run / "sfm", run / "frames", min_points=0,
                             admission_policy="all_registered")
    scene = SceneFrame.load(run / "scene_frame.json")
    depth_dir = run / "depth"
    splat_depth_prior = load_wp2_module(depth_source.resolve())
    align_depth_maps = __import__("spacegen.depth", fromlist=["align_depth_maps"]).align_depth_maps
    fits = align_depth_maps(solution, depth_dir)
    provenance = prediction_provenance(prediction_root.resolve(), run)
    source_binding = run_fingerprint(run, solution, scene)
    output.mkdir(parents=True)
    (output / "images").mkdir()
    (output / "priors").mkdir()
    rows, failures, grid = [], [], None
    positions = {p.stem: f.get("position", i) for i, (p, f) in enumerate(
        zip(solution.image_paths, solution.frames, strict=True))}

    for camera, image_path, frame in zip(solution.cameras, solution.image_paths,
                                         solution.frames, strict=True):
        stem = image_path.stem
        row = {"id": stem, "split": "holdout" if int(positions[stem]) % 8 == 0 else "train",
               "source_position": int(positions[stem]), "timestamp_s": frame.get("timestamp_s"),
               "original_rgb": str(image_path), "source_camera_sha256": camera_sha256(camera),
               "status": "pending"}
        rows.append(row)
        try:
            disparity, mask, products = helper.load_predictions(prediction_root, stem)
            mono = helper.load_da2_map(depth_dir, stem)
            raw_path = depth_dir / "mvsa" / f"{stem}.npy"
            raw = np.load(raw_path, allow_pickle=False).astype(np.float32) if raw_path.is_file() else None
            shape = mono.shape
            if grid is None:
                grid = list(shape)
            elif grid != list(shape):
                raise ValueError(f"depth grid {shape} differs from dataset grid {grid}")
            if raw is None:
                raw = np.zeros(shape, np.float32)
            elif raw.ndim != 2 or raw.shape != shape:
                raise ValueError(f"fresh MVSA grid {raw.shape} differs from DA2 grid {shape}")
            if disparity.shape != shape:
                disparity = cv2.resize(disparity, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            if mask.shape != shape:
                mask = cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            selected, wp2, confidence, stereo, fallback, fit, wp2_report = helper.frame_depth_targets(
                disparity, mask, raw, splat_depth_prior, depth_dir, stem,
                image=image_path, fit=fits.get(stem), min_support=min_support)
            valid = np.isfinite(selected) & (selected > 0)
            if not valid.any():
                raise ValueError("no valid SILICA or WP2 depth target")
            if row["split"] == "train":
                rgb = original_rgb(image_path, rgb_size)
                if not cv2.imwrite(str(output / "images" / f"{stem}.png"),
                                   cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                    raise OSError(f"failed to write RGB for {stem}")
                resized = camera.resized(rgb.shape[1], rgb.shape[0])
                np.savez_compressed(output / "priors" / f"{stem}.npz", mask=mask,
                                    depth=selected, wp2_depth=wp2,
                                    wp2_confidence=np.clip(confidence, 0, 1),
                                    wp2_stereo=stereo, wp2_fallback=fallback)
                row.update(rgb_grid=list(rgb.shape[:2]), intrinsics=resized.intrinsics.tolist(),
                           camera_to_world=camera.camera_to_world.tolist())
            row.update(status="prepared", valid_depth_pixels=int(valid.sum()),
                       da2_alignment="available" if fits.get(stem) is not None else "unavailable",
                       silica_fit=fit, wp2=wp2_report, prediction_files=products)
            if fits.get(stem) is None:
                row["warning"] = "DA2 alignment unavailable; raw MVSA retained without DA2 filling"
        except Exception as exc:
            row["status"] = f"unprepared: {type(exc).__name__}: {exc}"
            failures.append({"id": stem, "error": row["status"]})

    report = {"grid": grid or [], "rgb_policy": "original undistorted RGB; optional area resize only; no painting or grayscale",
              "source_binding": source_binding, "prediction_provenance": provenance,
              "depth_units": "fresh SfM units", "mask_source": "official SILICA predicted reflective mask",
              "depth_source": "raw fresh MVSA plus actual WP2 SfM-aligned DA2 prior",
              "heldout_policy": "heldout targets reported but not written into training images/priors",
              "admission_policy": "all_registered (finite pose/intrinsics; video-isolated poses excluded)",
              "admitted_camera_count": len(rows), "failures": failures, "frames": rows}
    (output / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth-source", type=Path, required=True)
    parser.add_argument("--rgb-size", type=int, default=512)
    parser.add_argument("--min-support", type=int, default=32)
    args = parser.parse_args()
    result = write_dataset(args.run, args.predictions, args.output, args.depth_source,
                           args.rgb_size, args.min_support)
    print(json.dumps({"dataset": str(args.output.resolve()), "frames": len(result["frames"]),
                      "failures": len(result["failures"])}, indent=2))


if __name__ == "__main__":
    main()
