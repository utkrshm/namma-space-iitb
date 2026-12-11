#!/usr/bin/env python3
"""Ingest the original timestamped images and run the project's full SfM solver."""

import argparse
import hashlib
import json
import logging
import math
import sys
from pathlib import Path


ROOT = Path("/home/utkarsh")
SPACEGEN = ROOT / "r2-wt/planes/spacegen"
SOURCE = ROOT / "data/3dref/seq1/images"
OUTPUT = ROOT / "namma-space-iitb-vyas/outputs/openings/actual-sfm-silica-3dgs-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    sys.path.insert(0, str(SPACEGEN / "src"))
    from spacegen.config import IngestConfig, SfmConfig
    from spacegen.ingest import ingest
    from spacegen.sfm.solve import continuity, load_solution, solve_cameras

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    source, output = args.source.resolve(), args.output.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Image source directory does not exist: {source}")
    original_images = sorted(
        path for path in source.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not original_images:
        raise ValueError(f"No supported images in {source}")
    if output.exists():
        existing_outputs = [path for path in output.iterdir() if path.name != "logs"]
        if existing_outputs:
            raise FileExistsError(f"Output must be fresh; found existing artifacts: {existing_outputs}")
    output.mkdir(parents=True, exist_ok=True)

    source_record = {
        "source": str(source),
        "image_count": len(original_images),
        "images": [{"name": path.name, "sha256": sha256(path)} for path in original_images],
        "poses_or_ground_truth_used": False,
    }
    (output / "source_manifest.json").write_text(json.dumps(source_record, indent=2) + "\n")
    config = SfmConfig()
    (output / "config.json").write_text(json.dumps({"ingest": IngestConfig().__dict__, "sfm": config.__dict__}, indent=2) + "\n")

    frames_dir = output / "frames"
    logging.info("Ingesting %d original images (timestamped source names retained in frames.json)", len(original_images))
    listing = ingest(source, frames_dir, IngestConfig())
    if listing["kind"] != "images" or len(listing["frames"]) != len(original_images):
        raise RuntimeError(f"Ingest frame count/kind mismatch: {listing['kind']} {len(listing['frames'])}")
    source_names = [frame.get("source_name") for frame in listing["frames"]]
    if source_names != [path.name for path in original_images]:
        raise RuntimeError("Ingest changed or reordered original timestamp frame IDs")

    sfm_dir = output / "sfm"
    logging.info("Running spacegen.solve_cameras using the complete default SfM configuration")
    report = solve_cameras(frames_dir, sfm_dir, config=config, device="cuda:0")
    (output / "solve_report.json").write_text(json.dumps(report, indent=2) + "\n")

    import numpy as np
    import pycolmap

    model = pycolmap.Reconstruction(sfm_dir / "undistorted" / "sparse")
    records = json.loads((frames_dir / "frames.json").read_text())["frames"]
    registered = sorted(image.name for image in model.images.values() if image.has_pose)
    registered_set = set(registered)
    names = {frame["name"] for frame in records}
    unregistered = sorted(names - registered_set)
    posed = [image for image in model.images.values() if image.has_pose]
    finite = [image for image in posed if np.all(np.isfinite(image.projection_center()))]
    errors = [float(point.error) for point in model.points3D.values() if math.isfinite(float(point.error))]
    track_lengths = [len(point.track.elements) for point in model.points3D.values()]
    continuity_report = continuity(model, records) if all(f.get("timestamp_s") is not None for f in records) else {"video": False}
    isolated_names = set(continuity_report.get("isolated", []))
    logging.info("Registered (%d): %s", len(registered), ", ".join(registered))
    logging.info("Unregistered (%d): %s", len(unregistered), ", ".join(unregistered))

    solution = load_solution(sfm_dir, frames_dir, min_points=0, admission_policy="all_registered")
    diagnostics = {
        "admission_policy": "all_registered",
        "registered_names": registered,
        "unregistered_names": unregistered,
        "registered_count": len(registered),
        "unregistered_count": len(unregistered),
        "finite_pose_count": len(finite),
        "non_finite_pose_names": sorted(set(registered) - {image.name for image in finite}),
        "load_solution_camera_count": len(solution.cameras),
        "isolated_pose_names": sorted(isolated_names),
        "isolated_pose_count": len(isolated_names),
        "point_count": model.num_points3D(),
        "track_length": {
            "count": len(track_lengths),
            "mean": float(np.mean(track_lengths)) if track_lengths else None,
            "median": float(np.median(track_lengths)) if track_lengths else None,
            "min": min(track_lengths) if track_lengths else None,
            "max": max(track_lengths) if track_lengths else None,
        },
        "reprojection_error_px": {
            "count": len(errors),
            "mean": float(np.mean(errors)) if errors else None,
            "median": float(np.median(errors)) if errors else None,
            "p95": float(np.percentile(errors, 95)) if errors else None,
            "max": max(errors) if errors else None,
        },
        "continuity": continuity_report,
        "continuity_exclusion_applied": bool(all(f.get("timestamp_s") is not None for f in records)),
        "minimum_track_points_for_admission": 0,
        "mapper_diagnostics": report.get("mappers_tried", {}),
        "solve_report": report,
        "thresholds_applied_by_this_stage": ["finite pose and intrinsics", "video continuity isolation exclusion"],
    }
    (output / "pose_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    logging.info("Admitted cameras: %d/%d; video-isolated poses excluded: %d; track cutoff bypassed; diagnostics=%s",
                 len(solution.cameras), len(registered), len(isolated_names), output / "pose_diagnostics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
