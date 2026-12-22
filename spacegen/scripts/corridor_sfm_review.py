"""Review a completed corridor SpaceGen SfM export without running reconstruction.

Usage (inside the SpaceGen environment):
    uv run --no-sync python scripts/corridor_sfm_review.py RUN_DIR OUTPUT_DIR

Reads the largest COLMAP model under ``RUN_DIR/sfm/sparse`` (or ``RUN_DIR/sparse``),
plus ``frames.json`` when available for source-order timestamps. Writes JSON and a
top-down overview to OUTPUT_DIR. Camera centres and points use arbitrary SfM world units.
"""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np


def find_models(run_dir: Path) -> list[Path]:
    """Return candidate sparse model directories, excluding non-model folders."""
    roots = [run_dir / "sfm" / "sparse", run_dir / "sparse"]
    models = []
    for root in roots:
        if not root.is_dir():
            continue
        for candidate in [root, *root.iterdir()]:
            if candidate.is_dir() and any(
                (candidate / filename).exists() for filename in ("images.bin", "images.txt")
            ):
                models.append(candidate)
        if models:
            break
    if not models:
        raise FileNotFoundError(f"No COLMAP sparse model found under {run_dir}")
    return models


def load_frame_records(run_dir: Path) -> list[dict]:
    for path in (run_dir / "frames" / "frames.json", run_dir / "frames.json"):
        if path.exists():
            value = json.loads(path.read_text())
            return value.get("frames", [])
    return []


def temporal_records(model, records: list[dict]) -> list[dict]:
    by_name = {record["name"]: record for record in records if "name" in record}
    images = [image for image in model.images.values() if image.has_pose]
    images.sort(
        key=lambda image: (
            by_name.get(image.name, {}).get(
                "index", by_name.get(image.name, {}).get("position", 0)
            ),
            image.name,
        )
    )
    output = []
    for image in images:
        record = by_name.get(image.name, {})
        centre = image.projection_center()
        output.append(
            {
                "name": image.name,
                "source_index": record.get("index", record.get("position")),
                "timestamp_s": record.get("timestamp_s"),
                "centre": np.asarray(centre, dtype=float),
                "points2d": image.num_points3D,
            }
        )
    return output


def summarize(model, poses: list[dict], total_source_frames: int) -> dict:
    times = [pose["timestamp_s"] for pose in poses]
    gaps = []
    for left, right in pairwise(poses):
        if left["timestamp_s"] is not None and right["timestamp_s"] is not None:
            gaps.append((right["timestamp_s"] - left["timestamp_s"], left, right))
    longest = max(gaps, key=lambda gap: gap[0], default=None)
    centres = np.array([pose["centre"] for pose in poses], dtype=float).reshape(-1, 3)
    steps = np.linalg.norm(np.diff(centres, axis=0), axis=1) if len(centres) > 1 else np.array([])
    median_step = float(np.median(steps)) if len(steps) else None
    jump_limit = 5.0 * median_step if median_step and median_step > 0 else None
    jumps = [
        {"from": poses[index]["name"], "to": poses[index + 1]["name"], "distance": float(step)}
        for index, step in enumerate(steps)
        if jump_limit is not None and step > jump_limit
    ]
    errors = [float(point.error) for point in model.points3D.values()]
    registered = len(poses)
    coverage = registered / total_source_frames if total_source_frames else None
    reprojection = float(np.mean(errors)) if errors else None
    flags = {
        "coverage_sane": coverage is not None and coverage >= 0.70,
        "reprojection_sane": reprojection is not None and reprojection <= 2.0,
        "path_sane": not jumps,
        "timestamps_available": bool(times) and all(value is not None for value in times),
    }
    return {
        "source_frames": total_source_frames or None,
        "registered_poses": registered,
        "coverage_fraction": coverage,
        "largest_continuous_dropout_s": longest[0] if longest else None,
        "dropout_between": [longest[1]["name"], longest[2]["name"]] if longest else None,
        "sparse_points": len(model.points3D),
        "mean_reprojection_error_px": reprojection,
        "median_pose_step_world_units": median_step,
        "path_jump_threshold_world_units": jump_limit,
        "path_jumps": jumps,
        "flags": flags,
        "flag_explanations": {
            "coverage_sane": (
                "At least 70% of source frames registered; null if source frame count "
                "is unavailable."
            ),
            "reprojection_sane": "Mean COLMAP triangulated-point error is at most 2 px.",
            "path_sane": "No adjacent registered poses exceed 5× the median pose step.",
            "timestamps_available": (
                "Every registered pose has a source timestamp; dropout duration then "
                "uses those timestamps."
            ),
        },
    }


def render_overview(path: Path, poses: list[dict], points: np.ndarray) -> None:
    """Project the scene onto a horizontal plane estimated from camera rotations."""
    canvas = np.full((900, 1200, 3), 250, dtype=np.uint8)
    if not poses:
        cv2.putText(
            canvas, "No registered poses", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (30, 30, 30), 2
        )
        cv2.imwrite(str(path), canvas)
        return
    centres = np.array([pose["centre"] for pose in poses])
    up_vectors = np.array([pose["up"] for pose in poses])
    up = np.mean(up_vectors, axis=0)
    up /= max(np.linalg.norm(up), 1e-9)
    forward = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, forward)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(up, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    forward = np.cross(right, up)

    def project(values):
        return np.column_stack((values @ right, values @ forward))

    centre_xy = project(centres)
    point_xy = project(points) if len(points) else np.empty((0, 2))
    # Percentile bounds prevent a few distant sparse outliers from compressing the route.
    combined = np.vstack((centre_xy, point_xy))
    low, high = np.percentile(combined, [1, 99], axis=0)
    low = np.minimum(low, centre_xy.min(axis=0))
    high = np.maximum(high, centre_xy.max(axis=0))
    low -= np.maximum(high - low, 1e-6) * 0.04
    high += np.maximum(high - low, 1e-6) * 0.04
    span = np.maximum(high - low, 1e-6)
    scale = min(1050 / span[0], 740 / span[1])
    origin = np.array([600, 475])

    def pixel(point):
        projected = (point - (low + high) / 2) * scale
        return tuple(np.rint(origin + projected * [1, -1]).astype(int))

    for point in point_xy[:: max(1, len(point_xy) // 6000)]:
        cv2.circle(canvas, pixel(point), 1, (170, 170, 170), -1)
    colors = cv2.applyColorMap(
        np.linspace(0, 255, len(centres)).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO
    )
    for index in range(len(centres)):
        p = pixel(centre_xy[index])
        if index:
            cv2.line(canvas, pixel(centre_xy[index - 1]), p, (185, 185, 185), 2)
        cv2.circle(canvas, p, 5, tuple(int(value) for value in colors[index, 0]), -1)
    for index in sorted({0, len(centres) // 2, len(centres) - 1}):
        x, y = pixel(centre_xy[index])
        cv2.putText(
            canvas,
            f"{index + 1}: {poses[index]['name']}",
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (20, 20, 20),
            1,
        )
    cv2.putText(
        canvas,
        "Top-down XY | final solved poses revealed in capture order",
        (30, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (20, 20, 20),
        2,
    )
    cv2.putText(
        canvas,
        "gray: sparse points   blue → red: early → late",
        (30, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (20, 20, 20),
        1,
    )
    cv2.imwrite(str(path), canvas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    import pycolmap

    records = load_frame_records(args.run_dir)
    candidates = find_models(args.run_dir)
    models = [(path, pycolmap.Reconstruction(path)) for path in candidates]
    model_path, model = max(models, key=lambda item: item[1].num_reg_images())
    poses = temporal_records(model, records)
    # load_solution applies the production continuity and minimum-track admission rules.
    from spacegen.sfm import load_solution

    solution = load_solution(args.run_dir / "sfm", args.run_dir / "frames")
    admitted = {camera.name for camera in solution.cameras}
    images_by_name = {image.name: image for image in model.images.values()}
    for pose in poses:
        image = images_by_name[pose["name"]]
        pose["admitted"] = pose["name"] in admitted
        rotation = image.cam_from_world().rotation.inverse()
        pose["up"] = -np.asarray(rotation.matrix(), dtype=float)[:, 1]
    poses = [pose for pose in poses if pose["admitted"]]
    report = summarize(model, poses, len(records))
    report["model_path"] = str(model_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "corridor_sfm_review.json").write_text(json.dumps(report, indent=2) + "\n")
    points = np.array([point.xyz for point in model.points3D.values()], dtype=float).reshape(-1, 3)
    render_overview(args.output_dir / "corridor_sfm_overview.jpg", poses, points)
    print(args.output_dir / "corridor_sfm_review.json")
    print(args.output_dir / "corridor_sfm_overview.jpg")


if __name__ == "__main__":
    main()
