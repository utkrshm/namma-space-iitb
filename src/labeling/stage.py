"""Semantic room and object labeling from captured RGB-D frames."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def project_box_to_world(
    box: list[float] | tuple[float, ...],
    depth: np.ndarray,
    intrinsics: dict[str, float],
    camera_to_world: np.ndarray,
    *,
    minimum_pixels: int = 3,
) -> dict[str, Any] | None:
    """Project valid camera-Z samples within xyxy pixel box to a world centroid.

    Intrinsics are in pixels, camera coordinates use +x right, +y down, +z forward.
    Invalid, non-finite, and non-positive depth values are ignored.
    """
    if len(box) != 4 or depth.ndim != 2 or camera_to_world.shape != (4, 4):
        raise ValueError("Expected xyxy box, 2D depth map, and 4x4 camera transform")
    height, width = depth.shape
    if not np.isfinite(box).all() or not np.isfinite(camera_to_world).all():
        raise ValueError("Box and camera transform must be finite")
    x1, y1, x2, y2 = (round(float(value)) for value in box)
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    patch = depth[y1:y2, x1:x2]
    valid_y, valid_x = np.nonzero(np.isfinite(patch) & (patch > 0))
    if len(valid_x) < minimum_pixels:
        return None
    z = patch[valid_y, valid_x].astype(np.float64)
    u, v = valid_x + x1, valid_y + y1
    # A robust depth band rejects distant background/invalid-depth edges of a tight box.
    median = np.median(z)
    tolerance = max(0.05 * median, 3 * np.median(np.abs(z - median)))
    keep = np.abs(z - median) <= tolerance
    if keep.sum() >= minimum_pixels:
        z, u, v = z[keep], u[keep], v[keep]
    fx, fy, cx, cy = (float(intrinsics[key]) for key in ("fx", "fy", "cx", "cy"))
    if not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0 or fy <= 0:
        raise ValueError("Camera focal lengths must be positive")
    points = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z, np.ones_like(z)))
    world = (camera_to_world @ points.T).T[:, :3]
    center = np.median(world, axis=0)
    return {
        "position": center.tolist(),
        "point_count": len(world),
        "depth_median": float(np.median(z)),
        "bounds_world": np.quantile(world, [0.05, 0.95], axis=0).tolist(),
    }


def run(ctx: Any) -> None:
    """Run actual model inference; missing runtime/weights are fatal, never empty success."""
    from src.labeling.inference import predict_frames

    logger = getattr(ctx, "logger", None) or logging.getLogger(__name__)
    output = ctx.stage_dir("labeling")
    (output / "manifest.json").unlink(missing_ok=True)
    (output / "pois.json").unlink(missing_ok=True)
    config = ctx.config.get("labeling", {})
    predictions = predict_frames(ctx, config)
    pois = []
    for item in predictions:
        position = item.get("position")
        if not item.get("label") or not isinstance(position, (list, tuple)) or len(position) != 3:
            raise ValueError("Label backend returned a POI without label or world position")
        if not np.isfinite(position).all() or len(item.get("centre_m", [])) != 3:
            raise ValueError("Label backend returned an invalid world/floor position")
        pois.append(item)
    target = output / "pois.json"
    target.write_text(
        json.dumps(
            {"version": 1, "frame": "floor metres z up", "pois": pois}, indent=2, allow_nan=False
        )
        + "\n"
    )
    manifest = {
        "schema_version": 1,
        "model": config.get("model", "Qwen/Qwen3.5-4B"),
        "special_instructions": config.get("special_instructions", ""),
        "prediction_count": len(predictions),
        "poi_count": len(pois),
        "evidence": [item.get("evidence") for item in predictions if item.get("evidence")],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("Labeling complete: %d POIs from %d predictions", len(pois), len(predictions))
