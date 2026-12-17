"""Small helpers for the web-viewer JSON contracts."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np


def transform_point(
    matrix: list[float], point: list[float] | tuple[float, float, float]
) -> list[float]:
    """Apply the viewer's row-major 4x4 world-to-viewer transform."""
    if len(matrix) != 16 or len(point) != 3:
        raise ValueError("Expected a 16-value matrix and a 3D point")
    transformed = np.asarray(matrix, dtype=float).reshape(4, 4) @ np.array([*point, 1.0])
    if transformed[3] == 0:
        raise ValueError("Transform produced a point at infinity")
    return (transformed[:3] / transformed[3]).tolist()


def validate_index(index: dict) -> None:
    """Raise ValueError unless index follows src/assets.ts SceneSummary."""
    scenes = index.get("scenes")
    if not isinstance(scenes, list):
        raise ValueError("index must contain a scenes list")
    required = {
        "id",
        "title",
        "poster",
        "splat_bytes",
        "splat_count",
        "video_duration_s",
        "pose_count",
    }
    for scene in scenes:
        if not isinstance(scene, dict) or not required.issubset(scene):
            raise ValueError("scene summary is missing required viewer fields")


def validate_scene(root: Path) -> None:
    """Check actual SceneMeta/NavBundle assets and frame agreement, not just filenames."""
    meta = json.loads((root / "meta.json").read_text())
    required = {
        "schema_version",
        "id",
        "title",
        "viewer_from_world",
        "splat",
        "video",
        "poster",
        "poses",
        "start_t",
        "minimap",
        "bounds",
        "walkable",
        "mesh",
        "nav",
    }
    if not required.issubset(meta) or meta["schema_version"] != 1:
        raise ValueError("Incomplete production SceneMeta")
    matrix = np.asarray(meta["viewer_from_world"], float).reshape(4, 4)
    if not np.isfinite(matrix).all() or np.linalg.det(matrix[:3, :3]) <= 0:
        raise ValueError("Invalid viewer_from_world")
    for key in ("splat", "video", "poses", "minimap", "walkable", "mesh", "nav"):
        path = root / meta[key]["url"]
        if (
            not path.is_file()
            or path.stat().st_size == 0
            or not path.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError(f"Missing or external scene asset: {key}")
    poses = json.loads((root / meta["poses"]["url"]).read_text())["frames"]
    if len(poses) != meta["poses"]["count"] or not poses:
        raise ValueError("Pose count does not match metadata")
    for pose in poses:
        if (
            len(pose["p"]) != 3
            or len(pose["q"]) != 4
            or not np.isclose(np.linalg.norm(pose["q"]), 1, atol=1e-5)
        ):
            raise ValueError("Invalid viewer camera pose")
    nav = json.loads((root / meta["nav"]["url"]).read_text())
    if nav["schema"] != "spacegen.nav_bundle" or nav["version"] != 1:
        raise ValueError("Invalid NavBundle schema")
    if not np.allclose(nav["transforms"]["viewer_from_world"], matrix.reshape(-1), atol=1e-9):
        raise ValueError("Splat and navigation use different viewer transforms")
    floor = nav["transforms"]["world_to_floor"]
    world_to_floor = np.eye(4)
    world_to_floor[:3, :3] = np.asarray(floor["rotation"]) * floor["metres_per_unit"]
    world_to_floor[:3, 3] = -world_to_floor[:3, :3] @ floor["origin"]
    if "viewer_from_floor" in nav["transforms"]:
        viewer_from_floor = np.asarray(nav["transforms"]["viewer_from_floor"]).reshape(4, 4)
        if not np.allclose(viewer_from_floor @ world_to_floor, matrix, atol=1e-9):
            raise ValueError("Mesh and splat use different transforms")
    grid = nav["grid"]
    if len(base64.b64decode(grid["clear_b64"])) != grid["nx"] * grid["ny"]:
        raise ValueError("Navigation grid has wrong encoded dimensions")
    pois = json.loads((root / "pois.json").read_text())["pois"]
    for poi in pois:
        if not poi.get("id") or not poi.get("label") or len(poi.get("centre_m", [])) != 3:
            raise ValueError("Invalid production POI")
        if not np.isfinite(poi["centre_m"]).all():
            raise ValueError("Nonfinite POI floor position")
        if "position" in poi:
            expected = world_to_floor @ [*poi["position"], 1.0]
            if not np.allclose(expected[:3], poi["centre_m"], atol=1e-6):
                raise ValueError("POI world and floor positions disagree")
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("Scene bundle contains symlinks")
