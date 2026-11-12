"""Gravity, floor, scale and areas from the solved cameras and points.

SfM leaves the world in an arbitrary rotation and scale. Later stages need "up", the
floor and a physical length unit, so this module estimates:

- **Floor and up** (`spacegen.floor`): the lowest real horizontal surface below the
  cameras (not the one with most points: a bedsheet has more than plain tiles), with
  reflections under a glossy floor rejected and raised floor levels recognised. Up is
  the floor's normal. When no floor is found (a table-top capture), up is the cameras'
  mean up direction and the floor the 2nd percentile of the points along it.
- **Camera height:** the median camera height above the floor. Lengths downstream are
  in camera heights. For a handheld phone, one camera height ≈ 1.4–1.6 m.
- **Scale** (`spacegen.scale`): metres per world unit with an error bar, from the
  camera-height prior (``assumed_camera_height_m``) and reported checks.
- **Areas:** cameras grouped by plan position with Ward clustering (cut at
  ``area_size`` camera heights), numbered in capture order. These replace hand-typed room
  time ranges.

Output: ``<run>/scene_frame.json`` with ``rotation`` (world → aligned, 3×3), ``origin``
(world point on the floor below the mean camera), ``camera_height`` (world units),
``floor_found``, ``camera_count``, ``areas`` (per area: camera indices, plan centre and
radius in camera heights), and since version 2: ``version``, ``floor_confidence`` (0–1),
``floor_evidence`` (every horizontal layer found, its measures and verdict; see
`spacegen.floor`) and ``scale`` (see `spacegen.scale`). Version 1 files (without them)
still load. In the aligned frame, z is up and the floor is z = 0. In the run file, area
camera indices count all cameras of ``splat/cameras.json`` (training and held-out) in its
order; use :func:`run_frame` to read or make it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .contracts import Camera, write_text_atomic
from .floor import dense_points, estimate_floor
from .scale import ASSUMED_CAMERA_HEIGHT_M, ceiling_height, estimate_scale, metric_depth_vote

FRAME_VERSION = 2  # 1: floor = the plane with most points; 2: `spacegen.floor`


@dataclass
class SceneFrame:
    rotation: np.ndarray  # world → aligned
    origin: np.ndarray  # world, on the floor
    camera_height: float  # world units
    floor_found: bool
    areas: list[dict]
    camera_count: int = 0  # cameras the area indices count
    floor_confidence: float | None = None  # 0–1; None in version 1 files
    floor_evidence: dict = field(default_factory=dict)
    scale: dict = field(default_factory=dict)  # `spacegen.scale.estimate_scale`
    version: int = 1

    def to_aligned(self, points: np.ndarray) -> np.ndarray:
        """World points → aligned coordinates in camera heights (z up, floor at 0)."""
        return (points - self.origin) @ self.rotation.T / self.camera_height

    def to_world(self, aligned: np.ndarray) -> np.ndarray:
        return aligned * self.camera_height @ self.rotation + self.origin

    @property
    def up(self) -> np.ndarray:
        return self.rotation[2]

    @property
    def metres_per_unit(self) -> float:
        """Metres per world unit: the stored estimate, else the camera-height prior."""
        if self.scale:
            return float(self.scale["metres_per_unit"])
        return estimate_scale(self.camera_height)["metres_per_unit"]

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "rotation": self.rotation.tolist(),
            "origin": self.origin.tolist(),
            "camera_height": self.camera_height,
            "floor_found": self.floor_found,
            "floor_confidence": self.floor_confidence,
            "camera_count": self.camera_count,
            "areas": self.areas,
            "scale": self.scale,
            "floor_evidence": self.floor_evidence,
        }

    @classmethod
    def load(cls, path) -> SceneFrame:
        value = json.loads(Path(path).read_text())
        return cls(
            np.array(value["rotation"]),
            np.array(value["origin"]),
            float(value["camera_height"]),
            bool(value["floor_found"]),
            value["areas"],
            int(value.get("camera_count", 0)),
            value.get("floor_confidence"),
            value.get("floor_evidence", {}),
            value.get("scale", {}),
            int(value.get("version", 1)),
        )


def run_frame(run, cameras: list[Camera], points=None, refresh: bool = False) -> SceneFrame:
    """The run's ``scene_frame.json``, made from ``cameras`` (all cameras of
    ``splat/cameras.json``, in order) and ``points`` (default: the run's SfM points, with
    their track lengths) when missing, stale or ``refresh``. Dense depth under
    ``<run>/depth`` (`spacegen.floor.dense_points`) adds floor evidence when present, and
    ``depth/metric/scale.json`` a reported (unused) scale vote. A file made from another
    camera list (older runs counted training cameras only) or by an older floor rule
    (version < `FRAME_VERSION`) is remade, so area indices always index ``cameras`` and
    the floor follows the current rule."""
    path = Path(run) / "scene_frame.json"
    if path.exists() and not refresh:
        frame = SceneFrame.load(path)
        if frame.camera_count == len(cameras) and frame.version >= FRAME_VERSION:
            return frame

    from .reslice import run_solution

    has_depth = (Path(run) / "depth").is_dir()
    solution = run_solution(run) if points is None or has_depth else None
    tracks = None
    if points is None:
        points = solution.points
        tracks = np.array([len(views) for views in solution.point_views])
    dense = dense_points(run, solution) if has_depth else None
    metric = metric_depth_vote(Path(run) / "depth" / "metric" / "scale.json")
    frame = estimate_frame(cameras, points, tracks=tracks, dense=dense, votes=[metric])
    write_text_atomic(path, json.dumps(frame.to_dict(), indent=1) + "\n")
    return frame


def estimate_frame(
    cameras: list[Camera],
    points: np.ndarray,
    area_size: float = 2.5,
    tracks: np.ndarray | None = None,
    dense: np.ndarray | None = None,
    assumed_camera_height_m: float = ASSUMED_CAMERA_HEIGHT_M,
    votes=(),
) -> SceneFrame:
    """The scene frame from ``cameras`` and world ``points`` (SfM units). ``tracks``
    (views per point) and ``dense`` (world points from dense depth) are optional floor
    evidence; ``votes`` are extra `spacegen.scale.ScaleVote` cues (None entries skipped)."""
    camera_to_world = np.stack([c.camera_to_world for c in cameras])
    centres = camera_to_world[:, :3, 3]
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)

    estimate = estimate_floor(camera_to_world, points, tracks, dense)
    up, floor = estimate.normal, estimate.offset
    camera_height = estimate.camera_height
    if camera_height <= 0:
        camera_height = float(np.median(np.linalg.norm(centres - centres.mean(0), axis=1))) + 1e-9

    # Aligned axes: x along the main horizontal direction of the camera path.
    horizontal = centres - centres.mean(0)
    horizontal -= np.outer(horizontal @ up, up)
    _, _, axes = np.linalg.svd(horizontal, full_matrices=False)
    across = axes[0] - (axes[0] @ up) * up
    across /= np.linalg.norm(across)
    rotation = np.stack((across, np.cross(up, across), up))
    mean_centre = centres.mean(0)
    origin = mean_centre - (mean_centre @ up - floor) * up

    ceiling = None
    if estimate.found and len(points):
        ceiling = ceiling_height(points, up, floor, centres, camera_height)
    scale = estimate_scale(
        camera_height,
        assumed_camera_height_m,
        votes=[vote for vote in votes if vote is not None],
        ceiling_height_units=ceiling,
    )

    frame = SceneFrame(
        rotation,
        origin,
        camera_height,
        bool(estimate.found),
        [],
        len(cameras),
        estimate.confidence,
        estimate.evidence,
        scale,
        FRAME_VERSION,
    )
    frame.areas = find_areas(frame.to_aligned(centres), area_size)
    return frame


def find_areas(aligned_centres: np.ndarray, area_size: float) -> list[dict]:
    """Groups of cameras no wider than ``2 × area_size`` (complete linkage on plan positions),
    numbered by first appearance in capture order."""
    from scipy.cluster.hierarchy import fcluster, linkage

    plan = aligned_centres[:, :2]
    if len(plan) < 2:
        labels = np.ones(len(plan), int)
    else:
        labels = fcluster(linkage(plan, "complete"), t=2 * area_size, criterion="distance")
    order = list(dict.fromkeys(labels.tolist()))
    areas = []
    for number, label in enumerate(order):
        members = np.flatnonzero(labels == label)
        centre = plan[members].mean(0)
        areas.append(
            {
                "name": f"Area {number + 1}",
                "cameras": members.tolist(),
                "centre": centre.tolist(),
                "radius": float(np.linalg.norm(plan[members] - centre, axis=1).max()),
            }
        )
    return areas
