"""Shared stage handoff types and filesystem context."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import numpy as np


# Ingest -> SfM/Depth/Labeling: upright JPEG metadata; width/height are pixels, timestamp nullable.
class IngestFrame(TypedDict):
    name: str
    index: int
    position: int
    timestamp_s: float | None
    source_name: str
    sharpness: float
    width: int
    height: int


# Ingest -> SfM: frames.json input listing; fps may be null for still-image directories.
class IngestManifest(TypedDict):
    source: str
    kind: str
    fps: float | None
    frames: list[IngestFrame]


# SfM -> Depth/Geometry/Training/Labeling/Bundle: registered camera/point products and counts.
class SfmManifest(TypedDict):
    frames: int
    registered: int


# Depth -> Geometry/Training/Labeling: selected/*.npz float32 HxW camera-Z in SfM units;
# NaN invalid.
# Confidence is heuristic [0,1], not calibrated probability. OpenCV axes: +x right, +y down,
# +z forward. Values are not guaranteed metric metres. Geometry reads depth/confidence;
# training also reads source metadata.
class SelectedDepth(TypedDict):
    depth: np.ndarray
    confidence: np.ndarray
    source: np.ndarray
    support: np.ndarray
    interpolated: np.ndarray


# Geometry -> Labeling/Bundle: geometry/mesh.ply vertex coordinates remain in SfM world units.
class GeometryManifest(TypedDict):
    integrated_views: int
    vertices: int
    triangles: int
    depth_units: str


# Training -> Bundle: nonempty training/scene.ply Gaussian model in SfM world frame.
class TrainingManifest(TypedDict):
    views: int
    source: str


# Labeling -> Bundle: POI/room/navigation outputs; center_m and polygon_m are floor metres, z up.
class LabelingManifest(TypedDict):
    schema_version: int
    prediction_count: int
    poi_count: int


# Bundle -> viewer: assets/<scene>/ with viewer-frame assets, nav JSON, and relative file list.
class BundleManifest(TypedDict):
    scene: str
    assets: str
    files: list[str]


def require_files(root: Path, relative_paths: tuple[str, ...], producer: str) -> None:
    """Reject an incomplete on-disk handoff before a downstream consumer reads it."""
    missing = [name for name in relative_paths if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{producer} handoff missing required files: {missing}")


# Pipeline -> selected stage: runtime context, not a filesystem artifact contract.
@dataclass
class StageContext:
    """Pipeline -> stage adapter: grouped config, source video, scene root and logger.

    Stages read their named dependency directories under output_root and publish typed
    manifests/products there. `load_solution()` reads the SfM handoff in SfM world units
    with OpenCV camera axes.
    """

    config: dict[str, Any]
    video: Path
    output_root: Path
    logger: logging.Logger

    def stage_dir(self, name: str) -> Path:
        """Return/create a canonical scene subdirectory."""
        path = self.output_root / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def load_solution(self):
        """Load every registered camera; coordinates are SfM world units, OpenCV camera axes."""
        from src.sfm import load_solution

        return load_solution(
            self.output_root / "sfm",
            self.output_root / "ingest",
            min_points=0,
            admission_policy="all_registered",
        )
