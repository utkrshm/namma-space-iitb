"""Camera reconstruction and frame extraction settings."""

import math
from dataclasses import dataclass, fields


def _validate_types(settings):
    for field in fields(settings):
        value = getattr(settings, field.name)
        expected = field.type
        valid = (
            isinstance(value, (int, float)) if expected is float else isinstance(value, expected)
        )
        if expected in (int, float) and isinstance(value, bool):
            valid = False
        if not valid or (expected in (int, float) and not math.isfinite(value)):
            raise ValueError(
                f"{type(settings).__name__}.{field.name} must be a finite {expected.__name__}"
            )


@dataclass(frozen=True)
class IngestConfig:
    analysis_long_side: int = 480
    max_long_side: int = 1920
    jpeg_quality: int = 95
    motion_step: float = 0.035
    max_gap_s: float = 0.75
    max_frames: int = 1200
    min_relative_sharpness: float = 0.6

    def __post_init__(self):
        _validate_types(self)
        for key in ("analysis_long_side", "max_long_side", "max_frames"):
            value = getattr(self, key)
            minimum = 3 if key == "max_frames" else 4
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"ingest.{key} must be an integer >= {minimum}")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("ingest.jpeg_quality must be between 1 and 100")
        if not self.motion_step > 0 or not self.max_gap_s > 0:
            raise ValueError("ingest.motion_step and max_gap_s must be positive")
        if not 0 <= self.min_relative_sharpness <= 1:
            raise ValueError("ingest.min_relative_sharpness must be between 0 and 1")


@dataclass(frozen=True)
class SfmConfig:
    feature_long_side: int = 1600
    max_keypoints: int = 4096
    detection_threshold: float = 0.005
    sequential_window: int = 8
    descriptor_model: str = "facebook/dinov2-base"
    retrieval_top_k: int = 10
    retrieval_min_similarity: float = 0.4
    retrieval_min_gap: int = 12
    retrieval_min_inliers: int = 60
    retrieval_max_planar_fraction: float = 0.7
    ransac_px: float = 2.0
    min_inliers: int = 25
    estimate_focal: bool = True
    loop_check: bool = True
    loop_max_rotation_deg: float = 10.0
    camera_model: str = "OPENCV"
    mapper: str = "global"
    min_registered_fraction: float = 0.9
    max_reprojection_px: float = 1.6
    fisheye_fallback: bool = True

    def __post_init__(self):
        _validate_types(self)
        if self.mapper not in ("global", "incremental"):
            raise ValueError("sfm.mapper must be 'global' or 'incremental'")
        if self.camera_model not in ("OPENCV", "OPENCV_FISHEYE", "PINHOLE", "SIMPLE_RADIAL"):
            raise ValueError("Unsupported sfm.camera_model")
        for key in (
            "feature_long_side",
            "max_keypoints",
            "sequential_window",
            "retrieval_min_gap",
            "min_inliers",
            "retrieval_min_inliers",
        ):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"sfm.{key} must be a positive integer")
        if not isinstance(self.retrieval_top_k, int) or self.retrieval_top_k < 0:
            raise ValueError("sfm.retrieval_top_k must be a nonnegative integer")
        if (
            not 0 <= self.min_registered_fraction <= 1
            or not 0 <= self.retrieval_max_planar_fraction <= 1
        ):
            raise ValueError("SfM fractions must be between 0 and 1")
        if not self.ransac_px > 0 or not self.max_reprojection_px > 0:
            raise ValueError("SfM pixel thresholds must be positive")
