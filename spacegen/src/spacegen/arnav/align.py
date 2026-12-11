"""Fit the transform from ARCore's world to the floor frame from localised photos.

Both frames know gravity, so the fit has 4 unknowns plus scale: yaw about the vertical,
x/y/z translation and one scale factor (``floor metres = scale × ARCore metres``; ARCore is
metric, so a scale far from 1 means the run's camera-height scale prior was off).

Each sample pairs a photo's ARCore camera pose with the pose the localiser found for the same
photo. Yaw comes from the cameras' orientations (one sample is enough), translation from the
camera centres, and scale only once the samples span ``min_scale_baseline_m`` horizontally.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

# ARCore world (+Y up) → a z-up frame: x → x, y → z, z → -y.
ARCORE_TO_ZUP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
# OpenGL camera axes (x right, y up, -z forward) → COLMAP camera axes (x right, y down, z forward).
GL_TO_COLMAP = np.diag([1.0, -1.0, -1.0])


def arcore_to_zup(arcore_from_glcam: np.ndarray) -> np.ndarray:
    """4×4 ARCore camera pose → pose of the COLMAP-axes camera in the z-up ARCore frame."""
    pose = np.eye(4)
    pose[:3, :3] = ARCORE_TO_ZUP @ arcore_from_glcam[:3, :3] @ GL_TO_COLMAP
    pose[:3, 3] = ARCORE_TO_ZUP @ arcore_from_glcam[:3, 3]
    return pose


def gl_to_colmap_camera(rotation_gl: np.ndarray) -> np.ndarray:
    return rotation_gl @ GL_TO_COLMAP


def yaw_of(rotation: np.ndarray) -> float:
    """Rotation about z that best explains a (nearly yaw-only) 3×3 rotation."""
    return math.atan2(rotation[1, 0] - rotation[0, 1], rotation[0, 0] + rotation[1, 1])


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


@dataclass
class Sample:
    zup_from_cam: np.ndarray  # 4×4, metres
    floor_from_cam: np.ndarray  # 4×4, metres
    weight: float
    stamp: float


@dataclass
class ArcoreAlignment:
    """Running fit; add samples as photos are localised, read ``floor_from_arcore``."""

    window: int = 6  # newest samples kept (ARCore drifts, so old samples age out)
    min_scale_baseline_m: float = 2.0
    scale_limits: tuple[float, float] = (0.75, 1.33)
    outlier_m: float = 0.75
    outlier_deg: float = 12.0
    samples: list[Sample] = field(default_factory=list)
    yaw: float = 0.0
    scale: float = 1.0
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rejected: int = 0

    @property
    def ready(self) -> bool:
        return bool(self.samples)

    def add(
        self, arcore_from_glcam: np.ndarray, floor_from_cam: np.ndarray, weight: float = 1.0
    ) -> dict:
        """Add one localised photo. Returns whether it was accepted and the fit's residuals."""
        sample = Sample(
            arcore_to_zup(np.asarray(arcore_from_glcam, float)),
            np.asarray(floor_from_cam, float),
            weight,
            time.time(),
        )
        if len(self.samples) >= 2:
            predicted = self.floor_from_zup() @ sample.zup_from_cam
            offset = np.linalg.norm(predicted[:3, 3] - sample.floor_from_cam[:3, 3])
            turn = abs(math.degrees(yaw_of(sample.floor_from_cam[:3, :3] @ predicted[:3, :3].T)))
            if offset > self.outlier_m or turn > self.outlier_deg:
                self.rejected += 1
                # Several rejections in a row mean ARCore jumped (relocalised): start again.
                if self.rejected < 3:
                    return {"accepted": False, "offset_m": offset, "turn_deg": turn}
                self.samples = []
        self.rejected = 0
        self.samples = [*self.samples, sample][-self.window :]
        self._fit()
        return {"accepted": True, **self.residuals()}

    def _fit(self) -> None:
        weights = np.array([s.weight for s in self.samples])
        yaws = [yaw_of(s.floor_from_cam[:3, :3] @ s.zup_from_cam[:3, :3].T) for s in self.samples]
        self.yaw = math.atan2((weights * np.sin(yaws)).sum(), (weights * np.cos(yaws)).sum())
        rotation = rot_z(self.yaw)

        source = np.array([rotation @ s.zup_from_cam[:3, 3] for s in self.samples])
        target = np.array([s.floor_from_cam[:3, 3] for s in self.samples])
        mean_s = (weights[:, None] * source).sum(0) / weights.sum()
        mean_t = (weights[:, None] * target).sum(0) / weights.sum()
        spread = np.linalg.norm((source - mean_s)[:, :2], axis=1)
        self.scale = 1.0
        if spread.max(initial=0) * 2 >= self.min_scale_baseline_m:
            centred_s, centred_t = (source - mean_s)[:, :2], (target - mean_t)[:, :2]
            scale = (weights * (centred_s * centred_t).sum(1)).sum() / (
                weights * (centred_s**2).sum(1)
            ).sum()
            self.scale = float(np.clip(scale, *self.scale_limits))
        self.translation = mean_t - self.scale * mean_s

    def floor_from_zup(self) -> np.ndarray:
        matrix = np.eye(4)
        matrix[:3, :3] = self.scale * rot_z(self.yaw)
        matrix[:3, 3] = self.translation
        return matrix

    def floor_from_arcore(self) -> np.ndarray:
        """4×4 taking ARCore world points (metres, +Y up) to floor-frame points."""
        zup = np.eye(4)
        zup[:3, :3] = ARCORE_TO_ZUP
        return self.floor_from_zup() @ zup

    def arcore_from_floor(self) -> np.ndarray:
        return np.linalg.inv(self.floor_from_arcore())

    def residuals(self) -> dict:
        fit = self.floor_from_zup()
        offsets = [
            np.linalg.norm((fit @ s.zup_from_cam)[:3, 3] - s.floor_from_cam[:3, 3])
            for s in self.samples
        ]
        return {
            "samples": len(self.samples),
            "yaw_deg": math.degrees(self.yaw),
            "scale": self.scale,
            "residual_m_max": float(max(offsets, default=0.0)),
        }
