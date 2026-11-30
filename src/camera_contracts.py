"""Camera and atomic I/O contracts.

World units are arbitrary SfM units. Camera axes are OpenCV (right, down,
forward), world_to_camera maps world to camera, and integer pixels are centres.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Camera:
    name: str
    width: int
    height: int
    intrinsics: np.ndarray
    world_to_camera: np.ndarray

    def __post_init__(self):
        k = np.array(self.intrinsics, dtype=np.float64)
        transform = np.array(self.world_to_camera, dtype=np.float64)
        if transform.shape == (3, 4):
            transform = np.vstack((transform, [0, 0, 0, 1]))
        if k.shape != (3, 3) or transform.shape != (4, 4):
            raise ValueError("Expected intrinsics [3,3] and world_to_camera [4,4]")
        if not (np.isfinite(k).all() and np.isfinite(transform).all()):
            raise ValueError("Camera matrices must be finite")
        if self.width <= 0 or self.height <= 0 or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("Image dimensions and focal lengths must be positive")
        rotation = transform[:3, :3]
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4):
            raise ValueError("Camera rotation must be orthonormal")
        k.setflags(write=False)
        transform.setflags(write=False)
        object.__setattr__(self, "intrinsics", k)
        object.__setattr__(self, "world_to_camera", transform)

    @property
    def camera_to_world(self):
        return np.linalg.inv(self.world_to_camera)

    @property
    def centre(self):
        return self.camera_to_world[:3, 3]

    def resized(self, width, height):
        sx, sy = width / self.width, height / self.height
        scale = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
        return Camera(self.name, width, height, scale @ self.intrinsics, self.world_to_camera)

    def moved(self, world_to_camera):
        return Camera(self.name, self.width, self.height, self.intrinsics, world_to_camera)

    def to_dict(self):
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "intrinsics": self.intrinsics.tolist(),
            "world_to_camera": self.world_to_camera.tolist(),
        }

    @classmethod
    def from_dict(cls, value):
        return cls(
            value["name"],
            int(value["width"]),
            int(value["height"]),
            np.asarray(value["intrinsics"]),
            np.asarray(value["world_to_camera"]),
        )


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    forward = np.asarray(target, float) - np.asarray(eye, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, (0.0, 1.0, 0.0))
    right /= np.linalg.norm(right)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    transform[:3, 3] = eye
    return np.linalg.inv(transform)


def file_stamp(path):
    stat = Path(path).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def made_from(record, cached, source):
    stamp = record.get("made_from")
    if stamp is None:
        return Path(cached).stat().st_mtime_ns >= Path(source).stat().st_mtime_ns
    return stamp == file_stamp(source)


def write_atomic(path, write):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as stream:
            write(stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_text_atomic(path, text):
    write_atomic(path, lambda stream: stream.write(text.encode()))
