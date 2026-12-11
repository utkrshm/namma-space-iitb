"""A run's localisation map: the SfM model, its cached features and the floor frame.

Inputs (all written by earlier stages, read only):
    <run>/sfm/sparse/0          COLMAP model; keypoint k of an image is ``points2D[k]``
    <run>/sfm/features/*.npz    ALIKED keypoints/descriptors per frame (``sfm.features``)
    <run>/sfm/features/descriptors.npy   DINOv2 global descriptor per frame, frame order
    <run>/frames/frames.json    frame names in capture order (the descriptor order)
    <nav>/grid.json, grid.npz   nav grid; its ``world_to_floor`` defines the floor frame
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..navmap import NavGrid, load_navgrid


@dataclass
class LocMap:
    run: Path
    names: list[str]  # frame names, capture order (row i of ``descriptors``)
    descriptors: np.ndarray  # [N, D] L2-normalised global descriptors
    features_dir: Path
    model: object  # pycolmap.Reconstruction
    image_of: dict[str, object]  # frame name → pycolmap.Image (registered only)
    grid: NavGrid
    _point_ids: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def load(cls, run: Path, nav_dir: Path) -> LocMap:
        import pycolmap

        run, nav_dir = Path(run), Path(nav_dir)
        frames = json.loads((run / "frames" / "frames.json").read_text())["frames"]
        names = [frame["name"] for frame in frames]
        features_dir = run / "sfm" / "features"
        descriptors = np.load(features_dir / "descriptors.npy")
        if len(descriptors) != len(names):
            raise ValueError(f"{len(descriptors)} descriptors for {len(names)} frames in {run}")

        model = pycolmap.Reconstruction(str(run / "sfm" / "sparse" / "0"))
        image_of = {image.name: image for image in model.images.values() if image.has_pose}
        return cls(run, names, descriptors, features_dir, model, image_of, load_navgrid(nav_dir))

    def features(self, name: str) -> dict:
        with np.load(self.features_dir / (Path(name).stem + ".npz")) as data:
            return {key: data[key] for key in data.files}

    def point_ids(self, name: str) -> np.ndarray:
        """3D point id per keypoint of a map frame (-1 where the keypoint has no 3D point)."""
        if name not in self._point_ids:
            image = self.image_of[name]
            ids = np.full(len(image.points2D), -1, np.int64)
            for k, point in enumerate(image.points2D):
                if point.has_point3D():
                    ids[k] = point.point3D_id
            self._point_ids[name] = ids
        return self._point_ids[name]

    def point_xyz(self, ids: np.ndarray) -> np.ndarray:
        return np.array([self.model.points3D[int(i)].xyz for i in ids], float).reshape(-1, 3)

    def floor_from_camera(self, cam_from_world) -> np.ndarray:
        """4×4 pose of a COLMAP camera in the floor frame (rotation columns = camera axes)."""
        rotation_wc = cam_from_world.rotation.matrix().T
        centre_w = -rotation_wc @ cam_from_world.translation
        pose = np.eye(4)
        pose[:3, :3] = self.grid.rotation @ rotation_wc
        pose[:3, 3] = self.grid.to_floor(centre_w)
        return pose
