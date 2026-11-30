"""SfM camera projection and covisibility-based stereo source selection."""

import numpy as np


def observed_points(camera, points, shape):
    height, width = shape
    local = np.asarray(points) @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
    z = local[:, 2]
    k = camera.resized(width, height).intrinsics
    projected = local @ k.T
    uv = projected[:, :2] / np.maximum(z[:, None], 1e-12)
    finite = np.isfinite(uv).all(1) & np.isfinite(z) & (z > 0)
    pixel = np.rint(np.where(np.isfinite(uv), uv, -1)).astype(int)
    valid = (
        finite
        & (pixel[:, 0] >= 0)
        & (pixel[:, 0] < width)
        & (pixel[:, 1] >= 0)
        & (pixel[:, 1] < height)
    )
    return pixel[valid], z[valid]


def model_camera(camera, metres_per_unit=1.0):
    """Niantic uses edge-based pixel coordinates and world-from-camera in metres."""
    if not np.isfinite(metres_per_unit) or metres_per_unit <= 0:
        raise ValueError("metres_per_unit must be finite and positive")
    k = np.eye(4, dtype=np.float32)
    k[:3, :3] = camera.intrinsics
    k[:2, 2] += 0.5
    pose = np.array(camera.camera_to_world, dtype=np.float32, copy=True)
    pose[:3, 3] *= metres_per_unit
    return k, pose


def choose_sources(solution, count=7, min_angle=1.0, max_angle=45.0):
    """Rank shared tracks by their actual triangulation angle, reject zero baseline."""
    if count < 2:
        raise ValueError("MVSAnywhere requires at least two source views")
    centres = np.stack([c.centre for c in solution.cameras])
    scores = [{} for _ in centres]
    for point, views in zip(solution.points, solution.point_views, strict=True):
        views = np.unique(views).astype(int)
        rays = point - centres[views]
        norm = np.linalg.norm(rays, axis=1)
        for a, i in enumerate(views):
            for b, j in enumerate(views):
                if (
                    i == j
                    or norm[a] <= 0
                    or norm[b] <= 0
                    or np.linalg.norm(centres[i] - centres[j]) < 1e-8
                ):
                    continue
                angle = np.degrees(
                    np.arccos(np.clip(np.dot(rays[a], rays[b]) / (norm[a] * norm[b]), -1, 1))
                )
                if min_angle <= angle <= max_angle:
                    scores[i][int(j)] = scores[i].get(int(j), 0) + 1
    return [sorted(score, key=lambda j: (-score[j], j))[:count] for score in scores]
