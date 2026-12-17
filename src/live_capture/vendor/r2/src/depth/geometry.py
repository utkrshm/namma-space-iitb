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
    """Rank shared tracks by their actual triangulation angle, reject zero baseline.

    For every view i, each other view j scores one vote per shared track whose rays from
    the two camera centres meet at an angle in [min_angle, max_angle] degrees. Returns,
    per view, up to `count` source views ordered by votes, then index. Vectorized by
    track length; equivalent to looping over all ordered view pairs of every track.
    """
    if count < 2:
        raise ValueError("MVSAnywhere requires at least two source views")
    centres = np.stack([c.centre for c in solution.cameras]).astype(np.float64)
    n = len(centres)
    points = np.asarray(solution.points, dtype=np.float64).reshape(-1, 3)
    tracks = [np.unique(np.asarray(v)).astype(np.int64) for v in solution.point_views]
    lengths = np.array([len(t) for t in tracks], dtype=np.int64)
    votes = np.zeros(n * n, dtype=np.int64)
    for length in np.unique(lengths):
        if length < 2:
            continue
        members = np.flatnonzero(lengths == length)
        for chunk in np.array_split(members, max(1, len(members) * length * length // 4_000_000)):
            views = np.stack([tracks[k] for k in chunk])  # (m, L)
            rays = points[chunk, None, :] - centres[views]  # (m, L, 3)
            norm = np.linalg.norm(rays, axis=2)
            dots = np.einsum("mad,mbd->mab", rays, rays)
            denominator = norm[:, :, None] * norm[:, None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                angle = np.degrees(np.arccos(np.clip(dots / denominator, -1, 1)))
            baseline = np.linalg.norm(centres[views][:, :, None] - centres[views][:, None], axis=3)
            ok = (
                (norm[:, :, None] > 0)
                & (norm[:, None, :] > 0)
                & (baseline >= 1e-8)
                & (angle >= min_angle)
                & (angle <= max_angle)
            )
            ok &= ~np.eye(length, dtype=bool)[None]
            m, a, b = np.nonzero(ok)
            votes += np.bincount(views[m, a] * n + views[m, b], minlength=n * n)
    votes = votes.reshape(n, n)
    plan = []
    for i in range(n):
        candidates = np.flatnonzero(votes[i])
        order = np.lexsort((candidates, -votes[i, candidates]))
        plan.append([int(j) for j in candidates[order][:count]])
    return plan
