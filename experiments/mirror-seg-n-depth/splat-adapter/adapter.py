"""Same-grid depth selection and world-anchored reflective surface colors.

Depth is positive camera-axis Z in metres. Pixel coordinates use integer pixel
centres; K maps camera coordinates to those pixel coordinates. world_from_camera
is a rigid 4x4 camera-to-world transform, with camera axes x right, y down, z
forward. Inputs must already share this exact camera grid.
"""

import numpy as np


def select_depth(wp2, silica, reflective):
    """Select a prior without borrowing depth across the semantic boundary."""
    wp2, silica, reflective = map(np.asarray, (wp2, silica, reflective))
    if wp2.ndim != 2 or wp2.shape != silica.shape or wp2.shape != reflective.shape:
        raise ValueError("depth and mask must have identical 2D grids")
    if reflective.dtype != np.bool_:
        raise ValueError("reflective must be a boolean visibility mask")

    selected = np.where(reflective, silica, wp2).astype(np.float32)
    selected[~np.isfinite(selected) | (selected <= 0)] = np.nan
    return selected


def gray_surface(
    rgb, surface_depth, reflective, intrinsics, world_from_camera, *, cell_m=0.05, low=169, high=211
):
    """Replace visible surface pixels with deterministic world-voxel gray.

    The caller must validate reflective surface depth and exclude occluders. Missing
    depth at a reflective pixel is rejected instead of painting the wrong surface.
    RGB is uint8; non-reflective pixels are preserved exactly.
    """
    rgb, depth, mask = map(np.asarray, (rgb, surface_depth, reflective))
    k = np.asarray(intrinsics, dtype=np.float64)
    pose = np.asarray(world_from_camera, dtype=np.float64)
    if depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or mask.shape != depth.shape:
        raise ValueError("RGB, depth and mask must share a grid")
    if rgb.dtype != np.uint8 or mask.dtype != np.bool_:
        raise ValueError("RGB must be uint8 and mask boolean")
    if not np.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("cell_m must be finite and positive")
    if not (0 <= low <= high <= 255):
        raise ValueError("gray values must be ordered bytes")
    if (
        k.shape != (3, 3)
        or pose.shape != (4, 4)
        or not np.isfinite(k).all()
        or not np.isfinite(pose).all()
    ):
        raise ValueError("invalid camera matrices")
    rotation = pose[:3, :3]
    if (
        not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
    ):
        raise ValueError("pose must be a rigid camera-to-world transform")
    if not np.allclose(k[2], [0, 0, 1]) or abs(np.linalg.det(k)) < 1e-12:
        raise ValueError("invalid intrinsics")
    if np.any(mask & (~np.isfinite(depth) | (depth <= 0))):
        raise ValueError("reflective pixels require valid visible-surface depth")

    y, x = np.nonzero(mask)
    rays = np.linalg.solve(k, np.stack((x, y, np.ones_like(x))))
    camera = rays * depth[y, x]
    world = rotation @ camera + pose[:3, 3, None]
    cells = np.floor(world / cell_m).astype(np.int64)
    # Mix the integer voxel coordinates, not their parity (which makes checks).
    with np.errstate(over="ignore"):
        cells = cells.astype(np.uint64)
        hashed = cells[0] * np.uint64(73856093)
        hashed ^= cells[1] * np.uint64(19349663)
        hashed ^= cells[2] * np.uint64(83492791)
        hashed ^= hashed >> np.uint64(30)
        hashed *= np.uint64(0xBF58476D1CE4E5B9)
        hashed ^= hashed >> np.uint64(27)
        hashed *= np.uint64(0x94D049BB133111EB)
        hashed ^= hashed >> np.uint64(31)
    values = np.where((hashed & np.uint64(1)) == 0, high, low).astype(np.uint8)

    result = rgb.copy()
    result[y, x] = values[:, None]
    return result
