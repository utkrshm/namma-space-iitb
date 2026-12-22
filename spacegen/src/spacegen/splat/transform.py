"""Similarity transforms of Gaussian PLY geometry."""

import numpy as np
from scipy.spatial.transform import Rotation

_XYZ = ('x', 'y', 'z')
_SCALE = ('scale_0', 'scale_1', 'scale_2')
_ROT = ('rot_0', 'rot_1', 'rot_2', 'rot_3')


def transform_gaussian_vertices(
    vertices: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
    *,
    convention: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a transformed copy and float64 positions for spatial queries.

    Local to world: x' = scale * rotation @ x + translation. The caller must
    confirm natural log radii and scalar-first quaternions; PLY field names
    alone cannot establish this. Non-geometry fields (including SH) are copied.
    """
    names = vertices.dtype.names or ()
    fields = {key for key in names if key.startswith(('scale_', 'rot_'))}
    if convention != 'log_wxyz' or fields != set(_SCALE + _ROT):
        raise ValueError('Expected log_wxyz: scale_0..2 and rot_0..3 only')
    if vertices.ndim != 1 or any(
        k not in names or vertices.dtype[k].kind != 'f' for k in _XYZ + _SCALE + _ROT
    ):
        raise ValueError('Expected floating-point Gaussian geometry fields')

    r = np.asarray(rotation, dtype=float)
    t = np.asarray(translation, dtype=float)
    if not np.isfinite(scale) or scale <= 0 or t.shape != (3,) or not np.isfinite(t).all():
        raise ValueError('Expected positive finite scale and finite translation vector')
    if r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or np.linalg.det(r) < 0:
        raise ValueError('Expected a proper rotation matrix')

    out = vertices.copy()
    xyz = np.column_stack([vertices[k] for k in _XYZ]).astype(float)
    positions = (scale * (r @ xyz.T)).T + t
    for key, values in zip(_XYZ, positions.T, strict=True):
        out[key] = values
    for key in _SCALE:
        out[key] += np.log(scale)

    if len(vertices):
        quats = np.column_stack([vertices[k] for k in _ROT])
        local = Rotation.from_quat(quats, scalar_first=True)
        world = Rotation.from_matrix(r) * local
        for key, values in zip(_ROT, world.as_quat(scalar_first=True).T, strict=True):
            out[key] = values
    return out, positions
