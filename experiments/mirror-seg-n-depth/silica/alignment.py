"""Align SILICA relative disparity to WP2 non-reflective camera-Z depth.

All input arrays must already share a grid. WP2 depth is camera-Z in scene
units; the returned depth retains those units. No evaluation reference is read.
"""

import cv2
import numpy as np


def resize_valid(array, size, interpolation):
    """Resize depth without inventing values across invalid source pixels."""
    valid = np.isfinite(array) & (array > 0)
    values = cv2.resize(np.where(valid, array, 0).astype(np.float32), size, interpolation=interpolation)
    weight = cv2.resize(valid.astype(np.float32), size, interpolation=interpolation)
    return np.where(weight >= 0.999999, values, np.nan)


def fit(disparity, depth, glass):
    """Fit inverse WP2 depth on predicted non-glass pixels; return depth and diagnostics."""
    if disparity.shape != depth.shape or depth.shape != glass.shape:
        raise ValueError("fit grid mismatch")
    support = (
        ~glass & np.isfinite(disparity) & (disparity > 1e-3) & np.isfinite(depth) & (depth > 1e-3)
    )
    x = disparity[support].astype(np.float64)
    y = 1.0 / depth[support].astype(np.float64)
    stats = {"support": int(x.size)}
    if x.size < 2 or np.var(x) < 1e-12:
        return None, {**stats, "failure": "insufficient or degenerate fit support"}
    a = float(np.mean((x - x.mean()) * (y - y.mean())) / np.var(x))
    b = float(y.mean() - a * x.mean())
    aligned = a * disparity.astype(np.float64) + b
    good = np.isfinite(aligned) & (aligned > 0) & np.isfinite(disparity)
    result = np.full(disparity.shape, np.nan, dtype=np.float64)
    result[good] = 1 / aligned[good]
    stats.update(
        scale=a,
        shift=b,
        fit_disparity_rmse=float(np.sqrt(np.mean((a * x + b - y) ** 2))),
        aligned_nonpositive_pixels=int((np.isfinite(aligned) & (aligned <= 0)).sum()),
        correlation=float(np.corrcoef(x, y)[0, 1]) if np.std(y) > 0 else None,
    )
    return result, stats
