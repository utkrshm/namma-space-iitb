"""Exposure interpolation helpers for camera-conditioned render appearance."""

from __future__ import annotations

import numpy as np


def camera_distance_weights(centres: np.ndarray, query: np.ndarray, radius: float) -> np.ndarray:
    """Return normalized Gaussian distance weights; reject invalid or empty inputs."""
    centres = np.asarray(centres, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    if centres.ndim != 2 or query.shape != (centres.shape[1],) or not len(centres):
        raise ValueError("centres must be nonempty [N,D] and query must have shape [D]")
    if (
        not np.isfinite(centres).all()
        or not np.isfinite(query).all()
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("camera positions and positive radius must be finite")
    distance = np.linalg.norm(centres - query, axis=1) / radius
    log_weights = -0.5 * distance**2
    weights = np.exp(log_weights - log_weights.max())
    return weights / weights.sum()
