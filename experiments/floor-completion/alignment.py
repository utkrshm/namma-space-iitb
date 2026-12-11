"""Align independent camera centres to supplied cameras, never using floor evidence."""

import numpy as np


def fit_sim3(source, target):
    """Return s, R, t for target = s * source @ R.T + t."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("Expected matching Nx3 camera centers")
    if len(source) < 3 or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Need at least three finite camera centers")
    x, y = source - source.mean(0), target - target.mean(0)
    if np.linalg.matrix_rank(x) < 2 or np.linalg.matrix_rank(y) < 2:
        raise ValueError("Camera centers are degenerate for Sim3")
    u, singular, vt = np.linalg.svd(y.T @ x / len(x))
    signs = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    rotation = u @ signs @ vt
    scale = float(np.sum(singular * np.diag(signs)) / np.mean(np.sum(x * x, axis=1)))
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Invalid Sim3 scale")
    translation = target.mean(0) - scale * (rotation @ source.mean(0))
    return scale, rotation, translation


def robust_sim3(source, target, threshold, iterations=1000, seed=0):
    """RANSAC on camera-center anchors; threshold is in target units."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Anchor threshold must be positive")
    fit_sim3(source, target)  # validate input before sampling
    rng = np.random.default_rng(seed)
    best = np.zeros(len(source), bool)
    for _ in range(iterations):
        sample = rng.choice(len(source), 3, replace=False)
        try:
            scale, rotation, translation = fit_sim3(source[sample], target[sample])
        except ValueError:
            continue
        residual = np.linalg.norm(scale * source @ rotation.T + translation - target, axis=1)
        mask = residual < threshold
        if mask.sum() > best.sum():
            best = mask
    if best.sum() < 3:
        raise ValueError("No nondegenerate Sim3 anchor consensus")
    # Refit, then regenerate the mask from that final transform. The previous
    # mask came from the pre-refit hypothesis and can disagree at the threshold.
    for _ in range(5):
        scale, rotation, translation = fit_sim3(source[best], target[best])
        residual = np.linalg.norm(scale * source @ rotation.T + translation - target, axis=1)
        updated = residual < threshold
        if updated.sum() < 3:
            raise ValueError("Final Sim3 fit has fewer than three consensus anchors")
        if np.array_equal(updated, best):
            break
        best = updated
    scale, rotation, translation = fit_sim3(source[best], target[best])
    residual = np.linalg.norm(scale * source @ rotation.T + translation - target, axis=1)
    best = residual < threshold
    if best.sum() < 3:
        raise ValueError("Final Sim3 fit has fewer than three consensus anchors")
    return scale, rotation, translation, best, residual
