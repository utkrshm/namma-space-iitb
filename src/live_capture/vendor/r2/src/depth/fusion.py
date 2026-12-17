"""Pure CPU alignment/fusion. Invalid camera-Z is NaN, never a far clipping plane."""

from __future__ import annotations

import numpy as np


def fit_inverse_depth(prediction, inverse, min_support=32, max_error=0.2):
    """Positive robust affine fit; deliberately has no image-coordinate/plane terms."""
    x, y = np.asarray(prediction).ravel(), np.asarray(inverse).ravel()
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[valid].astype(np.float64), y[valid].astype(np.float64)
    if len(x) < min_support or np.ptp(x) <= 1e-8:
        raise ValueError("insufficient diverse inverse-depth support")
    design = np.column_stack((x, np.ones_like(x)))
    keep = np.ones(len(x), bool)
    for _ in range(4):
        a, b = np.linalg.lstsq(design[keep] / y[keep, None], np.ones(keep.sum()), rcond=None)[0]
        residual = np.abs(a * x + b - y) / y
        keep = residual <= np.quantile(residual, 0.8) + 1e-10
        if keep.sum() < min_support:
            break
    error = float(np.median(residual))
    if not np.isfinite(a + b + error) or a <= 0 or error > max_error:
        raise ValueError("inverse-depth alignment failed positive-slope/residual checks")
    return {"a": float(a), "b": float(b), "error": error, "support": len(x)}


def apply_fit(prediction, fit):
    inverse = fit["a"] * np.asarray(prediction, np.float32) + fit["b"]
    valid = np.isfinite(prediction) & (prediction > 0) & np.isfinite(inverse) & (inverse > 0)
    depth = np.full(inverse.shape, np.nan, np.float32)
    np.divide(1, inverse, out=depth, where=valid)
    return depth


def fuse_depth(
    raw,
    mono,
    disparity,
    reflective,
    *,
    min_support=32,
    radius=16,
    max_error=0.2,
    fill_relative_spread=0.08,
):
    """MVSA outside masks, DA2 only in invalid exterior, SILICA within masks.

    Failed reflective pixels receive a local constant inverse-depth interpolation only
    with spatially enclosing, low-spread exterior raw stereo support. No fitted planes,
    reflective MVSA, or DA2 may supply reflective geometry. Confidence is heuristic.
    """
    raw, mono, disparity = [np.asarray(a, np.float32) for a in (raw, mono, disparity)]
    mask = np.asarray(reflective)
    if (
        raw.ndim != 2
        or any(a.shape != raw.shape for a in (mono, disparity, mask))
        or mask.dtype != bool
    ):
        raise ValueError("matching 2D grids and a boolean reflective mask required")
    if radius < 1 or min_support < 3:
        raise ValueError("positive radius and at least three supports required")
    valid_raw = np.isfinite(raw) & (raw > 0)
    stereo = ~mask & valid_raw
    fallback = ~mask & ~valid_raw & np.isfinite(mono) & (mono > 0)
    depth = np.full(raw.shape, np.nan, np.float32)
    depth[stereo], depth[fallback] = raw[stereo], mono[fallback]
    source = np.zeros(raw.shape, np.uint8)
    source[stereo], source[fallback] = 1, 2
    try:
        fit = fit_inverse_depth(disparity[stereo], 1 / raw[stereo], min_support, max_error)
        aligned = apply_fit(disparity, fit)
        use = mask & np.isfinite(aligned)
        depth[use], source[use] = aligned[use], 3
    except ValueError as exc:
        fit = {"failure": str(exc)}

    # Local interpolation is intentionally bounded: never extrapolate across an
    # unsupported component or propagate other fills into the support set.
    holes = mask & ~np.isfinite(depth) if stereo.sum() >= min_support else np.zeros_like(mask)
    for y, x in zip(*np.nonzero(holes), strict=True):
        y0, y1 = max(0, y - radius), min(raw.shape[0], y + radius + 1)
        x0, x1 = max(0, x - radius), min(raw.shape[1], x + radius + 1)
        yy, xx = np.nonzero(stereo[y0:y1, x0:x1])
        yy, xx = yy + y0, xx + x0
        if len(yy) < min_support or not (yy.min() < y < yy.max() and xx.min() < x < xx.max()):
            continue
        inv = 1 / raw[yy, xx]
        median = np.median(inv)
        if np.quantile(np.abs(inv - median), 0.9) / median > fill_relative_spread:
            continue
        weights = 1 / np.maximum((yy - y) ** 2 + (xx - x) ** 2, 1)
        depth[y, x] = 1 / np.average(inv, weights=weights)
        source[y, x] = 4

    confidence = np.zeros(raw.shape, np.float32)
    for code, score in ((1, 1.0), (2, 0.35), (3, 0.7), (4, 0.2)):
        confidence[source == code] = score
    return {
        "depth": depth,
        "confidence": confidence,
        "stereo_mask": source == 1,
        "fallback_mask": source == 2,
        "reflective_mask": mask.copy(),
        "source": source,
    }, fit
