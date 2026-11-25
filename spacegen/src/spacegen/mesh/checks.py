"""Geometric checks of a mesh in the floor frame (metres, z up, floor z = 0).

- `depth_agreement`: mesh depth against the splat's rendered depth, per pixel.
- `floor_check` / `ceiling_check`: horizontal surfaces near z = 0 and the ceiling height.
- `wall_layers`: how many parallel layers a wall has, from plane fits in strips along it.

Inputs are vertex positions, unit vertex normals pointing into free space and, where
needed, faces. Nothing here renders; numbers only.
"""

from __future__ import annotations

import itertools

import numpy as np


def depth_agreement(
    mesh_depth: np.ndarray, splat_depth: np.ndarray, tolerance: float = 0.05
) -> dict:
    """Relative depth error ``|mesh − splat| / splat`` over pixels where both have depth.

    ``coverage`` is the share of splat pixels the mesh covers; ``within`` the share of
    compared pixels within ``tolerance``.
    """
    mesh_depth = np.asarray(mesh_depth, float).ravel()
    splat_depth = np.asarray(splat_depth, float).ravel()
    have = splat_depth > 0
    both = have & (mesh_depth > 0)
    if not both.any():
        return {"pixels": 0, "coverage": 0.0, "median_rel": None, "within": None}
    rel = np.abs(mesh_depth[both] - splat_depth[both]) / splat_depth[both]
    return {
        "pixels": int(both.sum()),
        "coverage": float(both.sum() / max(have.sum(), 1)),
        "median_rel": float(np.median(rel)),
        "p90_rel": float(np.percentile(rel, 90)),
        "within": float((rel <= tolerance).mean()),
        "tolerance": tolerance,
    }


def face_geometry(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray):
    """Face centroids [F, 3], areas [F] (m²) and unit normals [F, 3] oriented like the
    vertex normals."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    cross = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    unit = cross / np.maximum(2 * area, 1e-12)[:, None]
    flip = np.einsum("ij,ij->i", unit, normals[faces].sum(1)) < 0
    unit[flip] *= -1
    return (a + b + c) / 3, area, unit


def floor_check(
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    min_up: float = 0.9,
    max_height: float = 0.3,
    tolerance: float = 0.02,
) -> dict:
    """Up-facing surfaces below ``max_height`` (the floor region; table tops are higher):
    share of their vertices and of their area within ``tolerance`` of z = 0, the same
    share among those within 0.1 m of the floor (``band_…``; rugs and low objects
    excluded), and their height distribution."""
    up = (normals[:, 2] >= min_up) & (vertices[:, 2] < max_height)
    centre, area, unit = face_geometry(vertices, faces, normals)
    up_faces = (unit[:, 2] >= min_up) & (centre[:, 2] < max_height)
    z = vertices[up, 2]
    if len(z) == 0:
        return {"vertices": 0}
    near = np.abs(centre[up_faces, 2]) <= tolerance
    return {
        "vertices": int(up.sum()),
        "vertex_share_within": float((np.abs(z) <= tolerance).mean()),
        "area_m2": float(area[up_faces].sum()),
        "area_share_within": float(area[up_faces][near].sum() / max(area[up_faces].sum(), 1e-12)),
        "band_vertex_share_within": float(
            (np.abs(z) <= tolerance).sum() / max((np.abs(z) <= 0.1).sum(), 1)
        ),
        "median_z_m": float(np.median(z)),
        "p05_z_m": float(np.percentile(z, 5)),
        "p95_z_m": float(np.percentile(z, 95)),
        "tolerance_m": tolerance,
        "rule": f"normal_z >= {min_up}, z < {max_height} m",
    }


def ceiling_check(
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    min_down: float = 0.9,
    min_height: float = 1.8,
) -> dict:
    """Down-facing surfaces above ``min_height``: the area-weighted mode of their height
    (5 cm bins) is the ceiling; also median, spread and the area near the mode."""
    centre, area, unit = face_geometry(vertices, faces, normals)
    down = (unit[:, 2] <= -min_down) & (centre[:, 2] > min_height)
    if not down.any():
        return {"area_m2": 0.0, "height_m": None}
    z, w = centre[down, 2], area[down]
    bins = np.arange(min_height, z.max() + 0.05, 0.05)
    hist, edges = np.histogram(z, bins=bins, weights=w)
    mode = float((edges[hist.argmax()] + edges[hist.argmax() + 1]) / 2)
    near = np.abs(z - mode) <= 0.1
    order = np.argsort(z)
    cumulative = np.cumsum(w[order])
    median = float(z[order][np.searchsorted(cumulative, cumulative[-1] / 2)])
    return {
        "area_m2": float(w.sum()),
        "height_m": mode,
        "median_m": median,
        "area_share_within_10cm": float(w[near].sum() / w.sum()),
        "rule": f"normal_z <= -{min_down}, z > {min_height} m; mode of 5 cm bins",
    }


def floor_layers(
    vertices: np.ndarray,
    normals: np.ndarray,
    square: float = 0.5,
    min_up: float = 0.9,
    band: tuple[float, float] = (-0.1, 0.25),
    min_vertices: int = 150,
) -> dict:
    """Doubled floors: up-facing vertices in the floor ``band`` are cut into ``square``
    squares and `split_layers` decides one or two layers per square (low objects on the
    floor, such as rugs, count as a layer too)."""
    up = (normals[:, 2] >= min_up) & (vertices[:, 2] >= band[0]) & (vertices[:, 2] <= band[1])
    points = vertices[up]
    if len(points) == 0:
        return {"squares": 0}
    keys = np.floor(points[:, :2] / square).astype(np.int64)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    order = np.argsort(group, kind="stable")
    bounds = np.flatnonzero(np.r_[True, np.diff(group[order]) != 0, True])
    squares, separations = 0, []
    for a, b in itertools.pairwise(bounds):
        if b - a < min_vertices:
            continue
        squares += 1
        split = split_layers(points[order[a:b], 2])
        if split is not None:
            separations.append(split[2] - split[1])
    return {
        "squares": squares,
        "square_m": square,
        "two_layer_share": len(separations) / squares if squares else None,
        "separation_median_m": _median(separations),
        "separation_p25_m": float(np.percentile(separations, 25)) if separations else None,
        "separation_p75_m": float(np.percentile(separations, 75)) if separations else None,
    }


def dominant_directions(
    normals_xy: np.ndarray, weights: np.ndarray | None = None
) -> tuple[float, float]:
    """Two orthogonal wall orientations (radians, in [0, π)) from horizontal normals: the
    peak of the orientation histogram (1° bins, smoothed, modulo 90°) and that + 90°."""
    angle = np.mod(np.arctan2(normals_xy[:, 1], normals_xy[:, 0]), np.pi / 2)
    weights = np.ones(len(angle)) if weights is None else np.asarray(weights, float)
    hist, _ = np.histogram(angle, bins=90, range=(0, np.pi / 2), weights=weights)
    kernel = np.array([1, 2, 3, 2, 1], float)
    smooth = np.convolve(np.concatenate((hist[-2:], hist, hist[:2])), kernel, "valid")
    peak = (smooth.argmax() + 0.5) * np.pi / 180

    # Refine: circular mean (period 90°) of the orientations within 5° of the peak.
    wrapped = np.angle(np.exp(4j * (angle - peak))) / 4
    near = np.abs(wrapped) <= np.radians(5)
    first = peak + np.angle(np.sum(weights[near] * np.exp(4j * wrapped[near]))) / 4
    first = float(np.mod(first, np.pi / 2))
    return first, first + np.pi / 2


def split_layers(
    offsets: np.ndarray, min_share: float = 0.2, min_gap: float = 0.02, ratio: float = 2.5
):
    """Whether 1D offsets (metres) form two layers: the best two-class split (Otsu on the
    sorted values) is kept when each class holds ``min_share``, the means are at least
    ``min_gap`` apart and the gap is ``ratio`` times the classes' mean spread.
    Returns ``(threshold, mean_low, mean_high)`` or None."""
    s = np.sort(np.asarray(offsets, float))
    n = len(s)
    if n < 10:
        return None
    lo = max(1, int(np.ceil(min_share * n)))
    hi = n - lo
    if hi <= lo:
        return None
    prefix = np.cumsum(s)
    prefix2 = np.cumsum(s * s)
    k = np.arange(lo, hi + 1)
    m1 = prefix[k - 1] / k
    m2 = (prefix[-1] - prefix[k - 1]) / (n - k)
    var1 = prefix2[k - 1] / k - m1**2
    var2 = (prefix2[-1] - prefix2[k - 1]) / (n - k) - m2**2
    within = k * var1 + (n - k) * var2
    best = int(np.argmin(within))
    a, b = m1[best], m2[best]
    spread = (np.sqrt(max(var1[best], 0)) + np.sqrt(max(var2[best], 0))) / 2
    if b - a < min_gap or b - a < ratio * spread:
        return None
    return float((s[k[best] - 1] + s[k[best]]) / 2), float(a), float(b)


def fit_plane(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares plane: unit normal, offset (n · x = d) and RMS distance."""
    centre = points.mean(0)
    _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
    normal = vt[-1]
    distance = (points - centre) @ normal
    return normal, float(normal @ centre), float(np.sqrt(np.mean(distance**2)))


def _peaks(values: np.ndarray, bin_size: float, min_count: int) -> list[float]:
    """Centres of local maxima of a smoothed histogram holding at least ``min_count``."""
    if len(values) == 0:
        return []
    edges = np.arange(values.min() - 2 * bin_size, values.max() + 3 * bin_size, bin_size)
    hist, _ = np.histogram(values, edges)
    smooth = np.convolve(hist, np.ones(5), "same")
    out = []
    for i in range(1, len(smooth) - 1):
        if smooth[i] >= min_count and smooth[i] >= smooth[i - 1] and smooth[i] > smooth[i + 1]:
            out.append(float((edges[i] + edges[i + 1]) / 2))
    return out


def wall_layers(
    vertices: np.ndarray,
    normals: np.ndarray,
    z_band: tuple[float, float],
    max_tilt: float = 0.2,
    max_turn_deg: float = 15.0,
    window: float = 0.35,
    strip: float = 0.3,
    min_strip_vertices: int = 60,
    min_wall_vertices: int = 600,
) -> dict:
    """Wall layers measured by plane fits in strips.

    Wall vertices: near-vertical normals (|n_z| ≤ ``max_tilt``) in the height band
    ``z_band`` (above most furniture). For each of the two dominant (orthogonal) wall
    orientations, walls are peaks of the offset histogram along the normal; a wall's
    vertices (offset within ``window``) are cut into ``strip``-wide pieces along it. In
    each strip `split_layers` decides one or two layers; for two, a plane is fitted to
    each and the layer distance is measured along their mean normal. ``facing`` tells
    whether both layers face the same way (a doubled copy of the surface) or opposite
    ways (the two sides of a thin slab). Single-layer strips report the plane's RMS
    residual and its tilt from vertical (``tilt_deg``).
    """
    lo, hi = z_band
    vertical = (np.abs(normals[:, 2]) <= max_tilt) & (vertices[:, 2] >= lo) & (vertices[:, 2] <= hi)
    points, nrm = vertices[vertical], normals[vertical]
    if len(points) < min_wall_vertices:
        return {"walls": [], "wall_vertices": len(points), "z_band_m": list(z_band)}
    directions = dominant_directions(nrm[:, :2])
    cos_turn = np.cos(np.radians(max_turn_deg))

    walls = []
    for theta in directions:
        n = np.array([np.cos(theta), np.sin(theta), 0.0])
        t = np.array([-n[1], n[0], 0.0])
        aligned = np.abs(nrm @ n) >= cos_turn
        p, pn = points[aligned], nrm[aligned]
        s = p @ n
        claimed = np.zeros(len(p), bool)
        peaks = _peaks(s, 0.02, min_count=min_wall_vertices // 4)
        peaks.sort(key=lambda c: -np.sum(np.abs(s - c) <= window))
        for centre in peaks:
            member = (np.abs(s - centre) <= window) & ~claimed
            if member.sum() < min_wall_vertices:
                continue
            claimed |= member
            walls.append(
                _measure_wall(p[member], pn[member], n, t, strip, min_strip_vertices, theta)
            )

    walls.sort(key=lambda w: -w["vertices"])
    strips = [s for w in walls for s in w.pop("_strips")]
    doubled = [s for s in strips if s["layers"] == 2]
    separation = np.array([s["separation_m"] for s in doubled])
    summary = {
        "z_band_m": list(z_band),
        "directions_deg": [round(np.degrees(d), 1) for d in directions],
        "wall_vertices": len(points),
        "aligned_share": float(
            np.mean(
                np.max(
                    np.abs(nrm[:, :2] @ np.array([[np.cos(d), np.sin(d)] for d in directions]).T), 1
                )
                >= cos_turn
            )
        ),
        "walls": walls,
        "strips": len(strips),
        "strips_two_layers": len(doubled),
        "two_layer_share": float(len(doubled) / max(len(strips), 1)),
        "separation_median_m": float(np.median(separation)) if len(separation) else None,
        "separation_p25_m": float(np.percentile(separation, 25)) if len(separation) else None,
        "separation_p75_m": float(np.percentile(separation, 75)) if len(separation) else None,
        "separation_same_median_m": _median(
            [s["separation_m"] for s in doubled if s["facing"] == "same"]
        ),
        "separation_opposite_median_m": _median(
            [s["separation_m"] for s in doubled if s["facing"] == "opposite"]
        ),
        "facing_same": int(sum(s["facing"] == "same" for s in doubled)),
        "facing_opposite": int(sum(s["facing"] == "opposite" for s in doubled)),
        "single_layer_tilt_median_deg": float(
            np.median([s["tilt_deg"] for s in strips if s["layers"] == 1])
        )
        if any(s["layers"] == 1 for s in strips)
        else None,
        "single_layer_rms_median_m": float(
            np.median([s["rms_m"] for s in strips if s["layers"] == 1])
        )
        if any(s["layers"] == 1 for s in strips)
        else None,
    }
    return summary


def _median(values) -> float | None:
    return float(np.median(values)) if len(values) else None


def _measure_wall(p, pn, n, t, strip, min_strip_vertices, theta) -> dict:
    along = p @ t
    offset = p @ n
    edges = np.arange(along.min(), along.max() + strip, strip)
    strips = []
    for a, b in itertools.pairwise(edges):
        inside = (along >= a) & (along < b)
        if inside.sum() < min_strip_vertices:
            continue
        sp, sn, so = p[inside], pn[inside], offset[inside]
        split = split_layers(so)
        if split is None:
            normal, _, rms = fit_plane(sp)
            strips.append(
                {
                    "layers": 1,
                    "rms_m": rms,
                    "offset_m": float(np.median(so)),
                    "tilt_deg": float(np.degrees(np.arcsin(min(abs(normal[2]), 1.0)))),
                }
            )
            continue
        threshold = split[0]
        near, far = so <= threshold, so > threshold
        n1, _, rms1 = fit_plane(sp[near])
        n2, _, rms2 = fit_plane(sp[far])
        if n1 @ n2 < 0:
            n2 = -n2
        mean_normal = (n1 + n2) / np.linalg.norm(n1 + n2)
        separation = abs(mean_normal @ (sp[far].mean(0) - sp[near].mean(0)))
        face1 = np.sign(np.mean(sn[near] @ n))
        face2 = np.sign(np.mean(sn[far] @ n))
        strips.append(
            {
                "layers": 2,
                "separation_m": float(separation),
                "angle_deg": float(np.degrees(np.arccos(np.clip(abs(n1 @ n2), -1, 1)))),
                "rms_m": float(max(rms1, rms2)),
                "facing": "same" if face1 == face2 else "opposite",
                "offset_m": float(np.median(so)),
            }
        )
    doubled = [s for s in strips if s["layers"] == 2]
    return {
        "direction_deg": round(float(np.degrees(theta)), 1),
        "offset_m": round(float(np.median(offset)), 3),
        "length_m": round(len(strips) * strip, 2),
        "vertices": len(p),
        "strips": len(strips),
        "strips_two_layers": len(doubled),
        "separation_median_m": round(float(np.median([s["separation_m"] for s in doubled])), 3)
        if doubled
        else None,
        "_strips": strips,
    }
