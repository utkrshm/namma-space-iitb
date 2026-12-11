"""The floor: the horizontal plane people walk on under the camera path.

SfM leaves the world in an arbitrary rotation and scale; this module finds the floor
plane in it, and with it "up" and the camera height (the length unit of every later
stage). Keeping the plane with the most SfM points is wrong in bedrooms: a patterned
bedsheet carries more points than plain floor tiles, and the bed top won in two of three
test rooms (camera height ×1.6 too small, up tilted 2–3°).

Method (every tolerance is in camera heights; the estimate is repeated with the new
camera height until it settles):

1. **Up guesses.** The cameras' mean image-up direction (people hold phones upright on
   average) and the direction most perpendicular to all camera x axes (people rarely
   roll the phone; right even when the video looks straight down). The guess whose
   strongest plane below the cameras has more points is used.
2. **Layers.** Sequential RANSAC on the points (SfM, plus dense depth when given) clearly
   below the cameras: the best plane, its points removed, repeated; later planes stay
   parallel to the first within ``HORIZONTAL_DEG``.
3. **Surfaces.** A layer is a real surface only when it is denser than the parallel slabs
   just above and below it (``MIN_CONTRAST``); RANSAC also cuts slabs through clutter.
4. **Reflections are not surfaces.** A glossy floor makes SfM and stereo triangulate a
   mirrored room below it, mirrored ceiling included, which is itself a horizontal plane
   (and the lowest one). A layer is *virtual* when its points, mirrored across a higher
   surface, land on real points clearly more often than a control (the same mirror
   shifted up and down); when it lies almost entirely under the footprint of a higher
   surface (it could only be seen through it); or when it lies below a surface and its
   SfM tracks are much shorter than the capture's (reflections are view-dependent, so
   few views agree on them).
5. **Choice.** Nothing real can be seen below the floor from above, so a bed, table or
   sofa top always has a real surface below it: the floor is the *lowest* real surface.
   A higher surface is a raised floor level when the cameras over it are held higher
   above the lower surface by at least half the gap (people hold the phone at their
   usual height above whatever they stand on; over a bed they do not), or when it is at
   least ``LEVEL_AREA`` times the lower surface's area with more cameras over it
   (furniture is smaller than the floor it stands on). Among levels, the one with most
   cameras directly over it is the floor; several levels are reported as
   ``multi_level``.

Input contract (`estimate_floor`): ``camera_to_world`` [C,4,4] (OpenCV camera axes),
``points`` [N,3] world (SfM units), optional ``tracks`` [N] (views per SfM point) and
``dense`` [M,3] world points from dense depth (see `dense_points`).

Output: `FloorEstimate` with ``normal`` (world, unit, pointing up), ``offset`` (the floor
is ``{x : normal · x = offset}``), ``camera_height`` (median camera height above it,
world units), ``found``, ``confidence`` (0–1) and ``evidence`` (JSON-ready; lengths in
camera heights of ``layer_unit`` world units, areas in camera heights²): every layer with its
measures and why it won or lost.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Tolerances, in camera heights unless stated otherwise.
INLIER_DISTANCE = 0.02  # a point on a plane (≈ 3 cm at 1.5 m)
REMOVE_DISTANCE = 0.05  # removed around a found layer (a thick quilt is one layer)
BELOW_CAMERAS = 0.2  # candidates lie this far under the lowest 5% of cameras
MERGE_HEIGHT = 0.06  # two layers closer than this are one
GUESS_DEG = 30.0  # the first layer's tilt from the up guess
HORIZONTAL_DEG = 10.0  # later layers' tilt from the first
MAX_LAYERS = 8
MIN_SUPPORT = 80  # points, and at least MIN_SUPPORT_SHARE of the candidates
MIN_SUPPORT_SHARE = 0.01
PLAN_CELL = 0.25  # plan grid cell for areas
MIN_AREA = 0.5  # camera heights² (≈ 1.1 m²)
MIN_CONTRAST = 2.0  # layer points ÷ mean points of parallel slabs 3–4 widths away
COVER_POINTS = 3  # points that make a plan cell of a higher surface opaque
SEEN_THROUGH = 0.8  # share of a layer's cells under a higher surface that marks a reflection
MIRROR_DISTANCE = 0.05  # a mirrored point has a partner within this distance
MIRROR_SHIFT = 0.15  # the control moves the mirrored points up and down by this much
MIRROR_EXCESS = 0.15  # mirror share minus control share that marks a reflection
SHORT_TRACKS = 0.5  # track median ÷ capture median under which a lower layer is virtual
DIRECTLY_UNDER = 0.15  # plan distance at which a surface point is under a camera
MIN_CAMERAS = 5  # cameras over a surface needed to compare camera heights
LEVEL_RISE = 0.5  # share of the gap by which cameras over a raised level stand higher
LEVEL_AREA = 2.0  # a higher surface this many times the lower one's area is no furniture


@dataclass
class FloorEstimate:
    normal: np.ndarray  # world, unit, pointing up
    offset: float  # floor plane: normal · x = offset (world units)
    camera_height: float  # world units
    found: bool
    confidence: float  # 0–1
    evidence: dict = field(default_factory=dict)


def up_guesses(camera_to_world: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """The cameras' mean up (−y) and the direction most perpendicular to every x axis."""
    mean_up = -camera_to_world[:, :3, 1].mean(0)
    mean_up /= np.linalg.norm(mean_up)
    x_axes = camera_to_world[:, :3, 0]
    _, vectors = np.linalg.eigh(x_axes.T @ x_axes)
    level_up = vectors[:, 0] * (1.0 if vectors[:, 0] @ mean_up >= 0 else -1.0)
    return [("mean_image_up", mean_up), ("level_x_axes", level_up)]


def ransac_plane(
    points: np.ndarray,
    prior_up: np.ndarray,
    threshold: float,
    rng,
    max_deg=30.0,
    iterations=2000,
    score_points=5000,
):
    """Best plane ``(normal, offset, inliers)`` with the normal within ``max_deg`` of
    ``prior_up``, refitted by least squares on its inliers (twice, re-collecting them).
    Hypotheses are scored on at most ``score_points`` points, at random. ``(None, None,
    all False)`` when there is no such plane."""
    nothing = (None, None, np.zeros(len(points), bool))
    if len(points) < 3:
        return nothing
    scored = points
    if len(points) > score_points:
        scored = points[rng.choice(len(points), score_points, replace=False)]

    samples = points[rng.integers(0, len(points), (iterations, 3))]
    normals = np.cross(samples[:, 1] - samples[:, 0], samples[:, 2] - samples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    usable = lengths > 1e-12
    normals[usable] /= lengths[usable, None]
    normals *= np.where(normals @ prior_up < 0, -1.0, 1.0)[:, None]
    usable &= normals @ prior_up >= np.cos(np.radians(max_deg))
    best, best_count = None, 0
    for normal, sample in zip(normals[usable], samples[usable, 0], strict=True):
        count = int((np.abs((scored - sample) @ normal) < threshold).sum())
        if count > best_count:
            best, best_count = (normal, float(sample @ normal)), count
    if best is None:
        return nothing

    normal, offset = best
    inliers = np.abs(points @ normal - offset) < threshold
    for _ in range(2):
        chosen = points[inliers]
        if len(chosen) < 3:
            break
        centre = chosen.mean(0)
        _, _, axes = np.linalg.svd(chosen - centre, full_matrices=False)
        normal = axes[2] * np.sign(axes[2] @ prior_up)
        offset = float(centre @ normal)
        inliers = np.abs(points @ normal - offset) < threshold
    return normal, offset, inliers


def _plan(points: np.ndarray, up: np.ndarray) -> np.ndarray:
    """2D plan coordinates (an orthonormal basis of the plane perpendicular to ``up``)."""
    helper = np.eye(3)[np.argmin(np.abs(up))]
    first = np.cross(up, helper)
    first /= np.linalg.norm(first)
    return np.c_[points @ first, points @ np.cross(up, first)]


def _cells(plan: np.ndarray, unit: float, min_points: int = 1) -> set:
    """Plan cells (``PLAN_CELL`` camera heights wide) holding at least ``min_points``."""
    cells, counts = np.unique(
        np.floor(plan / (PLAN_CELL * unit)).astype(np.int64), axis=0, return_counts=True
    )
    return set(map(tuple, cells[counts >= min_points]))


def _area(plan: np.ndarray, unit: float) -> float:
    """Occupied plan area in camera heights²."""
    return float(len(_cells(plan, unit)) * PLAN_CELL**2)


def _candidates(points, up, centres, unit, rng):
    """Indices of the points clearly below the cameras (at most 30 000, at random)."""
    cut = np.percentile(centres @ up, 5) - BELOW_CAMERAS * unit
    candidates = np.flatnonzero(points @ up < cut)
    if len(candidates) > 30000:
        candidates = np.sort(rng.choice(candidates, 30000, replace=False))
    return candidates


def _find_layers(points, candidates, up, unit, min_support, rng):
    """Sequential RANSAC: ``[(normal, offset, inliers)]``, ``inliers`` indexing ``points``."""
    layers = []
    remaining = candidates
    reference, max_deg = up, GUESS_DEG
    for _ in range(MAX_LAYERS):
        normal, offset, inliers = ransac_plane(
            points[remaining], reference, INLIER_DISTANCE * unit, rng, max_deg
        )
        if normal is None or inliers.sum() < min_support:
            break
        near = np.abs(points[candidates] @ normal - offset) < INLIER_DISTANCE * unit
        layers.append((normal, offset, candidates[near]))
        remaining = remaining[np.abs(points[remaining] @ normal - offset) >= REMOVE_DISTANCE * unit]
        # Horizontal surfaces are parallel: later layers follow the first one.
        reference, max_deg = layers[0][0], HORIZONTAL_DEG
    return layers


def _merge_layers(layers, centres, unit):
    """Joins layers less than ``MERGE_HEIGHT`` apart under the mean camera."""
    merged = []
    centre = centres.mean(0)
    for normal, offset, inliers in layers:
        for index, (other_normal, other_offset, other_inliers) in enumerate(merged):
            gap = abs((centre @ normal - offset) - (centre @ other_normal - other_offset))
            if gap < MERGE_HEIGHT * unit and normal @ other_normal > np.cos(np.radians(3)):
                merged[index] = (other_normal, other_offset, np.union1d(other_inliers, inliers))
                break
        else:
            merged.append((normal, offset, inliers))
    return merged


def _mirror_share(source, normal, offset, tree, unit, shift=0.0):
    """Share of ``source`` points whose mirror image across the plane (moved ``shift``
    camera heights along its normal) has a point of ``tree`` within ``MIRROR_DISTANCE``."""
    if not len(source):
        return 0.0
    distance = source @ normal - offset
    mirrored = source - 2 * distance[:, None] * normal + shift * unit * normal
    found, _ = tree.query(mirrored, distance_upper_bound=MIRROR_DISTANCE * unit)
    return float(np.isfinite(found).mean())


def _measure_layers(layers, points, is_dense, tracks, centres, unit, rng):
    """Per layer, highest first: the measures the choice uses (module docstring)."""
    from scipy.spatial import cKDTree

    sfm_tracks = tracks[~is_dense] if tracks is not None else np.zeros(0)
    track_median = float(np.median(sfm_tracks)) if len(sfm_tracks) else None
    measured = []
    for normal, offset, inliers in layers:
        sfm = inliers[~is_dense[inliers]]
        layer_tracks = tracks[sfm] if tracks is not None else np.zeros(0)
        # A surface stands out from the slabs just above and below it; a slab cut
        # through clutter does not.
        distance = points @ normal - offset
        sides = [
            np.sum(np.abs(distance - shift * INLIER_DISTANCE * unit) < INLIER_DISTANCE * unit)
            for shift in (-4, -3, 3, 4)
        ]
        measured.append(
            {
                "normal": normal,
                "offset": offset,
                "points": points[inliers],
                "camera_drop": float(np.median(centres @ normal - offset)) / unit,
                "support": len(inliers),
                "support_sfm": len(sfm),
                "support_dense": int(len(inliers) - len(sfm)),
                "area": _area(_plan(points[inliers], normal), unit),
                "contrast": len(inliers) / max(1.0, float(np.mean(sides))),
                "track_ratio": (
                    float(np.median(layer_tracks)) / track_median
                    if len(layer_tracks) >= 20 and track_median
                    else None
                ),
            }
        )
    measured.sort(key=lambda layer: layer["camera_drop"])

    # Seen through: the share of a layer's plan cells that a higher surface also covers.
    # Nothing can be seen through an opaque floor, so such a layer is a reflection.
    for index, lower in enumerate(measured):
        cells = _cells(_plan(lower["points"], lower["normal"]), unit)
        covered = set()
        for upper in measured[:index]:
            if upper["contrast"] >= MIN_CONTRAST:
                covered |= _cells(_plan(upper["points"], lower["normal"]), unit, COVER_POINTS)
        lower["under_share"] = len(cells & covered) / max(1, len(cells))

    # Reflections: a lower layer mirrored across a higher surface lands on real points.
    tree = cKDTree(points)
    for lower in measured:
        lower["mirror"] = None
        count = len(lower["points"])
        sample = lower["points"][rng.choice(count, min(count, 3000), replace=False)]
        for upper_index, upper in enumerate(measured):
            if upper["camera_drop"] >= lower["camera_drop"] - MERGE_HEIGHT:
                continue
            if upper["contrast"] < MIN_CONTRAST:
                continue
            plane = (upper["normal"], upper["offset"])
            share = _mirror_share(sample, *plane, tree, unit)
            control = np.mean(
                [
                    _mirror_share(sample, *plane, tree, unit, s)
                    for s in (MIRROR_SHIFT, -MIRROR_SHIFT)
                ]
            )
            if lower["mirror"] is None or share - control > lower["mirror"]["excess"]:
                lower["mirror"] = {
                    "across_layer": upper_index,
                    "share": share,
                    "control": float(control),
                    "excess": share - float(control),
                }
    return measured


def _judge(measured, min_support):
    """Writes ``tilt_deg`` and a ``verdict`` into each layer; returns the real surfaces'
    indices (highest first)."""
    first = max(measured, key=lambda layer: layer["support"])
    for layer in measured:
        cosine = np.clip(layer["normal"] @ first["normal"], -1, 1)
        layer["tilt_deg"] = float(np.degrees(np.arccos(cosine)))
        has_upper = any(
            other["camera_drop"] < layer["camera_drop"] and other["contrast"] >= MIN_CONTRAST
            for other in measured
        )
        mirror, ratio = layer["mirror"], layer["track_ratio"]
        if layer["tilt_deg"] > HORIZONTAL_DEG:
            layer["verdict"] = "not horizontal"
        elif layer["support"] < min_support:
            layer["verdict"] = "too few points"
        elif layer["area"] < MIN_AREA:
            layer["verdict"] = "too small"
        elif layer["contrast"] < MIN_CONTRAST:
            layer["verdict"] = "not a surface: no denser than the slabs beside it"
        elif mirror is not None and mirror["excess"] >= MIRROR_EXCESS:
            layer["verdict"] = f"reflection: mirror image across layer {mirror['across_layer']}"
        elif layer["under_share"] >= SEEN_THROUGH:
            layer["verdict"] = "reflection: seen through a higher surface"
        elif has_upper and ratio is not None and ratio < SHORT_TRACKS:
            layer["verdict"] = "reflection: short tracks below another surface"
        else:
            layer["verdict"] = "surface"
    return [i for i, layer in enumerate(measured) if layer["verdict"] == "surface"]


def _ground_under_cameras(measured, surfaces, centres, unit) -> np.ndarray:
    """Per camera, the index of the highest surface with a point within
    ``DIRECTLY_UNDER`` of it in plan (−1: no surface point directly beneath)."""
    from scipy.spatial import cKDTree

    ground = np.full(len(centres), -1)
    for index in surfaces:  # highest first
        layer = measured[index]
        tree = cKDTree(_plan(layer["points"], layer["normal"]))
        found, _ = tree.query(
            _plan(centres, layer["normal"]), distance_upper_bound=DIRECTLY_UNDER * unit
        )
        ground[(ground < 0) & np.isfinite(found)] = index
    for index, layer in enumerate(measured):
        layer["path_share"] = float((ground == index).mean())
    return ground


def _choose(measured, surfaces, ground, centres, unit):
    """The floor's layer index and whether there are several floor levels."""
    lowest = surfaces[-1]
    base = measured[lowest]
    above_base = centres @ base["normal"] - base["offset"]
    over_base = ground == lowest
    levels = [lowest]
    for index in surfaces[:-1]:
        layer = measured[index]
        over = ground == index
        gap = base["camera_drop"] - layer["camera_drop"]
        layer["camera_rise"] = None
        if over.sum() >= MIN_CAMERAS and over_base.sum() >= MIN_CAMERAS:
            rise = float(np.median(above_base[over]) - np.median(above_base[over_base])) / unit
            layer["camera_rise"] = rise
            if rise >= LEVEL_RISE * gap:
                layer["level_reason"] = "cameras over it are raised"
                levels.append(index)
                continue
        # Furniture is smaller than the floor it stands on; camera heights can disagree
        # when the solve drifts between parts of a capture (coorg: a sunk foyer).
        if layer["area"] >= LEVEL_AREA * base["area"] and layer["path_share"] > base["path_share"]:
            layer["level_reason"] = "larger than the lower surface, more cameras over it"
            levels.append(index)
            continue
        layer["verdict"] = "furniture: a lower surface exists, cameras over it are not raised"

    chosen = max(levels, key=lambda i: (measured[i]["path_share"], measured[i]["camera_drop"]))
    for index in levels:
        measured[index]["verdict"] = (
            "floor" if index == chosen else "other floor level: fewer cameras over it"
        )
    return chosen, len(levels) > 1


def _confidence(floor: dict, multi_level: bool) -> tuple[float, dict]:
    """0–1: the product of documented factors (each also returned)."""
    factors = {
        # Points on the plane: full at 600.
        "support": min(1.0, floor["support"] / 600),
        # Stands out from the slabs beside it: full at 4×.
        "contrast": min(1.0, floor["contrast"] / 4),
        # Plan area seen: full at 2 camera heights² (≈ 4.5 m²).
        "area": min(1.0, floor["area"] / 2),
        # Seen directly under the cameras: 0.6 when never, full from 30% of cameras.
        "under_cameras": 0.6 + 0.4 * min(1.0, floor["path_share"] / 0.3),
        # Several floor levels leave doubt about which one is "the" floor.
        "single_level": 0.7 if multi_level else 1.0,
    }
    return float(np.prod(list(factors.values()))), factors


def _pass(camera_to_world, points, is_dense, tracks, unit, seed):
    """One estimate with tolerances in ``unit`` (the current camera height guess)."""
    centres = camera_to_world[:, :3, 3]
    rng = np.random.default_rng(seed)

    # Up guess: the one whose strongest plane below the cameras has more points.
    tried = []
    for name, guess in up_guesses(camera_to_world):
        candidates = _candidates(points, guess, centres, unit, rng)
        _, _, inliers = ransac_plane(
            points[candidates], guess, INLIER_DISTANCE * unit, rng, GUESS_DEG
        )
        tried.append((int(inliers.sum()), name, guess, candidates))
    _, name, guess, candidates = max(tried, key=lambda t: t[0])
    min_support = max(MIN_SUPPORT, MIN_SUPPORT_SHARE * len(candidates))

    layers = _find_layers(points, candidates, guess, unit, min_support, rng)
    layers = _merge_layers(layers, centres, unit)
    measured = _measure_layers(layers, points, is_dense, tracks, centres, unit, rng)
    result = {
        "guess": name,
        "guess_up": guess,
        "guess_strengths": {t[1]: t[0] for t in tried},
        "measured": measured,
        "chosen": None,
        "multi_level": False,
        "unit": unit,
        "candidate_count": len(candidates),
        "min_support": float(min_support),
    }
    if not measured:
        return result

    surfaces = _judge(measured, min_support)
    ground = _ground_under_cameras(measured, surfaces, centres, unit)
    if surfaces:
        result["chosen"], result["multi_level"] = _choose(measured, surfaces, ground, centres, unit)
    return result


def _first_unit(camera_to_world, points) -> float:
    """Camera height guess before any floor is known (world units)."""
    centres = camera_to_world[:, :3, 3]
    up = up_guesses(camera_to_world)[0][1]
    spread = float(np.median(np.linalg.norm(centres - centres.mean(0), axis=1))) + 1e-9
    # Points below the median camera run from just under it to the floor (and beyond, for
    # reflections and outliers); their median depth is a robust 0.4–0.8 camera heights.
    depth = np.median(centres @ up) - points @ up
    below = depth[depth > 0]
    unit = 1.5 * float(np.median(below)) if len(below) >= 20 else 0.0
    return unit if unit > 0 else spread


def estimate_floor(
    camera_to_world: np.ndarray,
    points: np.ndarray,
    tracks: np.ndarray | None = None,
    dense: np.ndarray | None = None,
    seed: int = 0,
    max_passes: int = 4,
) -> FloorEstimate:
    """The floor plane (see the module docstring for the method and the contract)."""
    camera_to_world = np.asarray(camera_to_world, dtype=np.float64)
    centres = camera_to_world[:, :3, 3]
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    points_finite = np.isfinite(points).all(axis=1)
    points = points[points_finite]
    if tracks is not None:
        tracks = np.asarray(tracks, dtype=np.float64)[points_finite]
    dense = (
        np.zeros((0, 3))
        if dense is None
        else np.asarray(dense, dtype=np.float64).reshape(-1, 3)
    )
    dense_finite = np.isfinite(dense).all(axis=1)
    dense = dense[dense_finite]
    everything = np.vstack((points, dense))
    is_dense = np.r_[np.zeros(len(points), bool), np.ones(len(dense), bool)]
    tracks_all = None
    if tracks is not None:
        tracks_all = np.r_[np.asarray(tracks, dtype=np.float64), np.zeros(len(dense))]

    unit = _first_unit(camera_to_world, everything)
    units = [unit]
    for _ in range(max_passes):
        result = _pass(camera_to_world, everything, is_dense, tracks_all, unit, seed)
        if result["chosen"] is None:
            break
        floor = result["measured"][result["chosen"]]
        new_unit = float(np.median(centres @ floor["normal"] - floor["offset"]))
        if new_unit <= 0:
            break
        settled = abs(new_unit - unit) < 0.03 * unit
        unit = new_unit
        units.append(unit)
        if settled:
            break

    evidence = {
        "method": "lowest real surface below the cameras, or a raised level (spacegen.floor)",
        "up_guess": result["guess"],
        "guess_strengths": result["guess_strengths"],
        "camera_height_passes": units,
        "layer_unit": result["unit"],  # world units of one camera height in "layers"
        "candidate_points": result["candidate_count"],
        "min_support": result["min_support"],
        "sfm_points": len(points),
        "dense_points": len(dense),
        "nonfinite_sfm_points": int((~points_finite).sum()),
        "nonfinite_dense_points": int((~dense_finite).sum()),
        "layers": [_layer_summary(layer) for layer in result["measured"]],
        "floor_layer": result["chosen"],
        "multi_level": result["multi_level"],
    }
    if result["chosen"] is None:
        # No floor (a table-top capture): the cameras' mean up and the low points.
        up = up_guesses(camera_to_world)[0][1]
        if len(everything):
            offset = float(np.percentile(everything @ up, 2))
        else:
            offset = float((centres @ up).min()) - unit
        height = float(np.median(centres @ up - offset))
        return FloorEstimate(up, offset, height, False, 0.0, evidence)

    floor = result["measured"][result["chosen"]]
    height = float(np.median(centres @ floor["normal"] - floor["offset"]))
    confidence, factors = _confidence(floor, result["multi_level"])
    evidence["confidence_factors"] = factors
    return FloorEstimate(floor["normal"], floor["offset"], height, True, confidence, evidence)


def _layer_summary(layer: dict) -> dict:
    """JSON-ready measures of one layer."""
    keys = (
        "camera_drop",
        "support",
        "support_sfm",
        "support_dense",
        "area",
        "contrast",
        "track_ratio",
        "tilt_deg",
        "path_share",
        "under_share",
        "camera_rise",
        "level_reason",
        "mirror",
        "verdict",
    )
    summary = {key: layer.get(key) for key in keys}
    summary["normal"] = [float(v) for v in layer["normal"]]
    summary["offset"] = float(layer["offset"])  # plane: normal · x = offset (world units)
    return summary


def dense_points(run, solution, frames: int = 48, stride: int = 6, limit: int = 40000, seed=0):
    """World points [M,3] (SfM units) back-projected from the run's dense depth, or None.

    Per frame (``frames`` evenly spaced over the capture), every ``stride``-th pixel of
    ``<run>/depth/mvsa/<stem>.npy`` (MVSAnywhere z-depth, SfM units) where present, else
    ``<run>/depth/mvs/<stem>.npy`` (own MVS z-depth, SfM units), with the fitted monocular
    depth (``depth/<stem>.npy`` and ``depth/alignment.json``: inverse depth = a·mono + b)
    filling the pixels stereo left empty. Depth grids are smaller than the images; the
    cameras are resized to them (`Camera.resized`). At most ``limit`` points, at random.
    """
    depth_dir = Path(run) / "depth"
    alignment_path = depth_dir / "alignment.json"
    alignment = json.loads(alignment_path.read_text()) if alignment_path.exists() else {}
    stems = [Path(p).stem for p in solution.image_paths]
    picks = np.unique(np.linspace(0, len(stems) - 1, min(frames, len(stems))).round().astype(int))

    clouds = []
    for index in picks:
        stem = stems[index]
        depth = None
        for folder in ("mvsa", "mvs"):
            path = depth_dir / folder / f"{stem}.npy"
            if path.exists():
                depth = np.load(path).astype(np.float32)
                break
        fit, mono_path = alignment.get(stem), depth_dir / f"{stem}.npy"
        if fit and mono_path.exists():
            inverse = fit["a"] * np.load(mono_path).astype(np.float32) + fit["b"]
            mono = np.where(inverse > 1e-6, 1 / np.maximum(inverse, 1e-6), 0.0)
            depth = mono if depth is None else np.where(depth > 0, depth, mono)
        if depth is None:
            continue

        rows, columns = np.mgrid[0 : depth.shape[0] : stride, 0 : depth.shape[1] : stride]
        z = depth[rows, columns].ravel()
        keep = np.isfinite(z) & (z > 0)
        camera = solution.cameras[index].resized(depth.shape[1], depth.shape[0])
        k = camera.intrinsics
        x = (columns.ravel()[keep] - k[0, 2]) / k[0, 0] * z[keep]
        y = (rows.ravel()[keep] - k[1, 2]) / k[1, 1] * z[keep]
        to_world = camera.camera_to_world
        world = np.c_[x, y, z[keep]] @ to_world[:3, :3].T + to_world[:3, 3]
        world = world[np.isfinite(world).all(axis=1)]
        if len(world):
            clouds.append(world)
    if not clouds:
        return None

    cloud = np.vstack(clouds)
    if len(cloud) > limit:
        cloud = cloud[np.random.default_rng(seed).choice(len(cloud), limit, replace=False)]
    return cloud
