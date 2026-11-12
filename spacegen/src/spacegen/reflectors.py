"""Openings and reflector planes: mirrors, glass and doorways, and the floor.

Used by the splat's reflection layer (`spacegen.splat.reflect`), by the seed filter and
carving (only confirmed mirrors are opaque), and by navigation (mirror and glass are
solid, a doorway must stay free).

1. **Floor.** The plane comes from `spacegen.scene_frame` (RANSAC on the SfM points
   below the cameras). It is *opaque*: nothing real lies under it. When no floor plane is
   found, only step 2 runs.
2. **Candidate openings.** A semantic segmenter (Mask2Former trained on ADE20K) marks
   ``windowpane``, ``screen door``, ``glass`` and ``mirror`` pixels in up to ``max_frames``
   training frames. It only *proposes*: its label is kept in ``labels`` and never makes a
   plane opaque. Each region's plane is fitted (RANSAC, near-vertical normals) to the depth
   just *around* it (the wall and frame it sits in); the region's pixels, cast onto that
   plane, give its extent. Regions seen in at least ``min_frames`` frames on one plane are
   merged into one opening.
3. **Decision from the capture's own geometry** (`opening_cues`, `decide`). ``V`` are the
   points seen *through* the opening at least ``DEEP_BEHIND`` camera heights behind it
   (measured depth of the region's pixels, and SfM points whose observations cross it);
   the front cloud is SfM points only (depth seeds are the region's own depth and would
   match themselves). Cues:
   - ``symmetry`` (C1): reflected across the plane, how much better ``V`` lands on front
     points than when the reflection is moved ``CONTROL_SHIFT`` along the normal,
     normalised as (raw − control) / (1 − control). Moving along the normal keeps the
     floor, ceiling and side walls (perpendicular to the plane) on themselves, as a
     doorway into a corridor does, so only a mirror image scores.
   - ``walk_through`` and ``far_seen`` / ``far_share`` (C2): consecutive camera positions
     that cross the plane inside the opening, and ``V``'s SfM points that a camera on the
     far side also observes. Either makes it a **doorway**, checked first.
   - ``depth_behind`` (C4): median distance of ``V`` behind the plane.
   - ``bottom_below_cameras``: how far the opening's lower edge lies below the median
     camera; a doorway reaches the floor (≈ 1), a window has a sill.
   The rules may abstain (``unknown``): only a confident mirror is opaque.

Thresholds are in camera heights (the median camera height above the floor of
`scene_frame`; at a true camera height of 1.4 m, 0.3 is 42 cm). They assume the floor
is the real floor; a floor found on a bed top shrinks the unit (see ``docs/PLANS.md``).

Output (also cached as ``<depth_dir>/reflectors.json``, with ``reflectors.jpg`` showing
the regions used), per plane, in parallel lists:
- ``planes`` ``[nx, ny, nz, d]`` in world (SfM) units, ``n · x + d = 0``, ``n`` pointing
  to the cameras' side; ``axes`` (two in-plane unit vectors u, v; v is up for a wall)
  and ``bounds`` ``[u min, u max, v min, v max]`` (world units; ±1e30 when unbounded);
- ``kinds``: ``floor``, ``mirror``, ``glass``, ``doorway`` or ``unknown``;
- ``opaque``: nothing real behind it (the floor, a confirmed mirror);
- ``confidence`` (0..1, a heuristic, not calibrated) and ``cues`` (the values above and
  the rule that decided), ``labels`` (the segmenter's majority label), ``frames`` and
  ``stems`` (frames that proposed it), ``mirror_match`` (= ``symmetry``);
- ``tau`` (0.03 camera heights): how far from a plane a Gaussian can still carry its
  reflection; ``height_unit`` (world units per camera height); ``version``.
Files written before version 4 have the segmenter's labels as ``kinds``; `read_reflectors`
turns them into the kinds above. `layer_planes` drops doorways (they reflect nothing) and
caps the planes the reflection layer renders.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .contracts import write_text_atomic
from .depth import near_inverse_depth, read_rgb
from .scene_frame import estimate_frame
from .sfm import Solution

SEGMENTER = "facebook/mask2former-swin-large-ade-semantic"
# ADE20K labels proposed as openings, in the order that wins a tie of the majority label.
GLASS = ("mirror", "glass", "windowpane", "screen door")
NO_BOUNDS = [-1e30, 1e30, -1e30, 1e30]
KINDS = ("floor", "mirror", "glass", "doorway", "unknown")

# Distances in camera heights.
# A reflected point matches a front point within this distance.
MATCH_DISTANCE = 0.05
# The control moves the reflection this far along the plane normal (both ways).
CONTROL_SHIFT = 0.25
# Only points at least this far behind the plane count as seen through it: a wrong plane
# through a wall puts the wall's own depth just behind it, which then matches itself.
DEEP_BEHIND = 0.3
# Fewer points behind than this: the symmetry cue abstains.
MIN_BEHIND = 30
# Symmetry that confirms a mirror (opaque) and below which a plane shows no mirror image.
MIRROR_MATCH = 0.25
GLASS_MATCH = 0.05
# Doorway: a step between consecutive cameras shorter than this crosses the plane inside
# the opening (enlarged by OPENING_MARGIN); or at least FAR_SEEN points behind, and
# FAR_SHARE of them, are also observed by a camera on the far side.
WALK_STEP = 0.5
OPENING_MARGIN = 0.1
FAR_SEEN = 5
FAR_SHARE = 0.1
# The lower edge at least this far below the median camera reaches the floor.
FLOOR_REACH = 0.8
# Bump when the cached reflectors.json would differ for the same inputs.
VERSION = 4


def find_reflectors(
    solution: Solution,
    train: list[int],
    depth_dir,
    device: str = "cuda:0",
    log=print,
    glass: bool = True,
    max_frames: int = 200,
    min_frames: int = 3,
    floor: bool = True,
    sfm_count: int | None = None,
    cache=True,
) -> dict | None:
    """The planes (see the module docstring); ``floor=False`` drops the floor plane, which
    is still estimated for the up direction and scale. ``sfm_count``: the first
    ``sfm_count`` of ``solution.points`` are SfM points (the rest are depth seeds; all are
    SfM points when None). ``cache``: True for ``<depth_dir>/reflectors.json``, a path for
    another file, False to neither read nor write one. None when no plane is left."""
    sfm_count = len(solution.points) if sfm_count is None else sfm_count
    # The cache is reused only for the same solution and settings: the re-slice preview
    # runs before the extra frames are added, and glass can be switched off.
    key = {
        "glass": glass,
        "cameras": len(solution.cameras),
        "points": len(solution.points),
        "sfm_points": sfm_count,
        "version": VERSION,
    }
    if cache is True:
        cache = Path(depth_dir) / "reflectors.json" if depth_dir is not None else None
    cache = Path(cache) if cache else None
    if cache is not None and cache.exists():
        cached = json.loads(cache.read_text())
        if cached.get("key") == key:
            return _without_floor(cached, floor)

    cameras = [solution.cameras[i] for i in train]
    frame = estimate_frame(cameras, solution.points[:sfm_count])
    height_unit = frame.camera_height
    up = np.asarray(frame.up, dtype=np.float64)
    offset = -float(up @ frame.origin)
    centres = np.stack([c.centre for c in cameras])
    if np.median(centres @ up + offset) < 0:
        up, offset = -up, -offset
    result = {"key": key, "version": VERSION, "height_unit": height_unit}
    result["tau"] = 0.03 * height_unit
    for name in ("planes", "kinds", "axes", "bounds", "opaque", "frames", "mirror_match"):
        result[name] = []
    result.update({"labels": [], "confidence": [], "cues": [], "stems": {}})
    if frame.floor_found:
        _append(result, [*up.tolist(), offset], "floor", [[0.0] * 3, [0.0] * 3], NO_BOUNDS)
        result["frames"][-1] = len(train)
    else:
        # Mirrors and windows need only the up direction and the scale.
        log("reflectors: no floor plane found; no floor reflector")

    if glass and depth_dir is not None and (Path(depth_dir) / "alignment.json").exists():
        found = _glass_planes(
            solution, train, Path(depth_dir), up, height_unit, device, log, max_frames
        )
        evidence = Evidence(solution, sfm_count, up, height_unit)
        for plane in found:
            if plane["frames"] < min_frames:
                continue
            cues = opening_cues(plane, evidence)
            kind, confidence = decide(cues)
            _append(result, plane["plane"], kind, plane["axes"], plane["bounds"])
            result["labels"][-1] = plane["kind"]
            result["confidence"][-1] = confidence
            result["cues"][-1] = cues
            result["frames"][-1] = plane["frames"]
            result["mirror_match"][-1] = cues["symmetry"]
            result["stems"][str(len(result["planes"]) - 1)] = plane["stems"]
    log(
        "reflectors: "
        + (
            ", ".join(
                f"{kind} ({label or ''} {frames} frames, {cues.get('rule', '')})"
                for kind, label, frames, cues in zip(
                    result["kinds"],
                    result["labels"],
                    result["frames"],
                    result["cues"],
                    strict=True,
                )
            )
            or "none"
        )
    )
    if cache is not None:
        write_text_atomic(cache, json.dumps(result, indent=1) + "\n")
    if not result["planes"]:
        return None
    return _without_floor(result, floor)


def _append(result: dict, plane, kind: str, axes, bounds) -> None:
    """One plane with neutral evidence fields (the caller fills them in)."""
    result["planes"].append([float(x) for x in plane])
    result["kinds"].append(kind)
    result["axes"].append(np.asarray(axes, dtype=float).tolist())
    result["bounds"].append([float(x) for x in bounds])
    result["opaque"].append(kind in ("floor", "mirror"))
    result["frames"].append(0)
    result["mirror_match"].append(None)
    result["labels"].append(None)
    result["confidence"].append(1.0 if kind == "floor" else 0.0)
    result["cues"].append({})


def mirror_symmetry(behind, plane, front: np.ndarray, height_unit: float) -> dict | None:
    """C1: does what is seen through ``plane`` mirror the room in front of it?

    ``behind`` (world points seen through the opening) are kept from ``DEEP_BEHIND``
    camera heights behind the plane on, reflected across it, and matched to ``front``
    (world points; those at least ``MATCH_DISTANCE`` in front are used): ``raw`` is the
    share within ``MATCH_DISTANCE``. ``control`` is the larger share with the reflection
    moved ``CONTROL_SHIFT`` along the normal either way, which keeps every surface
    perpendicular to the plane (floor, ceiling, side walls) on itself: a doorway into a
    corridor that continues them scores ≈ 0. ``score`` = (raw − control) / (1 − control).
    None with fewer than ``MIN_BEHIND`` points either side."""
    from scipy.spatial import cKDTree

    behind = np.asarray(behind, dtype=np.float64).reshape(-1, 3)
    front = np.asarray(front, dtype=np.float64).reshape(-1, 3)
    normal, offset = np.asarray(plane[:3], dtype=np.float64), float(plane[3])
    behind = behind[behind @ normal + offset <= -DEEP_BEHIND * height_unit]
    front = front[front @ normal + offset > MATCH_DISTANCE * height_unit]
    if len(behind) < MIN_BEHIND or len(front) < MIN_BEHIND:
        return None

    tree = cKDTree(front)
    reflected = behind - 2 * (behind @ normal + offset)[:, None] * normal
    tolerance = MATCH_DISTANCE * height_unit

    def share(shift: float) -> float:
        distance, _ = tree.query(reflected + shift * normal, k=1, distance_upper_bound=tolerance)
        return float((distance < tolerance).mean())

    raw = share(0.0)
    control = max(share(CONTROL_SHIFT * height_unit), share(-CONTROL_SHIFT * height_unit))
    score = (raw - control) / max(1 - control, 1e-6)
    return {"score": score, "raw": raw, "control": control, "count": len(behind)}


def mirror_match(behind, plane, points: np.ndarray, height_unit: float) -> float | None:
    """The normalised `mirror_symmetry` score, or None when it abstains."""
    found = mirror_symmetry(behind, plane, points, height_unit)
    return None if found is None else found["score"]


class Evidence:
    """The capture's geometry that the cues read: SfM points with their observing cameras,
    camera centres in capture order, the up direction and the unit (camera heights)."""

    def __init__(self, solution: Solution, sfm_count: int, up, height_unit: float):
        self.points = np.asarray(solution.points[:sfm_count], dtype=np.float64)
        views = solution.point_views[:sfm_count]
        lengths = np.array([len(v) for v in views], dtype=np.int64)
        self.owner = np.repeat(np.arange(len(lengths)), lengths)
        self.views = (
            np.concatenate(views).astype(np.int64) if lengths.sum() else np.zeros(0, np.int64)
        )
        self.centres = np.stack([c.centre for c in solution.cameras]).astype(np.float64)
        order = sorted(
            range(len(solution.frames)),
            key=lambda i: (
                solution.frames[i].get("timestamp_s") or 0.0,
                solution.frames[i].get("index", i),
            ),
        )
        self.path = self.centres[order]
        self.up = np.asarray(up, dtype=np.float64)
        self.height_unit = float(height_unit)


def _inside(points: np.ndarray, axes, bounds, margin: float) -> np.ndarray:
    u, v = points @ np.asarray(axes[0]), points @ np.asarray(axes[1])
    return (
        (u >= bounds[0] - margin)
        & (u <= bounds[1] + margin)
        & (v >= bounds[2] - margin)
        & (v <= bounds[3] + margin)
    )


def walk_through(path: np.ndarray, plane, axes, bounds, height_unit: float) -> int:
    """C2a: steps between consecutive camera positions (``path``, capture order) shorter
    than ``WALK_STEP`` that cross ``plane`` inside its bounds (+ ``OPENING_MARGIN``)."""
    normal, offset = np.asarray(plane[:3]), float(plane[3])
    side = path @ normal + offset
    crossing = np.flatnonzero((side[:-1] > 0) != (side[1:] > 0))
    count = 0
    for k in crossing:
        step = path[k + 1] - path[k]
        if np.linalg.norm(step) >= WALK_STEP * height_unit:
            continue
        hit = path[k] + side[k] / (side[k] - side[k + 1]) * step
        count += int(_inside(hit[None], axes, bounds, OPENING_MARGIN * height_unit)[0])
    return count


def seen_through(evidence: Evidence, plane, axes, bounds) -> tuple[np.ndarray, np.ndarray]:
    """SfM points ``DEEP_BEHIND`` behind ``plane`` that at least two front cameras observe
    through its bounds (+ ``OPENING_MARGIN``): ``(points [M,3], far [M] bool)``, ``far``
    when a camera on the far side (beyond ``MATCH_DISTANCE``) observes it too (C2b)."""
    h = evidence.height_unit
    normal, offset = np.asarray(plane[:3]), float(plane[3])
    point_side = evidence.points @ normal + offset
    deep = point_side <= -DEEP_BEHIND * h
    keep = deep[evidence.owner]
    owner, views = evidence.owner[keep], evidence.views[keep]
    if not len(owner):
        return np.zeros((0, 3)), np.zeros(0, bool)

    eyes = evidence.centres[views]
    eye_side = eyes @ normal + offset
    targets = evidence.points[owner]
    t = eye_side / np.maximum(eye_side - point_side[owner], 1e-12)
    hit = eyes + t[:, None] * (targets - eyes)
    through = (eye_side > 0) & _inside(hit, axes, bounds, OPENING_MARGIN * h)
    far = eye_side < -MATCH_DISTANCE * h

    count = len(evidence.points)
    crossings = np.bincount(owner, through, count)
    far_views = np.bincount(owner, far, count)
    chosen = crossings >= 2
    return evidence.points[chosen], far_views[chosen] > 0


def opening_cues(opening: dict, evidence: Evidence) -> dict:
    """The cues of one merged opening (``plane``, ``axes``, ``bounds``, ``behind``: depth
    points seen through it, see `_glass_planes`), in camera heights."""
    h = evidence.height_unit
    plane, axes, bounds = opening["plane"], opening["axes"], opening["bounds"]
    normal, offset = np.asarray(plane[:3]), float(plane[3])

    sfm_behind, far = seen_through(evidence, plane, axes, bounds)
    behind = np.concatenate((np.asarray(opening["behind"]).reshape(-1, 3), sfm_behind))
    symmetry = mirror_symmetry(behind, plane, evidence.points, h)
    depths = -(behind @ normal + offset)
    deep = depths[depths >= DEEP_BEHIND * h]
    level = float(np.median(evidence.path @ np.asarray(axes[1])))

    return {
        "symmetry": None if symmetry is None else round(symmetry["score"], 4),
        "symmetry_raw": None if symmetry is None else round(symmetry["raw"], 4),
        "symmetry_control": None if symmetry is None else round(symmetry["control"], 4),
        "behind_points": len(deep),
        "depth_behind": round(float(np.median(deep)) / h, 3) if len(deep) else None,
        "walk_through": walk_through(evidence.path, plane, axes, bounds, h),
        "far_seen": int(far.sum()),
        "far_share": round(float(far.mean()), 4) if len(far) else 0.0,
        "sfm_behind": len(far),
        "bottom_below_cameras": round((level - float(bounds[2])) / h, 3),
    }


def decide(cues: dict) -> tuple[str, float]:
    """``(kind, confidence)`` from `opening_cues`; writes the deciding rule to
    ``cues["rule"]``. Rules, in order:
    1. doorway: a walk-through, or points behind it also seen from the far side;
    2. mirror: symmetry ≥ ``MIRROR_MATCH`` (the only opaque kind);
    3. glass: no mirror image (symmetry ≤ ``GLASS_MATCH``) and a lower edge above the
       floor (a sill), so it cannot be an open doorway;
    4. unknown otherwise (no carving, no change of Fresnel f0)."""
    symmetry = cues.get("symmetry")
    far = cues.get("far_seen", 0) >= FAR_SEEN and cues.get("far_share", 0.0) >= FAR_SHARE
    if cues.get("walk_through", 0) >= 1 or far:
        cues["rule"] = "walk-through" if cues.get("walk_through", 0) >= 1 else "far side"
        confidence = 0.95 if cues.get("walk_through", 0) >= 1 else 0.8
        return "doorway", confidence
    if symmetry is not None and symmetry >= MIRROR_MATCH:
        cues["rule"] = "mirror image"
        return "mirror", min(1.0, 0.9 * symmetry / MIRROR_MATCH)
    sill = cues.get("bottom_below_cameras", math.inf) < FLOOR_REACH
    if symmetry is not None and symmetry <= GLASS_MATCH and sill:
        cues["rule"] = "no mirror image, sill"
        return "glass", 0.6
    cues["rule"] = "abstain"
    return "unknown", 0.0


def read_reflectors(value: dict) -> dict:
    """A `find_reflectors` result in the current layout: files from before version 4
    carry the segmenter's labels as ``kinds``; a mirror stays a mirror only where it was
    opaque (confirmed), everything else becomes ``unknown``."""
    if value.get("version", 0) >= 4:
        return value
    count = len(value["kinds"])
    kinds = [
        kind if kind == "floor" else "mirror" if kind == "mirror" and opaque else "unknown"
        for kind, opaque in zip(value["kinds"], value.get("opaque", [False] * count), strict=True)
    ]
    labels = [None if kind == "floor" else kind for kind in value["kinds"]]
    return {
        **value,
        "kinds": kinds,
        "labels": labels,
        "confidence": value.get("confidence", [0.0] * count),
        "cues": value.get("cues", [{} for _ in range(count)]),
    }


def layer_planes(result: dict | None, limit: int = 4) -> dict | None:
    """The planes the reflection layer renders: no doorways (they reflect nothing); the
    floor and every mirror, then the other planes with the most frames, up to ``limit``
    planes besides the floor (each costs a render pass). None when nothing is left."""
    if result is None:
        return None
    result = read_reflectors(result)
    kinds = result["kinds"]
    sure = [i for i, k in enumerate(kinds) if k in ("floor", "mirror")]
    others = [i for i, k in enumerate(kinds) if k not in ("floor", "mirror", "doorway")]
    others.sort(key=lambda i: -result["frames"][i])
    room = max(0, limit - sum(kinds[i] == "mirror" for i in sure))
    keep = sorted(sure + others[:room])
    return _subset(result, keep)


def _subset(result: dict, keep: list[int]) -> dict | None:
    if not keep:
        return None
    count = len(result["kinds"])
    trimmed = {
        key: [value[i] for i in keep]
        for key, value in result.items()
        if isinstance(value, list) and len(value) == count
    }
    stems = {str(k): v for k, v in result.get("stems", {}).items()}
    trimmed["stems"] = {
        str(new): stems[str(old)] for new, old in enumerate(keep) if str(old) in stems
    }
    return {**result, **trimmed}


def _without_floor(result: dict, floor: bool) -> dict | None:
    if floor:
        return result
    return _subset(result, [i for i, kind in enumerate(result["kinds"]) if kind != "floor"])


def _frame_depth(depth_dir: Path, stem: str, fits: dict) -> np.ndarray | None:
    """z-depth on the depth grid: MVS where measured, else the fitted monocular depth."""
    path = depth_dir / f"{stem}.npy"
    if not path.exists() or stem not in fits:
        return None
    inverse = fits[stem]["a"] * np.load(path).astype(np.float32) + fits[stem]["b"]
    metric_path = depth_dir / "metric" / f"{stem}.npy"
    scales_path = depth_dir / "metric" / "scale.json"
    if metric_path.exists() and scales_path.exists():
        entry = json.loads(scales_path.read_text()).get(stem)
        inverse = near_inverse_depth(inverse, np.load(metric_path).astype(np.float32), entry)
    depth = np.where(inverse > 0, 1 / np.maximum(inverse, 1e-9), 0.0)
    mvs_path = depth_dir / "mvs" / f"{stem}.npy"
    if mvs_path.exists():
        measured = np.load(mvs_path).astype(np.float32)
        depth = np.where(measured > 0, measured, depth)
    return depth


def _vertical_plane(points: np.ndarray, up: np.ndarray, threshold: float, rng):
    """RANSAC plane with a normal within ~15° of horizontal: ``(normal, offset, inliers)``."""
    best = (None, 0.0, np.zeros(len(points), bool))
    for _ in range(300):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        normal /= length
        if abs(normal @ up) > 0.25:
            continue
        inliers = np.abs((points - sample[0]) @ normal) < threshold
        if inliers.sum() > best[2].sum():
            best = (normal, -float(normal @ sample[0]), inliers)
    normal, _, inliers = best
    if normal is None or inliers.sum() < 30:
        return best
    chosen = points[inliers]
    centre = chosen.mean(0)
    _, _, axes = np.linalg.svd(chosen - centre, full_matrices=False)
    normal = axes[2] - (axes[2] @ up) * up  # keep it exactly vertical
    normal /= np.linalg.norm(normal)
    return normal, -float(normal @ centre), inliers


def _glass_planes(solution, train, depth_dir, up, height_unit, device, log, max_frames):
    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    processor = AutoImageProcessor.from_pretrained(SEGMENTER)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(SEGMENTER)
    # Half precision on the GPU; the CPU has no fast half kernels for this model.
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    model = model.to(device, dtype).eval()
    names = {i: label.split(",")[0].strip() for i, label in model.config.id2label.items()}
    wanted = {i: n for i, n in names.items() if n in GLASS}
    fits = json.loads((depth_dir / "alignment.json").read_text())
    rng = np.random.default_rng(0)
    frames = sorted(train)[:: max(1, math.ceil(len(train) / max_frames))]
    candidates, previews = [], []

    for index in frames:
        stem = solution.image_paths[index].stem
        depth = _frame_depth(depth_dir, stem, fits)
        if depth is None:
            continue
        rows, columns = depth.shape
        rgb = read_rgb(solution.image_paths[index], 640)
        with torch.no_grad():
            inputs = processor(images=rgb, return_tensors="pt").to(device)
            output = model(pixel_values=inputs["pixel_values"].to(dtype))
            labels = (
                processor.post_process_semantic_segmentation(
                    output, target_sizes=[(rows, columns)]
                )[0]
                .cpu()
                .numpy()
            )
        any_glass = np.isin(labels, list(wanted))
        if any_glass.mean() < 0.01:
            continue
        camera = solution.cameras[index].resized(columns, rows)
        k = camera.intrinsics
        ys, xs = np.mgrid[0:rows, 0:columns]
        rays = np.stack(
            ((xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], np.ones_like(xs, float)), -1
        )
        world_rays = rays @ camera.camera_to_world[:3, :3].T
        centre = camera.centre
        used = np.zeros_like(any_glass)
        for label, kind in wanted.items():
            count, parts = cv2.connectedComponents((labels == label).astype(np.uint8))
            for part in range(1, count):
                region = parts == part
                if region.mean() < 0.005:
                    continue
                grown = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=3)
                ring = grown.astype(bool) & ~any_glass & (depth > 0)
                if ring.sum() < 40:
                    continue
                points = centre + world_rays[ring] * depth[ring][:, None]
                normal, offset, inliers = _vertical_plane(points, up, 0.02 * height_unit, rng)
                if normal is None or inliers.mean() < 0.4:
                    continue
                if normal @ centre + offset < 0:
                    normal, offset = -normal, -offset
                # The region's pixels, cast onto the plane, give its extent.
                along = world_rays[region] @ normal
                hit = -(centre @ normal + offset) / np.where(np.abs(along) > 1e-6, along, np.nan)
                inside = np.isfinite(hit) & (hit > 0)
                if inside.sum() < 20:
                    continue
                surface = centre + world_rays[region][inside] * hit[inside][:, None]
                pick = rng.choice(len(surface), min(400, len(surface)), replace=False)
                # What the camera sees through the region: depth behind the plane. The
                # merged plane decides later which of it lies deep enough behind.
                seen = region & (depth > 0)
                through = centre + world_rays[seen] * depth[seen][:, None]
                through = through[through @ normal + offset < -MATCH_DISTANCE * height_unit]
                take = rng.choice(len(through), min(400, len(through)), replace=False)
                candidates.append(
                    {
                        "kind": kind,
                        "normal": normal,
                        "offset": offset,
                        "points": surface[pick],
                        "behind": through[take],
                        "stem": stem,
                    }
                )
                used |= region
        if used.any() and len(previews) < 8:
            preview = cv2.resize(rgb, (columns, rows), interpolation=cv2.INTER_AREA)
            preview[used] = (0.4 * preview[used] + [0, 150, 255]).clip(0, 255).astype(np.uint8)
            previews.append(preview)

    planes = _merge(candidates, up, height_unit)
    if previews:
        height = min(p.shape[0] for p in previews)
        sheet = np.concatenate([p[:height] for p in previews], 1)
        cv2.imwrite(str(depth_dir / "reflectors.jpg"), sheet[..., ::-1])
    log(f"reflectors: {len(candidates)} glass/mirror regions in {len(frames)} frames")
    del model
    torch.cuda.empty_cache()
    return planes


def majority_label(labels: list[str]) -> str:
    """The most frequent label; a tie goes to the label first in ``GLASS``."""
    counts = Counter(labels)
    return max(counts, key=lambda label: (counts[label], -_rank(label)))


def _rank(label: str) -> int:
    return GLASS.index(label) if label in GLASS else len(GLASS)


def _merge(candidates, up, height_unit):
    """Group per-frame planes (within 12° and 0.1 camera heights, overlapping extents)."""
    clusters: list[list[dict]] = []
    for candidate in candidates:
        for cluster in clusters:
            normal = np.mean([c["normal"] for c in cluster], 0)
            normal /= np.linalg.norm(normal)
            if candidate["normal"] @ normal < math.cos(math.radians(12)):
                continue
            points = np.concatenate([c["points"] for c in cluster])
            offset = -float(np.median(points @ normal))
            if abs(-float(np.median(candidate["points"] @ normal)) - offset) > 0.1 * height_unit:
                continue
            gap = np.linalg.norm(candidate["points"].mean(0) - points.mean(0))
            spread = np.linalg.norm(points.max(0) - points.min(0))
            if gap > spread / 2 + 0.5 * height_unit:
                continue
            cluster.append(candidate)
            break
        else:
            clusters.append([candidate])

    planes = []
    for cluster in clusters:
        normal = np.mean([c["normal"] for c in cluster], 0)
        normal -= (normal @ up) * up
        normal /= np.linalg.norm(normal)
        points = np.concatenate([c["points"] for c in cluster])
        offset = -float(np.median(points @ normal))
        u = np.cross(up, normal)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        margin = 0.02 * height_unit
        low_u, high_u = np.percentile(points @ u, [2, 98])
        low_v, high_v = np.percentile(points @ v, [2, 98])
        planes.append(
            {
                "plane": [*normal.tolist(), offset],
                "kind": majority_label([c["kind"] for c in cluster]),
                "axes": [u.tolist(), v.tolist()],
                "bounds": [low_u - margin, high_u + margin, low_v - margin, high_v + margin],
                # Distinct frames: one frame can give several regions (a window split
                # by its mullions), which must not pass the min_frames gate alone.
                "frames": len({c["stem"] for c in cluster}),
                "stems": sorted({c["stem"] for c in cluster}),
                # Points seen through the region (for the mirror check); may be empty.
                "behind": np.concatenate([c.get("behind", np.zeros((0, 3))) for c in cluster]),
            }
        )
    planes.sort(key=lambda p: -p["frames"])
    return planes
