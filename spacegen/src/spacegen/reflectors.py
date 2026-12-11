"""Openings and reflector planes: mirrors, glass and doorways, and the floor.

Used by the splat's reflection layer (`spacegen.splat.reflect`), by the seed filter and
carving (only confirmed mirrors are opaque), and by navigation (mirror and glass are
solid, a doorway must stay free).

1. **Floor.** The plane comes from `spacegen.scene_frame` (RANSAC on the SfM points
   below the cameras). It is *opaque*: nothing real lies under it. When no floor plane is
   found, only step 2 runs.
2. **Candidate openings.** A semantic segmenter (Mask2Former trained on ADE20K) marks
   ``windowpane``, ``screen door``, ``glass`` and ``mirror`` pixels in up to ``max_frames``
   training frames (`segment_frames`). It only *proposes*: its label is kept in
   ``labels``. Each region's plane is fitted (RANSAC, near-vertical normals, facing the
   camera within ``MAX_FACING``, one random state per frame) to the depth just *around*
   it, from one depth source only: stereo where it covers half the ring, else the fitted
   monocular depth. Regions touching the image border, or whose ring does not surround
   them, are skipped. The region's pixels, cast onto the plane, give its extent.
   `_merge` groups regions per wall (``MERGE_ANGLE``, ``MERGE_OFFSET``) and splits a wall
   where at least ``MERGE_GAP`` lies between regions; openings seen in at least
   ``min_frames`` frames are kept.
3. **Decision from the capture's own geometry** (`opening_cues`, `decide`). ``V`` are the
   points seen *through* the opening at least ``DEEP_BEHIND`` camera heights behind it
   (stereo depth of the region's pixels, and SfM points that two cameras observe through
   it). The front cloud is SfM points plus stereo points outside glass from the segmented
   frames, never depth seeds or monocular depth (a window's own depth matched itself).
   Cues:
   - ``symmetry`` (C1): reflected across the plane, how much better ``V`` lands on front
     points than when the reflection is moved ``CONTROL_SHIFT`` along the normal,
     normalised as (raw − control) / (1 − control). Moving along the normal keeps the
     floor, ceiling and side walls (perpendicular to the plane) on themselves, as a
     doorway into a corridor does, so only a mirror image scores. The plane is searched
     (`Symmetry.search`: yaw ±``SEARCH_YAW``°, offset ±``SEARCH_OFFSET``): ``symmetry`` is
     the best plane's score, ``loose`` the same at twice the match distance,
     ``symmetry_at_plane`` the fitted plane's, ``yaw``/``shift`` the best plane's offsets.
     A confirmed mirror takes the best plane.
   - ``walk_through`` and ``far_seen`` / ``far_share`` (C2): consecutive camera positions
     that cross the plane inside the opening, and ``V``'s SfM points that a camera on the
     far side also observes. Either makes it a **doorway**, checked first.
   - ``depth_behind`` (C4): median distance of ``V`` behind the plane; ``behind_points``.
   - ``bottom_below_cameras``: how far the opening's lower edge lies below the median
     camera; a doorway reaches the floor (≈ 1), a window has a sill.
   The rules may abstain (``unknown``): only a confident mirror is opaque. The
   photographer cue (C3) is not used: the segmenter labels a person seen in a mirror
   as ``mirror``.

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
# A region's ring of wall must surround it: at least this share of 12 directions.
RING_COVERAGE = 10 / 12
# A ring plane must face the camera within this angle (degrees).
MAX_FACING = 60.0
# Stereo depth points per frame (outside glass) added to the SfM points as the front cloud.
POOL_PER_FRAME = 1500
# Merging: one wall within MERGE_ANGLE degrees and MERGE_OFFSET; openings on it apart
# when a gap of at least MERGE_GAP lies between them (grid cells of MERGE_CELL).
MERGE_ANGLE = 12.0
MERGE_OFFSET = 0.1
MERGE_CELL = 0.1
MERGE_GAP = 0.2
# Plane search of C1: yaw (degrees) and offset along the normal, and the points it uses.
SEARCH_YAW = 12.0
SEARCH_YAW_STEP = 2.0
SEARCH_OFFSET = 0.3
SEARCH_OFFSET_STEP = 0.03
SEARCH_POINTS = 2000
# The best plane must stand this many standard deviations above all planes tried.
MIN_PEAK = 4.0
# A confirmed mirror needs at least this many points behind it.
MIN_MIRROR_POINTS = 200
# Without the segmenter's mirror label, the fitted plane itself must show this much
# of a mirror image: the search's best of 273 planes found floor-to-ceiling glass
# doors (new_home) at 0.57-0.73 while their fitted planes scored below 0.
UNLABELLED_AT_PLANE = 0.15
# Bump when the cached reflectors.json would differ for the same inputs.
VERSION = 4


def find_reflectors(
    solution: Solution,
    train: list[int],
    depth_dir,
    device: str = "cuda:0",
    log=print,
    glass: bool = True,
    max_frames: int = 1000,
    min_frames: int = 3,
    floor: bool = True,
    sfm_count: int | None = None,
    cache=True,
    frame=None,
    segments: dict | None = None,
) -> dict | None:
    """The planes (see the module docstring); ``floor=False`` drops the floor plane, which
    is still estimated for the up direction and scale. ``max_frames``: at most this many
    training frames are segmented (all of them in the captures so far: with every 5th
    frame a mirror got 3–5 frames and split). ``sfm_count``: the first
    ``sfm_count`` of ``solution.points`` are SfM points (the rest are depth seeds; all are
    SfM points when None). ``cache``: True for ``<depth_dir>/reflectors.json``, a path for
    another file, False to neither read nor write one (the preview ``.jpg`` goes next to
    it). ``frame``: a `scene_frame.SceneFrame` to use instead of estimating one (its
    ``camera_height`` is the unit). ``segments``: segmenter codes by frame stem (see
    `segment_frames`); frames missing from it are segmented and added. None when no
    plane is left."""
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
    if frame is None:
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
        segments = {} if segments is None else segments
        preview = cache.with_suffix(".jpg") if cache is not None else None
        found, pool = _glass_planes(
            solution,
            train,
            Path(depth_dir),
            up,
            height_unit,
            device,
            log,
            max_frames,
            segments,
            preview,
        )
        evidence = Evidence(solution, sfm_count, up, height_unit)
        symmetry = Symmetry(np.concatenate((evidence.points, pool)), height_unit)
        for plane in found:
            if plane["frames"] < min_frames:
                continue
            cues = {"label": plane["kind"], **opening_cues(plane, evidence, symmetry)}
            kind, confidence = decide(cues)
            # A confirmed mirror takes the plane that mirrors the room best.
            surface = cues.pop("refined_plane", None) if kind == "mirror" else None
            cues.pop("refined_plane", None)
            if surface is not None:
                plane = {**plane, **_refit(plane, surface, up)}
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
    camera heights behind the plane on, reflected across it (so at least that far in
    front), and matched to ``front`` (world points): ``raw`` is the
    share within ``MATCH_DISTANCE``. ``control`` is the larger share with the reflection
    moved ``CONTROL_SHIFT`` along the normal either way, which keeps every surface
    perpendicular to the plane (floor, ceiling, side walls) on itself: a doorway into a
    corridor that continues them scores ≈ 0. ``score`` = (raw − control) / (1 − control).
    None with fewer than ``MIN_BEHIND`` points either side."""
    return Symmetry(front, height_unit).score(np.asarray(behind, np.float64).reshape(-1, 3), plane)


def mirror_match(behind, plane, points: np.ndarray, height_unit: float) -> float | None:
    """The normalised `mirror_symmetry` score, or None when it abstains."""
    found = mirror_symmetry(behind, plane, points, height_unit)
    return None if found is None else found["score"]


class Symmetry:
    """C1 on one front cloud: a KD-tree over ``front`` (world points), reused for every
    plane tried. Points ``behind`` count from ``DEEP_BEHIND`` on, so their reflections lie
    at least that far in front and the tree needs no side filter."""

    def __init__(self, front: np.ndarray, height_unit: float):
        from scipy.spatial import cKDTree

        self.front = np.asarray(front, dtype=np.float64).reshape(-1, 3)
        self.tree = cKDTree(self.front) if len(self.front) else None
        self.height_unit = float(height_unit)

    def score(self, behind: np.ndarray, plane, tolerance: float = MATCH_DISTANCE) -> dict | None:
        """`mirror_symmetry` against this cloud (``tolerance`` in camera heights)."""
        h = self.height_unit
        normal, offset = np.asarray(plane[:3], dtype=np.float64), float(plane[3])
        behind = behind[behind @ normal + offset <= -DEEP_BEHIND * h]
        if len(behind) < MIN_BEHIND or self.tree is None or len(self.front) < MIN_BEHIND:
            return None

        reflected = behind - 2 * (behind @ normal + offset)[:, None] * normal
        limit = tolerance * h

        def share(shift: float) -> float:
            distance, _ = self.tree.query(
                reflected + shift * normal, k=1, distance_upper_bound=limit
            )
            return float((distance < limit).mean())

        raw = share(0.0)
        control = max(share(CONTROL_SHIFT * h), share(-CONTROL_SHIFT * h))
        score = (raw - control) / max(1 - control, 1e-6)
        return {"score": score, "raw": raw, "control": control, "count": len(behind)}

    def search(self, behind: np.ndarray, plane, axes, bounds, up) -> dict | None:
        """C1 with the plane refined: vertical planes turned up to ``SEARCH_YAW`` degrees
        about the opening's centre and moved up to ``SEARCH_OFFSET`` camera heights along
        the normal; the one with the best score. A plane error of a few degrees moves
        reflected points far more than the match distance, so a fixed plane misses real
        mirrors. ``z``: how far the best score stands out of all planes tried (in standard
        deviations); ``stable``: its score with a looser match distance. None when
        ``behind`` is too small."""
        h = self.height_unit
        behind = np.asarray(behind, dtype=np.float64).reshape(-1, 3)
        normal = np.asarray(plane[:3], dtype=np.float64)
        up = np.asarray(up, dtype=np.float64)
        normal = normal - (normal @ up) * up
        normal /= np.linalg.norm(normal)
        u, v = np.asarray(axes[0]), np.asarray(axes[1])
        centre = (
            -float(plane[3]) * np.asarray(plane[:3])
            + 0.5 * (bounds[0] + bounds[1]) * u
            + 0.5 * (bounds[2] + bounds[3]) * v
        )
        side = np.cross(up, normal)
        side /= np.linalg.norm(side)
        behind = behind[(behind - centre) @ normal <= -DEEP_BEHIND * h]
        if len(behind) < MIN_BEHIND:
            return None
        if len(behind) > SEARCH_POINTS:
            pick = np.random.default_rng(0).choice(len(behind), SEARCH_POINTS, replace=False)
            behind = behind[np.sort(pick)]

        tried = []
        for yaw in np.arange(-SEARCH_YAW, SEARCH_YAW + 1e-9, SEARCH_YAW_STEP):
            turned = math.cos(math.radians(yaw)) * normal + math.sin(math.radians(yaw)) * side
            for shift in np.arange(-SEARCH_OFFSET, SEARCH_OFFSET + 1e-9, SEARCH_OFFSET_STEP):
                candidate = [*turned.tolist(), -float(turned @ centre) - shift * h]
                found = self.score(behind, candidate)
                if found is not None:
                    tried.append((found["score"], yaw, shift, candidate, found))
        if not tried:
            return None
        scores = np.array([t[0] for t in tried])
        best = max(tried, key=lambda t: (t[0], -abs(t[1]), -abs(t[2])))
        spread = float(scores.std())
        loose = self.score(behind, best[3], tolerance=2 * MATCH_DISTANCE)
        return {
            **best[4],
            "plane": best[3],
            "yaw": float(best[1]),
            "shift": float(best[2]),
            "z": (best[0] - float(np.median(scores))) / spread if spread > 1e-9 else 0.0,
            "stable": None if loose is None else loose["score"],
            "at_plane": self.score(behind, plane),
        }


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


def opening_cues(opening: dict, evidence: Evidence, symmetry: Symmetry) -> dict:
    """The cues of one merged opening (``plane``, ``axes``, ``bounds``, ``behind``: stereo
    points seen through it, ``indices``: its frames; see `_glass_planes`), in camera
    heights. ``refined_plane`` is the plane C1's search settled on (or None)."""
    h = evidence.height_unit
    plane, axes, bounds = opening["plane"], opening["axes"], opening["bounds"]
    normal, offset = np.asarray(plane[:3]), float(plane[3])

    sfm_behind, far = seen_through(evidence, plane, axes, bounds)
    behind = np.concatenate((np.asarray(opening["behind"]).reshape(-1, 3), sfm_behind))
    found = symmetry.search(behind, plane, axes, bounds, evidence.up)
    at_plane = None if found is None else found["at_plane"]
    depths = -(behind @ normal + offset)
    deep = depths[depths >= DEEP_BEHIND * h]
    level = float(np.median(evidence.path @ np.asarray(axes[1])))

    def rounded(value, digits=4):
        return None if value is None else round(float(value), digits)

    return {
        "symmetry": rounded(found and found["score"]),
        "symmetry_raw": rounded(found and found["raw"]),
        "symmetry_control": rounded(found and found["control"]),
        "symmetry_at_plane": rounded(at_plane and at_plane["score"]),
        "peak": rounded(found and found["z"], 2),
        "loose": rounded(found and found["stable"]),
        "yaw": rounded(found and found["yaw"], 1),
        "shift": rounded(found and found["shift"], 3),
        "behind_points": len(deep),
        "depth_behind": round(float(np.median(deep)) / h, 3) if len(deep) else None,
        "walk_through": walk_through(evidence.path, plane, axes, bounds, h),
        "far_seen": int(far.sum()),
        "far_share": round(float(far.mean()), 4) if len(far) else 0.0,
        "sfm_behind": len(far),
        "bottom_below_cameras": round((level - float(bounds[2])) / h, 3),
        "refined_plane": None if found is None else found["plane"],
    }


def _refit(opening: dict, plane, up) -> dict:
    """The opening on ``plane``: axes from it and the bounds of its surface points."""
    normal = np.asarray(plane[:3], dtype=np.float64)
    u = np.cross(np.asarray(up, dtype=np.float64), normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    low_u, high_u, low_v, high_v = opening["bounds"]
    old_u, old_v = np.asarray(opening["axes"][0]), np.asarray(opening["axes"][1])
    old_normal = np.asarray(opening["plane"][:3])
    corners = np.array(
        [
            -opening["plane"][3] * old_normal + a * old_u + b * old_v
            for a in (low_u, high_u)
            for b in (low_v, high_v)
        ]
    )
    corners = corners - (corners @ normal + plane[3])[:, None] * normal
    return {
        "plane": [float(x) for x in plane],
        "axes": [u.tolist(), v.tolist()],
        "bounds": [
            float((corners @ u).min()),
            float((corners @ u).max()),
            float((corners @ v).min()),
            float((corners @ v).max()),
        ],
    }


def decide(cues: dict) -> tuple[str, float]:
    """``(kind, confidence)`` from `opening_cues`; writes the deciding rule to
    ``cues["rule"]``. Rules, in order:
    1. doorway: a walk-through, or points behind it also seen from the far side;
    2. mirror: symmetry (best plane of the search) ≥ ``MIRROR_MATCH`` at the match
       distance and at twice it, with ``MIN_MIRROR_POINTS`` behind (the only opaque
       kind; the search maximum of a few points can reach 0.24 by chance), and either
       the segmenter's label ``mirror`` or ``UNLABELLED_AT_PLANE`` at the fitted plane;
    3. glass: no mirror image (symmetry ≤ ``GLASS_MATCH``) and a lower edge above the
       floor (a sill), so it cannot be an open doorway;
    4. unknown otherwise (no carving, no change of Fresnel f0)."""
    symmetry = cues.get("symmetry")
    far = cues.get("far_seen", 0) >= FAR_SEEN and cues.get("far_share", 0.0) >= FAR_SHARE
    if cues.get("walk_through", 0) >= 1 or far:
        cues["rule"] = "walk-through" if cues.get("walk_through", 0) >= 1 else "far side"
        confidence = 0.95 if cues.get("walk_through", 0) >= 1 else 0.8
        return "doorway", confidence
    loose = cues.get("loose")
    if (
        symmetry is not None
        and symmetry >= MIRROR_MATCH
        and loose is not None
        and loose >= MIRROR_MATCH
        and cues.get("behind_points", 0) >= MIN_MIRROR_POINTS
        and (
            cues.get("label") == "mirror"
            or (cues.get("symmetry_at_plane") or -math.inf) >= UNLABELLED_AT_PLANE
        )
    ):
        cues["rule"] = "mirror image"
        return "mirror", min(1.0, 0.9 * min(symmetry, loose) / MIRROR_MATCH)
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


def _vertical_plane(points: np.ndarray, up: np.ndarray, threshold: float, rng, view=None):
    """RANSAC plane with a normal within ~15° of horizontal: ``(normal, offset, inliers)``.
    With ``view`` (unit direction from the camera to the region), only planes that face
    the camera within ``MAX_FACING`` degrees: the opening is seen through its plane, while
    the sides of a recess around it (a mirror between two wardrobes) are seen edge-on."""
    best = (None, 0.0, np.zeros(len(points), bool))
    facing = math.cos(math.radians(MAX_FACING))
    for _ in range(300):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        normal /= length
        if abs(normal @ up) > 0.25:
            continue
        if view is not None and abs(normal @ view) < facing:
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


def segment_frames(image_paths: dict, shapes: dict, device: str, log=print) -> dict:
    """Segmenter codes per frame stem (uint8 on the frame's depth grid, ``shapes[stem]`` =
    (rows, columns)): 0 nothing, ``1 + GLASS.index(label)`` for glass labels."""
    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    processor = AutoImageProcessor.from_pretrained(SEGMENTER)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(SEGMENTER)
    # Half precision on the GPU; the CPU has no fast half kernels for this model.
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    model = model.to(device, dtype).eval()
    names = {i: label.split(",")[0].strip() for i, label in model.config.id2label.items()}
    lookup = np.zeros(max(names) + 1, np.uint8)
    for i, name in names.items():
        if name in GLASS:
            lookup[i] = 1 + GLASS.index(name)

    codes = {}
    for stem, path in image_paths.items():
        rgb = read_rgb(path, 640)
        with torch.no_grad():
            inputs = processor(images=rgb, return_tensors="pt").to(device)
            output = model(pixel_values=inputs["pixel_values"].to(dtype))
            labels = processor.post_process_semantic_segmentation(
                output, target_sizes=[shapes[stem]]
            )[0]
        codes[stem] = lookup[labels.cpu().numpy()]
    log(f"reflectors: segmented {len(codes)} frames")
    del model
    torch.cuda.empty_cache()
    return codes


def cached_glass_masks(depth_dir: Path, image_paths: dict, device: str, log=print) -> dict:
    """Glass mask per key of ``image_paths`` (key → image path): bool array on the frame's
    depth grid (the shape of ``<depth_dir>/<stem>.npy``), True where `segment_frames`
    finds any `GLASS` label. Cached as ``<depth_dir>/glass_masks/<stem>.png`` (255 =
    glass); frames without a depth map get no mask."""
    from PIL import Image

    from .contracts import write_atomic

    depth_dir = Path(depth_dir)
    folder = depth_dir / "glass_masks"
    folder.mkdir(exist_ok=True)

    missing, shapes = {}, {}
    for path in image_paths.values():
        stem = Path(path).stem
        depth_path = depth_dir / f"{stem}.npy"
        if not (folder / f"{stem}.png").exists() and depth_path.exists():
            missing[stem] = path
            shapes[stem] = np.load(depth_path, mmap_mode="r").shape

    if missing:
        codes = segment_frames(missing, shapes, device, log)
        for stem, code in codes.items():
            image = Image.fromarray(np.where(code > 0, 255, 0).astype(np.uint8))
            write_atomic(
                folder / f"{stem}.png", lambda stream, image=image: image.save(stream, "PNG")
            )

    masks = {}
    for key, path in image_paths.items():
        mask_path = folder / f"{Path(path).stem}.png"
        if mask_path.exists():
            masks[key] = np.array(Image.open(mask_path)) > 0
    return masks


def _frame_depths(depth_dir: Path, stem: str, fits: dict):
    """``(measured, fitted)`` z-depth on the depth grid (0 where missing): multi-view
    stereo, and the fitted monocular depth (metric depth where nearer than the SfM
    points). None when the frame has no depth."""
    path = depth_dir / f"{stem}.npy"
    if not path.exists() or stem not in fits:
        return None
    inverse = fits[stem]["a"] * np.load(path).astype(np.float32) + fits[stem]["b"]
    metric_path = depth_dir / "metric" / f"{stem}.npy"
    scales_path = depth_dir / "metric" / "scale.json"
    if metric_path.exists() and scales_path.exists():
        entry = json.loads(scales_path.read_text()).get(stem)
        inverse = near_inverse_depth(inverse, np.load(metric_path).astype(np.float32), entry)
    fitted = np.where(inverse > 0, 1 / np.maximum(inverse, 1e-9), 0.0)
    measured = np.zeros_like(fitted)
    mvs_path = depth_dir / "mvs" / f"{stem}.npy"
    if mvs_path.exists():
        measured = np.load(mvs_path).astype(np.float32)
        measured = np.where(np.isfinite(measured) & (measured > 0), measured, 0.0)
    return measured, fitted


def _frame_depth(depth_dir: Path, stem: str, fits: dict) -> np.ndarray | None:
    """z-depth on the depth grid: stereo where measured, else the fitted monocular depth
    (`spacegen.planar` uses it)."""
    found = _frame_depths(depth_dir, stem, fits)
    if found is None:
        return None
    measured, fitted = found
    return np.where(measured > 0, measured, fitted)


def _surrounds(ring: np.ndarray, region: np.ndarray) -> bool:
    """The region does not touch the image border (cut by it, the wall shows on one side
    only), and the ring covers at least ``RING_COVERAGE`` of the directions around the
    region's centre (12 sectors)."""
    if region[[0, -1]].any() or region[:, [0, -1]].any():
        return False
    ys, xs = np.nonzero(region)
    ry, rx = np.nonzero(ring)
    if not len(rx):
        return False
    angle = np.arctan2(ry - ys.mean(), rx - xs.mean())
    sectors = np.unique(((angle + math.pi) / (2 * math.pi) * 12).astype(int) % 12)
    return len(sectors) >= RING_COVERAGE * 12


def _frame_regions(index, solution, codes, depths, up, height_unit) -> tuple[list, np.ndarray]:
    """Candidate openings in one frame, and a sample of its measured depth points outside
    glass (front cloud for C1)."""
    measured, fitted = depths
    rows, columns = measured.shape
    camera = solution.cameras[index].resized(columns, rows)
    k = camera.intrinsics
    ys, xs = np.mgrid[0:rows, 0:columns]
    rays = np.stack(
        ((xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], np.ones_like(xs, float)), -1
    )
    world_rays = rays @ camera.camera_to_world[:3, :3].T
    centre = camera.centre
    # One random state per frame: the same frame gives the same planes on every run.
    rng = np.random.default_rng(index)
    any_glass = (codes >= 1) & (codes <= len(GLASS))

    pool = (measured > 0) & ~any_glass
    pool_points = centre + world_rays[pool] * measured[pool][:, None]
    if len(pool_points) > POOL_PER_FRAME:
        pool_points = pool_points[rng.choice(len(pool_points), POOL_PER_FRAME, replace=False)]

    candidates = []
    for code, kind in enumerate(GLASS, start=1):
        count, parts = cv2.connectedComponents((codes == code).astype(np.uint8))
        for part in range(1, count):
            region = parts == part
            if region.mean() < 0.005:
                continue
            grown = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=3)
            ring = grown.astype(bool) & ~any_glass
            if not _surrounds(ring, region):
                continue
            # One depth source per fit: mixing stereo with the fitted monocular depth (a
            # slightly different surface) gave planes 40–57° off the wall.
            stereo = ring & (measured > 0)
            source = measured if stereo.sum() >= max(40, 0.5 * ring.sum()) else fitted
            ring = ring & (source > 0)
            if ring.sum() < 40:
                continue
            points = centre + world_rays[ring] * source[ring][:, None]
            view = world_rays[region].mean(0)
            view /= np.linalg.norm(view)
            normal, offset, inliers = _vertical_plane(points, up, 0.02 * height_unit, rng, view)
            if (
                normal is None
                or inliers.mean() < 0.4
                or abs(normal @ view) < math.cos(math.radians(MAX_FACING))
            ):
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
            # What the camera sees through the region: stereo depth behind the plane (the
            # monocular network tends to paint a mirror flat). The merged plane decides
            # later which of it lies deep enough behind.
            seen = region & (measured > 0)
            through = centre + world_rays[seen] * measured[seen][:, None]
            through = through[through @ normal + offset < -MATCH_DISTANCE * height_unit]
            take = rng.choice(len(through), min(400, len(through)), replace=False)
            candidates.append(
                {
                    "kind": kind,
                    "normal": normal,
                    "offset": offset,
                    "points": surface[pick],
                    "behind": through[take],
                    "stem": solution.image_paths[index].stem,
                    "index": index,
                    "source": "stereo" if source is measured else "monocular",
                }
            )
    return candidates, pool_points


def _glass_planes(
    solution, train, depth_dir, up, height_unit, device, log, max_frames, segments, preview
):
    """Merged openings (see `_merge`) and the front pool (stereo points outside glass)."""
    fits = json.loads((depth_dir / "alignment.json").read_text())
    frames = sorted(train)[:: max(1, math.ceil(len(train) / max_frames))]
    # Depth grid sizes from the file headers; depth is loaded one frame at a time below
    # (all frames of a long capture at once ran out of memory).
    shapes = {}
    for index in frames:
        stem = solution.image_paths[index].stem
        if stem in fits and (depth_dir / f"{stem}.npy").exists():
            shapes[stem] = np.load(depth_dir / f"{stem}.npy", mmap_mode="r").shape
    frames = [i for i in frames if solution.image_paths[i].stem in shapes]
    missing = {
        solution.image_paths[i].stem: solution.image_paths[i]
        for i in frames
        if solution.image_paths[i].stem not in segments
    }
    if missing:
        segments.update(segment_frames(missing, shapes, device, log))

    candidates, pool, previews = [], [], []
    for index in frames:
        stem = solution.image_paths[index].stem
        frame_depths = _frame_depths(depth_dir, stem, fits)
        codes = segments[stem]
        found, points = _frame_regions(index, solution, codes, frame_depths, up, height_unit)
        candidates += found
        pool.append(points)
        if found and len(previews) < 8 and preview is not None:
            rows, columns = codes.shape
            image = cv2.resize(
                read_rgb(solution.image_paths[index], 640),
                (columns, rows),
                interpolation=cv2.INTER_AREA,
            )
            used = (codes >= 1) & (codes <= len(GLASS))
            image[used] = (0.4 * image[used] + [0, 150, 255]).clip(0, 255).astype(np.uint8)
            previews.append(image)

    planes = _merge(candidates, up, height_unit)
    if previews:
        height = min(p.shape[0] for p in previews)
        sheet = np.concatenate([p[:height] for p in previews], 1)
        cv2.imwrite(str(preview), sheet[..., ::-1])
    log(f"reflectors: {len(candidates)} glass/mirror regions in {len(frames)} frames")
    pool = np.concatenate(pool) if pool else np.zeros((0, 3))
    return planes, pool


def majority_label(labels: list[str]) -> str:
    """The most frequent label; a tie goes to the label first in ``GLASS``."""
    counts = Counter(labels)
    return max(counts, key=lambda label: (counts[label], -_rank(label)))


def _rank(label: str) -> int:
    return GLASS.index(label) if label in GLASS else len(GLASS)


def _merge(candidates, up, height_unit):
    """Openings from per-frame regions.

    1. Walls: a region joins the first group whose plane (normal from the members' median,
       offset from their surface points) is within ``MERGE_ANGLE`` and ``MERGE_OFFSET``
       camera heights of its own; the group plane is recomputed from all members each
       time, so it cannot drift away from its first members.
    2. Openings on a wall: the members' surface points on a grid of ``MERGE_CELL`` camera
       heights; grid cells closer than ``MERGE_GAP`` join, and each connected part is one
       opening (a mirror and an archway along one wall line stay apart when wall lies
       between them). A region goes to the part holding most of its points."""
    from scipy import ndimage

    up = np.asarray(up, dtype=np.float64)
    order = sorted(
        range(len(candidates)),
        key=lambda i: (candidates[i]["stem"], candidates[i]["kind"], i),
    )
    groups: list[list[dict]] = []
    for i in order:
        candidate = candidates[i]
        for group in groups:
            normal = _group_normal(group, up)
            if abs(candidate["normal"] @ normal) < math.cos(math.radians(MERGE_ANGLE)):
                continue
            offset = -float(np.median(np.concatenate([c["points"] for c in group]) @ normal))
            if abs(-float(np.median(candidate["points"] @ normal)) - offset) > (
                MERGE_OFFSET * height_unit
            ):
                continue
            group.append(candidate)
            break
        else:
            groups.append([candidate])

    planes = []
    for group in groups:
        normal = _group_normal(group, up)
        u = np.cross(up, normal)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        cell = MERGE_CELL * height_unit
        flat = [np.stack((c["points"] @ u, c["points"] @ v), 1) for c in group]
        low = np.concatenate(flat).min(0)
        cells = [np.floor((f - low) / cell).astype(int) for f in flat]
        shape = np.concatenate(cells).max(0) + 1
        occupied = np.zeros(shape, bool)
        for c in cells:
            occupied[c[:, 0], c[:, 1]] = True
        reach = max(1, round(MERGE_GAP / MERGE_CELL / 2))
        joined = ndimage.binary_dilation(occupied, np.ones((2 * reach + 1,) * 2, bool))
        parts, _ = ndimage.label(joined)
        members: dict[int, list[dict]] = {}
        for candidate, c in zip(group, cells, strict=True):
            part = int(np.bincount(parts[c[:, 0], c[:, 1]]).argmax())
            members.setdefault(part, []).append(candidate)
        for part in sorted(members):
            planes.append(_opening(members[part], up, height_unit))
    planes.sort(key=lambda p: (-p["frames"], p["stems"][0]))
    return planes


def _group_normal(group, up) -> np.ndarray:
    """Median member normal, made vertical and unit length."""
    normal = np.median(np.stack([c["normal"] for c in group]), 0)
    normal = normal - (normal @ up) * up
    return normal / np.linalg.norm(normal)


def _opening(cluster, up, height_unit) -> dict:
    normal = _group_normal(cluster, up)
    points = np.concatenate([c["points"] for c in cluster])
    offset = -float(np.median(points @ normal))
    u = np.cross(up, normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    margin = 0.02 * height_unit
    low_u, high_u = np.percentile(points @ u, [2, 98])
    low_v, high_v = np.percentile(points @ v, [2, 98])
    return {
        "plane": [*normal.tolist(), offset],
        "kind": majority_label([c["kind"] for c in cluster]),
        "axes": [u.tolist(), v.tolist()],
        "bounds": [low_u - margin, high_u + margin, low_v - margin, high_v + margin],
        # Distinct frames: one frame can give several regions (a window split by its
        # mullions), which must not pass the min_frames gate alone.
        "frames": len({c["stem"] for c in cluster}),
        "stems": sorted({c["stem"] for c in cluster}),
        "indices": sorted({c["index"] for c in cluster if "index" in c}),
        # Points seen through the region (for the mirror check); may be empty.
        "behind": np.concatenate([c.get("behind", np.zeros((0, 3))) for c in cluster]),
    }
