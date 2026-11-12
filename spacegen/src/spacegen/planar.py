"""Planar depth priors for walls, floors and ceilings (``splat.planar_prior``).

Blank walls give the photometric loss nothing to hold on to, and monocular depth bends on
them (a wall bulges or curls at its ends), so Gaussians settle a little in front of or
behind the true surface and smear as soon as the viewer moves (PlanarGS, AtlasGS and
3D Gaussian Flats report the same for indoor scenes). Each training frame is segmented
(Mask2Former on ADE20K, as in `spacegen.reflectors`) into ``wall``, ``floor`` and
``ceiling`` regions; the labels are cached in ``<depth_dir>/planar_labels/<stem>.png``
(uint8 on the depth grid: 0 other, 1 wall, 2 floor, 3 ceiling).

Two modes (``splat.planar_world``):

- **world** (default): one plane per physical wall, floor or ceiling, in world space.
  Each frame's regions get plane hypotheses (RANSAC in camera space, as below); their
  evidence (stereo depth, SfM points, monocular depth) goes to world space; hypotheses of
  the same surface are clustered (same side, normal within ``angle_deg``, evidence within
  ``offset_rel`` of the plane relative to its distance from the camera, overlapping
  extents), and one plane is refitted per cluster from the evidence of all frames (SfM
  points and stereo first, monocular depth only to break ties; Cauchy weights). Optional
  regularities, each kept only when the robust residual of the free fit grows by less
  than ``snap_tolerance`` (relative) plus ``snap_floor`` (of the depth):
  floors and ceilings level (normal = up), same-height floors merged into one level,
  walls vertical, walls parallel or perpendicular to the dominant wall direction
  (Manhattan). The planes are then rendered into every frame. A pixel takes its plane
  only where its own depth agrees (stereo within ``stereo_rel``, else monocular depth,
  rescaled once per frame and plane, within ``mono_rel``): furniture or a door leaf in
  front of a wall keeps its own depth. Where stereo already lies within
  ``keep_stereo`` of the plane, the stereo value is kept as the target.
- **frame** (the earlier behaviour): each region gets up to two planes RANSAC-fitted
  to that frame's depth (stereo where measured, else the fitted monocular depth), and
  where a plane explains the depth, its depth replaces it. Planes of different frames of
  the same wall disagree by ~2 % of depth.

Output, in ``<depth_dir>/planar/`` (the contract `spacegen.splat.train.Priors` reads):

- ``<stem>.npz``: ``inverse`` (inverse z-depth in SfM units on the depth grid, 0 off
  planes; float32 in world mode, float16 in frame mode), ``planar`` (bool) and, in world
  mode, ``plane`` (int16 world plane id per pixel, −1 none).
- ``summary.json``: ``mode``, the parameters, frame count, mean planar share and (world)
  counts of planes, refused pixels and regularity rules that fired.
- ``planes.json`` (world mode; contract in :func:`planes_document`): the world planes,
  for the navigation map (walls are obstacles) and the opening finder (doors and mirrors
  lie in wall planes).

The folder holds one mode at a time: a run with the other mode (or other world
parameters) rewrites it. Cached labels make that cheap; two trainings of different modes
must not run on one depth folder at the same time.

Coordinates: camera space is OpenCV (x right, y down, z forward); world space is the SfM
world of ``solution.cameras``; lengths are SfM units. A plane is ``n · x + d = 0`` with
``n`` a unit normal pointing to the side the cameras saw it from (into the room).
"""

from __future__ import annotations

import itertools
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .contracts import write_atomic, write_text_atomic
from .depth import near_inverse_depth, read_rgb
from .reflectors import SEGMENTER
from .sfm import Solution

PLANAR = ("wall", "floor", "ceiling")  # label codes 1, 2, 3; 0 = anything else
STEREO, SFM, MONO = 0, 1, 2  # evidence sources, most trusted first


# --- Segmentation (cached labels) -----------------------------------------------------


def read_labels(labels_dir, stem: str) -> np.ndarray | None:
    """Cached plane labels of one frame (uint8 codes, see ``PLANAR``), or None."""
    path = Path(labels_dir) / f"{stem}.png"
    if not path.exists():
        return None
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


def segment_planar_labels(
    image_paths: list[Path], shapes: dict, labels_dir, device: str = "cuda:0", log=print
) -> int:
    """Segment the images whose stem is in ``shapes`` (``stem → (rows, columns)`` of the
    depth grid) and have no cached labels yet; returns how many were segmented."""
    labels_dir = Path(labels_dir)
    todo = [p for p in image_paths if p.stem in shapes and read_labels(labels_dir, p.stem) is None]
    if not todo:
        return 0

    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    processor = AutoImageProcessor.from_pretrained(SEGMENTER)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(SEGMENTER)
    # Half precision on the GPU; the CPU has no fast half kernels for this model.
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    model = model.to(device, dtype).eval()
    names = {i: label.split(",")[0].strip() for i, label in model.config.id2label.items()}
    codes = np.zeros(max(names) + 2, np.uint8)  # +1 slot for "no label" (−1 → last)
    for i, name in names.items():
        if name in PLANAR:
            codes[i] = PLANAR.index(name) + 1
    labels_dir.mkdir(parents=True, exist_ok=True)

    for path in todo:
        rows, columns = shapes[path.stem]
        rgb = read_rgb(path, 640)
        with torch.no_grad():
            inputs = processor(images=rgb, return_tensors="pt").to(device)
            result = model(pixel_values=inputs["pixel_values"].to(dtype))
            labels = (
                processor.post_process_semantic_segmentation(
                    result, target_sizes=[(rows, columns)]
                )[0]
                .cpu()
                .numpy()
            )
        _, encoded = cv2.imencode(".png", codes[labels])
        write_atomic(labels_dir / f"{path.stem}.png", lambda s, b=encoded: s.write(b.tobytes()))
    log(f"planar: segmented {len(todo)} frames")
    return len(todo)


# --- Per-frame depth and planes ---------------------------------------------------------


def frame_depths(depth_dir, stem: str, fits: dict, scales: dict):
    """``(stereo, mono)`` z-depth maps on the depth grid (SfM units, 0 = none): the
    multi-view stereo depth ``mvs/<stem>.npy`` (None when the frame has none) and the
    fitted monocular depth (``a · mono + b`` from ``alignment.json``, near surfaces from
    metric depth, as `spacegen.splat.train.Priors` builds it). None without a fit."""
    depth_dir = Path(depth_dir)
    path = depth_dir / f"{stem}.npy"
    if not path.exists() or stem not in fits:
        return None
    inverse = fits[stem]["a"] * np.load(path).astype(np.float32) + fits[stem]["b"]
    metric_path = depth_dir / "metric" / f"{stem}.npy"
    if metric_path.exists() and stem in scales:
        inverse = near_inverse_depth(inverse, np.load(metric_path).astype(np.float32), scales[stem])
    mono = np.where(inverse > 0, 1 / np.maximum(inverse, 1e-9), 0.0).astype(np.float32)
    stereo_path = depth_dir / "mvs" / f"{stem}.npy"
    stereo = np.load(stereo_path).astype(np.float32) if stereo_path.exists() else None
    return stereo, mono


def pixel_rays(intrinsics: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """Camera rays ``(x, y, 1)`` [rows, columns, 3] of every pixel centre."""
    k = intrinsics
    ys, xs = np.mgrid[0:rows, 0:columns]
    return np.stack(
        ((xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], np.ones((rows, columns))), -1
    )


def fit_planes(points: np.ndarray, threshold: float, rng, planes: int = 2, iterations: int = 300):
    """Up to ``planes`` planes ``(normal, offset, inliers)`` found one after another
    (RANSAC, then a least-squares refit on the inliers). A point is an inlier when its
    distance to the plane is below ``threshold`` × its distance to the camera (the
    origin), since depth errors grow with distance."""
    found = []
    free = np.ones(len(points), bool)
    distance = np.linalg.norm(points, axis=1)
    for _ in range(planes):
        candidates = np.flatnonzero(free)
        if len(candidates) < 50:
            break
        best, best_count = None, 0
        for _ in range(iterations):
            sample = points[rng.choice(candidates, 3, replace=False)]
            normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
            length = np.linalg.norm(normal)
            if length < 1e-12:
                continue
            normal /= length
            inliers = free & (np.abs(points @ normal - sample[0] @ normal) < threshold * distance)
            count = int(inliers.sum())
            if count > best_count:
                best, best_count = inliers, count
        if best is None or best_count < 50:
            break
        centre = points[best].mean(0)
        _, _, axes = np.linalg.svd(points[best] - centre, full_matrices=False)
        normal = axes[2]
        offset = -float(centre @ normal)
        inliers = free & (np.abs(points @ normal + offset) < threshold * distance)
        found.append((normal, offset, inliers))
        free &= ~inliers
    return found


def plane_inverse_depth(rays: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Inverse z-depth along camera rays ``(x, y, 1)`` [...,3] of the plane n·p + d = 0
    (camera space); 0 where the ray misses it (parallel, or behind the camera)."""
    along = rays @ normal
    with np.errstate(divide="ignore", invalid="ignore"):
        z = -offset / along
    return np.where(np.isfinite(z) & (z > 0), 1 / np.where(z > 0, z, 1), 0.0)


def region_planes(
    depth: np.ndarray,
    labels: np.ndarray,
    rays: np.ndarray,
    rng,
    threshold: float = 0.015,
    min_share: float = 0.01,
    min_inlier_share: float = 0.6,
):
    """Per-frame plane hypotheses: for each connected wall, floor or ceiling region
    (eroded by 2 pixels) with depth on 30 % of it, up to two RANSAC planes that each hold
    a quarter of its depth and together most of it (else it is clutter the segmenter
    called a wall). Yields ``(kind code, region mask, normal, offset, inlier mask)`` in
    camera space; inlier masks of one region do not overlap."""
    for code in range(1, len(PLANAR) + 1):
        count, parts = cv2.connectedComponents((labels == code).astype(np.uint8))
        for part in range(1, count):
            # Away from the region's border, where segmentation and depth disagree.
            region = cv2.erode((parts == part).astype(np.uint8), np.ones((5, 5), np.uint8))
            region = region.astype(bool)
            if region.mean() < min_share:
                continue
            known = region & (depth > 0)
            if known.sum() < 0.3 * region.sum():
                continue
            points = rays[known] * depth[known][:, None]
            found = [
                fit
                for fit in fit_planes(points, threshold, rng)
                if fit[2].sum() >= 0.25 * len(points)
            ]
            if sum(int(fit[2].sum()) for fit in found) < min_inlier_share * len(points):
                continue
            for normal, offset, inliers in found:
                agrees = np.zeros_like(region)
                agrees[known] = inliers
                yield code, region, normal, offset, agrees


def frame_plane_target(depth: np.ndarray, labels: np.ndarray, rays: np.ndarray, rng, **fit):
    """Frame mode: ``(inverse, planar)`` of one frame from its own planes. Region pixels
    without depth take the plane only next to its inliers (the same wall, not a wall seen
    past a corner)."""
    rows, columns = depth.shape
    inverse = np.zeros((rows, columns), np.float32)
    planar = np.zeros((rows, columns), bool)
    for _, region, normal, offset, agrees in region_planes(depth, labels, rays, rng, **fit):
        plane = plane_inverse_depth(rays, normal, offset)
        near = cv2.dilate(agrees.astype(np.uint8), np.ones((9, 9), np.uint8))
        take = (agrees | (region & (depth <= 0) & near.astype(bool))) & (plane > 0)
        take &= ~planar
        inverse[take] = plane[take]
        planar |= take
    return inverse, planar


# --- World planes -----------------------------------------------------------------------


@dataclass(eq=False)
class Evidence:
    """World points that support a plane: ``points`` [N,3] (world), ``scale`` [N] (their
    distance from the camera that observed them, for relative residuals), ``source`` [N]
    (``STEREO``, ``SFM`` or ``MONO``) and ``ids`` [N] (SfM point id, −1 otherwise)."""

    points: np.ndarray
    scale: np.ndarray
    source: np.ndarray
    ids: np.ndarray

    @staticmethod
    def join(parts: list[Evidence]) -> Evidence:
        return Evidence(
            *(np.concatenate([getattr(p, f) for p in parts]) for f in Evidence.__dataclass_fields__)
        )

    def take(self, keep) -> Evidence:
        return Evidence(self.points[keep], self.scale[keep], self.source[keep], self.ids[keep])

    def unique(self) -> Evidence:
        """One copy of each SfM point (the one seen from nearest)."""
        sfm = np.flatnonzero(self.ids >= 0)
        if len(sfm) == 0:
            return self
        order = sfm[np.lexsort((self.scale[sfm], self.ids[sfm]))]
        _, first = np.unique(self.ids[order], return_index=True)
        keep = np.ones(len(self.ids), bool)
        keep[sfm] = False
        keep[order[first]] = True
        return self.take(keep)


@dataclass(eq=False)
class FramePlane:
    """One frame's plane hypothesis, in world space."""

    kind: int  # label code
    frame: int  # solution index
    position: int  # order among the training frames
    normal: np.ndarray
    offset: float
    evidence: Evidence


@dataclass(eq=False)
class WorldPlane:
    """One physical wall, floor or ceiling."""

    kind: int
    normal: np.ndarray
    offset: float
    members: list[int]  # FramePlane indices
    evidence: Evidence | None = None
    box: tuple | None = None  # see _box
    residual: dict = field(default_factory=dict)
    rules: list[str] = field(default_factory=list)
    frames: int = 0  # training frames that saw it
    free_score: float = 0.0  # robust residual before any regularity
    id: int = -1


def to_world_plane(normal, offset, camera_to_world) -> tuple[np.ndarray, float]:
    """Camera-space plane → world-space plane."""
    rotation, centre = camera_to_world[:3, :3], camera_to_world[:3, 3]
    world_normal = rotation @ normal
    return world_normal, float(offset - world_normal @ centre)


def frame_evidence(
    stereo, mono, labels, rays, camera_to_world, rng, sfm_pixels=None, stride: int = 5, **fit
):
    """World-space plane hypotheses ``[(kind, normal, offset, Evidence)]`` of one frame.

    The hypotheses are fitted as in frame mode (stereo where measured, else monocular
    depth). Their evidence: every ``stride``-th inlier pixel, as a stereo point where
    stereo exists and a monocular one elsewhere, plus the frame's SfM points
    (``sfm_pixels``: ``(ids, rows, columns, points)``) that fall on inlier pixels.
    Normals point towards the camera."""
    depth = mono if stereo is None else np.where(stereo > 0, stereo, mono)
    rotation, centre = camera_to_world[:3, :3], camera_to_world[:3, 3]
    grid = np.zeros(depth.shape, bool)
    grid[stride // 2 :: stride, stride // 2 :: stride] = True
    found = []
    for code, _, normal, offset, agrees in region_planes(depth, labels, rays, rng, **fit):
        if offset < 0:  # the camera (origin) on the positive side
            normal, offset = -normal, -offset
        pick = agrees & grid
        local = rays[pick] * depth[pick][:, None]
        source = np.full(len(local), MONO, np.uint8)
        if stereo is not None:
            source[stereo[pick] > 0] = STEREO
        parts = [
            Evidence(
                (local @ rotation.T + centre).astype(np.float32),
                np.linalg.norm(local, axis=1).astype(np.float32),
                source,
                np.full(len(local), -1, np.int64),
            )
        ]
        if sfm_pixels is not None:
            ids, rows, columns, points = sfm_pixels
            on = agrees[rows, columns]
            distance = np.linalg.norm(points[on] - centre, axis=1)
            # Only points near this frame's plane: a point on a picture frame is not wall.
            local_sfm = (points[on] - centre) @ rotation
            close = np.abs(local_sfm @ normal + offset) < 3 * fit.get("threshold", 0.015) * distance
            parts.append(
                Evidence(
                    points[on][close].astype(np.float32),
                    distance[close].astype(np.float32),
                    np.full(int(close.sum()), SFM, np.uint8),
                    ids[on][close],
                )
            )
        world_normal, world_offset = to_world_plane(normal, offset, camera_to_world)
        found.append((code, world_normal, world_offset, Evidence.join(parts)))
    return found


def _weights(evidence: Evidence, mono_weight: float) -> np.ndarray:
    """Inverse-variance weights: depth errors grow with distance (1 / scale²), and
    monocular points count ``mono_weight``."""
    base = np.where(evidence.source == MONO, mono_weight, 1.0)
    return base / np.maximum(evidence.scale, 1e-6) ** 2


def _weighted_plane(points, weights, reference):
    """Least-squares plane (normal, offset) with the normal on ``reference``'s side."""
    total = weights.sum()
    centre = (weights[:, None] * points).sum(0) / total
    spread = points - centre
    covariance = (weights[:, None] * spread).T @ spread / total
    normal = np.linalg.eigh(covariance)[1][:, 0]
    if normal @ reference < 0:
        normal = -normal
    return normal, -float(normal @ centre)


def trusted_enough(evidence: Evidence, min_points: int = 50, min_spread: float = 0.05) -> bool:
    """Whether the stereo and SfM points alone fix a plane: enough of them, spread in two
    directions over at least ``min_spread`` × their distance from the camera (points on
    one line leave the plane free to turn about it)."""
    trusted = evidence.source != MONO
    if trusted.sum() < min_points:
        return False
    points = evidence.points[trusted]
    spread = np.linalg.eigvalsh(np.cov(points.T))
    return bool(np.sqrt(max(spread[1], 0)) >= min_spread * np.median(evidence.scale[trusted]))


def robust_plane(
    evidence: Evidence,
    reference: np.ndarray,
    mono_weight: float = 0.05,
    sigma: float = 0.01,
    iterations: int = 6,
    normal: np.ndarray | None = None,
):
    """Plane ``(normal, offset)`` through ``evidence`` by iteratively reweighted least
    squares with Cauchy weights on the relative residual (``sigma`` of the distance from
    the camera). Monocular points count ``mono_weight`` when the stereo and SfM points
    fix the plane on their own, and fully otherwise. With ``normal``, only the offset is
    fitted (the normal is held fixed)."""
    evidence = evidence.unique()
    weights = _weights(evidence, mono_weight if trusted_enough(evidence) else 1.0)
    robust = np.ones_like(weights)
    fixed = normal
    for _ in range(iterations):
        w = weights * robust
        if fixed is None:
            normal, offset = _weighted_plane(evidence.points, w, reference)
        else:
            offset = -float((w * (evidence.points @ fixed)).sum() / w.sum())
        residual = (evidence.points @ normal + offset) / evidence.scale
        robust = 1 / (1 + (residual / sigma) ** 2)
    return normal, offset


def plane_residual(evidence: Evidence, normal, offset, mono_weight: float = 0.05) -> dict:
    """Relative residuals ``|n · p + d| / scale`` of the plane's evidence: median and 90th
    percentile of the stereo and SfM points (or of all points when they do not fix the
    plane, ``"trusted": False``), and ``score``: a robust RMS (Cauchy, scale 1 %; equal to
    the RMS for small residuals) used to gate the regularities.
    """
    evidence = evidence.unique()
    trusted = trusted_enough(evidence)
    chosen = evidence.take(evidence.source != MONO) if trusted else evidence
    residual = np.abs(chosen.points @ normal + offset) / chosen.scale
    weights = _weights(chosen, 1.0)
    cauchy = 0.01**2 * np.log1p((residual / 0.01) ** 2)
    score = float(np.sqrt((weights * cauchy).sum() / weights.sum()))
    return {
        "trusted": trusted,
        "points": len(residual),
        "median": float(np.median(residual)),
        "p90": float(np.percentile(residual, 90)),
        "score": score,
    }


def _subsample(evidence: Evidence, count: int, rng) -> Evidence:
    if len(evidence.points) <= count:
        return evidence
    return evidence.take(rng.choice(len(evidence.points), count, replace=False))


def _distance_rel(evidence: Evidence, normal, offset) -> float:
    """Median relative distance of ``evidence`` from a plane."""
    return float(np.median(np.abs(evidence.points @ normal + offset) / evidence.scale))


def _box(evidence: Evidence) -> tuple:
    """``(low, high, scale)``: bounding box of 5–95 % of the points (world) and their
    median distance from the camera."""
    low, high = np.percentile(evidence.points, [5, 95], axis=0)
    return low, high, float(np.median(evidence.scale))


def _union(a: tuple, b: tuple) -> tuple:
    return np.minimum(a[0], b[0]), np.maximum(a[1], b[1]), max(a[2], b[2])


def _boxes_touch(a: tuple, b: tuple, margin: float) -> bool:
    """Whether two boxes come within ``margin`` × the larger median distance."""
    pad = margin * max(a[2], b[2])
    return bool(np.all(a[0] - pad <= b[1]) and np.all(b[0] - pad <= a[1]))


@dataclass
class WorldSettings:
    """Thresholds of the world-plane fit. Angles in degrees; ``*_rel`` are fractions of
    the distance from the camera; ``margin`` is a fraction of the median distance."""

    angle_deg: float = 8.0  # same surface: normals within this
    offset_rel: float = 0.02  # same surface: stereo and SfM points this close to the plane
    mono_offset_rel: float = 0.05  # ... or, without them, monocular points this close
    margin: float = 0.15  # same surface: extents this close
    min_frames: int = 3  # planes seen in fewer frames are dropped
    mono_weight: float = 0.05  # monocular evidence when stereo and SfM suffice
    snap_deg: float = 5.0  # regularities: level, vertical, Manhattan within this
    snap_tolerance: float = 0.1  # ... kept when the robust residual grows by less than this
    snap_floor: float = 0.001  # ... plus this (relative to depth)
    level_rel: float = 0.02  # floors this close in height are one level
    manhattan_share: float = 0.6  # wall support near the dominant axes needed for Manhattan
    kind_deg: float = 20.0  # hypotheses must face as their label says within this
    window: int = 10  # a frame's candidate planes: those seen within this many frames
    stereo_rel: float = 0.02  # a pixel's stereo depth must lie this close to its plane
    mono_rel: float = 0.04  # ... or its monocular depth, rescaled per frame and plane
    mono_scale_rel: float = 0.15  # larger per-frame rescaling: the plane is not in view
    keep_stereo: float = 0.005  # keep stereo this close to the plane as the target


def _split_sample(evidence: Evidence, count: int, rng) -> Evidence:
    """Up to ``count`` trusted (stereo, SfM) and ``count`` monocular points."""
    trusted = evidence.source != MONO
    return Evidence.join(
        [
            _subsample(evidence.take(trusted), count, rng),
            _subsample(evidence.take(~trusted), count, rng),
        ]
    )


def _same_surface(evidence: Evidence, normal, offset, settings) -> float | None:
    """Median relative distance of ``evidence`` from a plane, from its trusted points
    when it has 30 of them (limit ``offset_rel``), else from its monocular points (limit
    ``mono_offset_rel``: a frame's monocular depth is off by a few % as a whole); None
    when that is beyond the limit."""
    trusted = evidence.source != MONO
    if trusted.sum() >= 30:
        distance = _distance_rel(evidence.take(trusted), normal, offset)
        return distance if distance <= settings.offset_rel else None
    distance = _distance_rel(evidence, normal, offset)
    return distance if distance <= settings.mono_offset_rel else None


def cluster_planes(hypotheses: list[FramePlane], settings: WorldSettings, rng) -> list[WorldPlane]:
    """Group the frames' hypotheses into one plane per surface (greedy assignment by
    decreasing support, then twice: merging of compatible groups and reassignment of
    every hypothesis to its best group) and fit each group robustly. Groups seen in fewer
    than ``min_frames`` frames are dropped."""
    cos_limit = np.cos(np.radians(settings.angle_deg))
    samples = [_split_sample(h.evidence, 300, rng) for h in hypotheses]
    boxes = [_box(h.evidence) for h in hypotheses]

    def fits(plane: WorldPlane, index: int) -> float | None:
        """Distance of hypothesis ``index`` from ``plane``; None when another surface."""
        h = hypotheses[index]
        if h.kind != plane.kind or h.normal @ plane.normal < cos_limit:
            return None
        if not _boxes_touch(boxes[index], plane.box, settings.margin):
            return None
        return _same_surface(samples[index], plane.normal, plane.offset, settings)

    def best_plane(planes: list[WorldPlane], index: int) -> int | None:
        scores = [(fits(p, index), k) for k, p in enumerate(planes)]
        scores = [(s, k) for s, k in scores if s is not None]
        return min(scores)[1] if scores else None

    def single(index: int) -> WorldPlane:
        h = hypotheses[index]
        return WorldPlane(h.kind, h.normal.copy(), h.offset, [index], samples[index], boxes[index])

    def refit(plane: WorldPlane) -> None:
        plane.evidence = Evidence.join([samples[m] for m in plane.members])
        plane.box = boxes[plane.members[0]]
        for m in plane.members[1:]:
            plane.box = _union(plane.box, boxes[m])
        plane.normal, plane.offset = robust_plane(
            Evidence.join([hypotheses[m].evidence for m in plane.members]),
            plane.normal,
            settings.mono_weight,
            iterations=3,
        )

    def merge(planes: list[WorldPlane]) -> None:
        merged = True
        while merged:
            merged = False
            for a, b in itertools.combinations(range(len(planes)), 2):
                pa, pb = planes[a], planes[b]
                if pa.kind != pb.kind or pa.normal @ pb.normal < cos_limit:
                    continue
                if not _boxes_touch(pa.box, pb.box, settings.margin):
                    continue
                sa = _split_sample(pa.evidence, 600, rng)
                sb = _split_sample(pb.evidence, 600, rng)
                if (
                    _same_surface(sa, pb.normal, pb.offset, settings) is not None
                    and _same_surface(sb, pa.normal, pa.offset, settings) is not None
                ):
                    pa.members += pb.members
                    refit(pa)
                    del planes[b]
                    merged = True
                    break

    # Greedy: strongest hypotheses first (most trusted points, then most points); a
    # plane follows its members by least squares over their samples.
    order = sorted(
        range(len(hypotheses)),
        key=lambda i: (
            -int((hypotheses[i].evidence.source != MONO).sum()),
            -len(hypotheses[i].evidence.points),
        ),
    )
    planes: list[WorldPlane] = []
    for index in order:
        k = best_plane(planes, index)
        if k is None:
            planes.append(single(index))
            continue
        plane = planes[k]
        plane.members.append(index)
        plane.evidence = Evidence.join([plane.evidence, samples[index]])
        plane.box = _union(plane.box, boxes[index])
        plane.normal, plane.offset = _weighted_plane(
            plane.evidence.points, _weights(plane.evidence, settings.mono_weight), plane.normal
        )
    for plane in planes:
        refit(plane)

    # Merge groups of one surface; reassign every hypothesis to the group that explains
    # it best (undoes chaining through intermediate hypotheses).
    for _ in range(2):
        merge(planes)
        groups: dict[int, list[int]] = {}
        alone = []
        for index in range(len(hypotheses)):
            k = best_plane(planes, index)
            if k is None:
                alone.append(index)
            else:
                groups.setdefault(k, []).append(index)
        kept = []
        for k, members in sorted(groups.items()):
            planes[k].members = members
            refit(planes[k])
            kept.append(planes[k])
        planes = kept + [single(index) for index in alone]
    merge(planes)

    planes = [
        p for p in planes if len({hypotheses[m].frame for m in p.members}) >= settings.min_frames
    ]
    for plane in planes:
        plane.frames = len({hypotheses[m].frame for m in plane.members})
        plane.evidence = Evidence.join([hypotheses[m].evidence for m in plane.members]).unique()
        plane.normal, plane.offset = robust_plane(
            plane.evidence, plane.normal, settings.mono_weight
        )
        plane.residual = plane_residual(
            plane.evidence, plane.normal, plane.offset, settings.mono_weight
        )
        plane.free_score = plane.residual["score"]
    return planes


def estimate_up(planes: list[WorldPlane], camera_up: np.ndarray) -> np.ndarray:
    """Up: the mean of floor normals and negated ceiling normals within 30° of the
    cameras' mean up direction, weighted by their stereo and SfM support (by all their
    support when none has any); that direction when there are none."""
    candidates = []
    for plane in planes:
        if plane.kind == 1:
            continue
        normal = plane.normal if plane.kind == 2 else -plane.normal
        if normal @ camera_up > np.cos(np.radians(30)):
            source = plane.evidence.source
            candidates.append((normal, int((source != MONO).sum()), len(source)))
    if not candidates:
        return camera_up / np.linalg.norm(camera_up)
    column = 1 if sum(c[1] for c in candidates) > 0 else 2
    total = sum(c[column] * c[0] for c in candidates)
    return total / np.linalg.norm(total)


def hypothesis_up(hypotheses: list[FramePlane], fallback: np.ndarray) -> np.ndarray:
    """Up from the frames' floor and (negated) ceiling hypotheses, by voting: each one's
    normal is a candidate, and the candidate with most support within 15° wins (weights:
    stereo and SfM points plus one). Then the weighted mean within 15° of it, and within
    10° of that. Camera axes are no guide: a walking phone points every way.
    ``fallback`` when there are no floor or ceiling hypotheses."""
    normals, weights = [], []
    for h in hypotheses:
        if h.kind != 1:
            normals.append(h.normal if h.kind == 2 else -h.normal)
            weights.append(1 + int((h.evidence.source != MONO).sum()))
    if not normals:
        return fallback / np.linalg.norm(fallback)
    normals, weights = np.array(normals), np.array(weights, float)
    close = normals @ normals.T > np.cos(np.radians(15))
    up = normals[np.argmax(close.astype(float) @ weights)]
    for limit in (15, 10):
        chosen = normals @ up > np.cos(np.radians(limit))
        total = (weights[chosen, None] * normals[chosen]).sum(0)
        up = total / np.linalg.norm(total)
    return up


def plausible(hypotheses: list[FramePlane], up: np.ndarray, settings) -> list[FramePlane]:
    """Hypotheses whose normal fits their label: floors facing up and ceilings down within
    ``kind_deg``, walls within ``kind_deg`` of vertical. Monocular depth seen at a grazing
    angle bends, and a region can mix a wall with the floor below it."""
    limit = np.cos(np.radians(settings.kind_deg))
    kept = []
    for h in hypotheses:
        along = h.normal @ up
        if h.kind == 1:
            ok = abs(along) < np.sin(np.radians(settings.kind_deg))
        else:
            ok = (along if h.kind == 2 else -along) > limit
        if ok:
            kept.append(h)
    return kept


def _allowed(free_score: float, settings: WorldSettings) -> float:
    return free_score * (1 + settings.snap_tolerance) + settings.snap_floor


def _try_snap(plane: WorldPlane, normal: np.ndarray, settings: WorldSettings, name: str) -> bool:
    """Hold ``plane``'s normal at ``normal`` (refitting the offset) when the robust
    residual stays within the tolerance of the free fit's; returns whether it did."""
    offset = robust_plane(plane.evidence, normal, settings.mono_weight, normal=normal)[1]
    residual = plane_residual(plane.evidence, normal, offset, settings.mono_weight)
    if residual["score"] > _allowed(plane.free_score, settings):
        return False
    plane.normal, plane.offset, plane.residual = normal, offset, residual
    plane.rules.append(name)
    return True


def regularize(planes: list[WorldPlane], up: np.ndarray, settings: WorldSettings) -> dict:
    """Optional regularities (see the module docstring), each gated by the residual.
    Returns per rule how many planes it was tried on and how many it changed."""
    counts = {
        rule: {"tried": 0, "fired": 0}
        for rule in ("level", "one_level", "merge", "vertical", "manhattan")
    }
    near = np.sin(np.radians(settings.snap_deg))

    # Near-duplicates of one surface that clustering kept apart (each side's monocular
    # offset just over the limit): one plane when their joint fit is as good.
    merged = True
    while merged:
        merged = False
        for a, b in itertools.combinations(planes, 2):
            if a.kind != b.kind or a.normal @ b.normal < np.cos(np.radians(settings.snap_deg)):
                continue
            if not _boxes_touch(a.box, b.box, settings.margin):
                continue
            scale = float(np.median(np.r_[a.evidence.scale, b.evidence.scale]))
            if abs(a.offset - b.offset) > settings.mono_offset_rel * scale:
                continue
            counts["merge"]["tried"] += 1
            joined = Evidence.join([a.evidence, b.evidence])
            normal, offset = robust_plane(joined, a.normal, settings.mono_weight)
            residual = plane_residual(joined, normal, offset, settings.mono_weight)
            if residual["score"] > _allowed(max(a.free_score, b.free_score), settings):
                continue
            counts["merge"]["fired"] += 1
            a.normal, a.offset, a.evidence, a.residual = normal, offset, joined, residual
            a.members += b.members
            a.frames += b.frames
            a.box = _union(a.box, b.box)
            a.free_score = residual["score"]
            a.rules = sorted(set(a.rules) | {"merge"})
            planes.remove(b)
            merged = True
            break

    # Floors and ceilings level.
    for plane in planes:
        if plane.kind == 1:
            continue
        target = up if plane.kind == 2 else -up
        if np.linalg.norm(np.cross(plane.normal, target)) < near and plane.normal @ target > 0:
            counts["level"]["tried"] += 1
            counts["level"]["fired"] += _try_snap(plane, target.copy(), settings, "level")

    # Level floors (and ceilings) at one height are one plane.
    for kind in (2, 3):
        level = [p for p in planes if p.kind == kind and "level" in p.rules]
        level.sort(key=lambda p: -len(p.evidence.points))
        while level:
            first = level.pop(0)
            scale = float(np.median(first.evidence.scale))
            same = [p for p in level if abs(p.offset - first.offset) < settings.level_rel * scale]
            if not same:
                continue
            counts["one_level"]["tried"] += 1
            joined = Evidence.join([first.evidence, *[p.evidence for p in same]])
            offset = robust_plane(joined, first.normal, settings.mono_weight, normal=first.normal)[
                1
            ]
            residual = plane_residual(joined, first.normal, offset, settings.mono_weight)
            before = max(first.free_score, *[p.free_score for p in same])
            if residual["score"] > _allowed(before, settings):
                continue
            counts["one_level"]["fired"] += 1
            first.evidence, first.offset, first.residual = joined, offset, residual
            for p in same:
                first.members += p.members
                planes.remove(p)
                level.remove(p)
            first.rules.append("one_level")

    # Walls vertical.
    walls = [p for p in planes if p.kind == 1]
    for plane in walls:
        if abs(plane.normal @ up) < near:
            counts["vertical"]["tried"] += 1
            level_normal = plane.normal - (plane.normal @ up) * up
            level_normal /= np.linalg.norm(level_normal)
            counts["vertical"]["fired"] += _try_snap(plane, level_normal, settings, "vertical")

    # Manhattan: vertical walls near the dominant direction (or 90° from it).
    vertical = [p for p in walls if "vertical" in p.rules]
    if vertical:
        across = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
        across /= np.linalg.norm(across)
        along = np.cross(up, across)
        angles = np.array([np.arctan2(p.normal @ along, p.normal @ across) for p in vertical])
        support = np.array([len(p.evidence.points) for p in vertical], float)
        dominant = np.angle((support * np.exp(4j * angles)).sum()) / 4
        off = np.abs((angles - dominant + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        close = off < np.radians(settings.snap_deg)
        if support[close].sum() >= settings.manhattan_share * support.sum():
            for plane, angle, is_close in zip(vertical, angles, close, strict=True):
                if not is_close:
                    continue
                counts["manhattan"]["tried"] += 1
                snapped = dominant + np.round((angle - dominant) / (np.pi / 2)) * np.pi / 2
                normal = np.cos(snapped) * across + np.sin(snapped) * along
                counts["manhattan"]["fired"] += _try_snap(plane, normal, settings, "manhattan")
    return counts


def plane_basis(plane: WorldPlane, up: np.ndarray):
    """In-plane axes ``(u, v)``: for walls u horizontal and v up; otherwise any pair."""
    helper = up if abs(plane.normal @ up) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(helper, plane.normal)
    if abs(plane.normal @ up) >= 0.9 and np.linalg.norm(u) < 0.1:
        u = np.cross([0, 1.0, 0], plane.normal)
    u /= np.linalg.norm(u)
    return u, np.cross(plane.normal, u)


class Extent:
    """Where a plane was observed: the convex hull of its evidence (points within
    ``offset_rel`` of it) in its in-plane coordinates, grown by ``margin`` × the
    median distance from the camera, rasterised for fast lookups."""

    def __init__(self, plane: WorldPlane, up: np.ndarray, settings: WorldSettings, cells=256):
        from scipy.spatial import ConvexHull

        self.u, self.v = plane_basis(plane, up)
        evidence = plane.evidence
        near = np.abs(evidence.points @ plane.normal + plane.offset) / evidence.scale
        points = evidence.points[near < settings.offset_rel]
        if len(points) < 3:
            points = evidence.points
        coordinates = np.stack((points @ self.u, points @ self.v), 1)
        try:
            hull = coordinates[ConvexHull(coordinates).vertices]
        except Exception:  # degenerate (collinear) evidence
            hull = coordinates[[0, -1]]
        self.hull = hull
        self.origin = -plane.offset * plane.normal
        pad = settings.margin * float(np.median(evidence.scale))
        self.low = hull.min(0) - pad
        self.cell = float((hull.max(0) + pad - self.low).max()) / cells
        size = np.ceil((hull.max(0) + pad - self.low) / self.cell).astype(int) + 1
        mask = np.zeros((size[1], size[0]), np.uint8)
        corners = np.round((hull - self.low) / self.cell).astype(np.int32)
        cv2.fillConvexPoly(mask, corners, 1)
        radius = max(1, round(pad / self.cell))
        self.mask = cv2.dilate(
            mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        )

    def contains(self, points: np.ndarray) -> np.ndarray:
        cells = np.floor((np.stack((points @ self.u, points @ self.v), -1) - self.low) / self.cell)
        cells = cells.astype(np.int64)
        rows, columns = self.mask.shape
        inside = (cells[..., 0] >= 0) & (cells[..., 0] < columns)
        inside &= (cells[..., 1] >= 0) & (cells[..., 1] < rows)
        found = np.zeros(points.shape[:-1], bool)
        found[inside] = self.mask[cells[..., 1][inside], cells[..., 0][inside]] > 0
        return found

    def polygon(self) -> np.ndarray:
        """The hull's corners as world points [K,3] (on the plane)."""
        return self.origin + self.hull[:, :1] * self.u + self.hull[:, 1:] * self.v


def render_target(
    planes: list[WorldPlane],
    extents: list[Extent],
    candidates: list[int],
    stereo,
    mono,
    labels,
    rays,
    world_to_camera,
    settings: WorldSettings,
):
    """Plane target of one frame: ``(inverse float32, planar bool, plane int16, refused
    bool)``. Each wall, floor or ceiling pixel (eroded by 2) takes the candidate plane of
    its kind that it lies on (inside the plane's extent) and that its own depth agrees
    with best; ``refused`` marks pixels that some candidate covered but none agreed with
    (furniture, a door leaf, a deep opening)."""
    rows, columns = labels.shape
    rotation, translation = world_to_camera[:3, :3], world_to_camera[:3, 3]
    has_stereo = np.zeros((rows, columns), bool) if stereo is None else stereo > 0
    eroded = {
        code: cv2.erode((labels == code).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        for code in range(1, len(PLANAR) + 1)
    }
    camera_to_world = np.linalg.inv(world_to_camera)
    best = np.full((rows, columns), np.inf, np.float32)
    inverse = np.zeros((rows, columns), np.float32)
    plane_id = np.full((rows, columns), -1, np.int16)
    covered = np.zeros((rows, columns), bool)
    for k in candidates:
        plane = planes[k]
        normal = rotation @ plane.normal
        offset = float(plane.offset - normal @ translation)
        target = plane_inverse_depth(rays, normal, offset).astype(np.float32)
        region = eroded[plane.kind] & (target > 0)
        if not region.any():
            continue
        z = np.where(region, 1 / np.maximum(target, 1e-9), 0)
        world = (rays * z[..., None]) @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
        region &= extents[k].contains(world)
        if not region.any():
            continue
        covered |= region

        error = np.full((rows, columns), np.inf, np.float32)
        on_stereo = region & has_stereo
        if on_stereo.any():
            error[on_stereo] = np.abs(stereo[on_stereo] * target[on_stereo] - 1)
            error[on_stereo & (error > settings.stereo_rel)] = np.inf
        on_mono = region & ~has_stereo & (mono > 0)
        if on_mono.any():
            ratio = 1 / (target[on_mono] * mono[on_mono])  # plane depth / mono depth
            scale = float(np.median(ratio))
            if abs(scale - 1) < settings.mono_scale_rel:
                mono_error = np.abs(ratio / scale - 1)
                error[on_mono] = np.where(mono_error < settings.mono_rel, mono_error, np.inf)
        better = error < best
        best[better] = error[better]
        inverse[better] = target[better]
        plane_id[better] = plane.id

    planar = np.isfinite(best)
    if stereo is not None and settings.keep_stereo > 0:
        keep = planar & has_stereo & (best <= settings.keep_stereo)
        inverse[keep] = 1 / stereo[keep]
    return inverse, planar, plane_id, covered & ~planar


def planes_document(planes: list[WorldPlane], extents: list[Extent], up, counts, settings) -> dict:
    """``planes.json`` contract (version 1). World = the SfM world of the run's cameras
    (`splat/cameras.json`), lengths in SfM units (one camera height ≈ 1.5 m; see
    `spacegen.scene_frame` for the conversion). Top level: ``up`` (unit vector),
    ``rules`` (per regularity: planes ``tried`` / ``fired``), ``settings`` and
    ``planes``, each with:

    - ``id`` (the value in the targets' ``plane`` map), ``kind`` (wall/floor/ceiling);
    - ``normal`` (unit, pointing to the side the cameras saw it from), ``offset``: the
      plane is ``normal · x + offset = 0``;
    - ``polygon``: convex hull of the observed part, world points [K,3] on the plane
      (doors and other openings lie inside a wall's polygon);
    - ``bounds``: ``[[min x, y, z], [max x, y, z]]`` of the polygon;
    - for walls, ``segment`` (two world points: the polygon's horizontal ends at the
      height of its lowest corner) and ``heights`` (lowest and highest corner along up,
      relative to the plane's origin point);
    - ``frames`` (training frames that saw it), ``support`` (evidence points per source),
      ``residual`` (relative to the distance from the camera: ``median``, ``p90`` of the
      stereo and SfM points, or of all points when ``trusted`` is false), ``rules``
      (regularities applied).
    """
    entries = []
    for plane, extent in zip(planes, extents, strict=True):
        polygon = extent.polygon()
        source = plane.evidence.source
        entry = {
            "id": plane.id,
            "kind": PLANAR[plane.kind - 1],
            "normal": plane.normal.round(6).tolist(),
            "offset": round(float(plane.offset), 6),
            "polygon": polygon.round(5).tolist(),
            "bounds": [polygon.min(0).round(5).tolist(), polygon.max(0).round(5).tolist()],
            "frames": plane.frames,
            "support": {
                "stereo": int((source == STEREO).sum()),
                "sfm": int((source == SFM).sum()),
                "mono": int((source == MONO).sum()),
            },
            "residual": plane.residual,
            "rules": plane.rules,
        }
        if plane.kind == 1:
            u = extent.hull[:, 0]
            lowest = extent.hull[:, 1].min()
            ends = [extent.origin + x * extent.u + lowest * extent.v for x in (u.min(), u.max())]
            entry["segment"] = np.round(ends, 5).tolist()
            entry["heights"] = [round(float(lowest), 5), round(float(extent.hull[:, 1].max()), 5)]
        entries.append(entry)
    return {
        "version": 1,
        "frame": "sfm world",
        "up": np.asarray(up).round(6).tolist(),
        "rules": counts,
        "settings": settings.__dict__,
        "planes": entries,
    }


def sfm_frame_pixels(solution: Solution, indices, shape_of) -> dict:
    """Per solution index: ``(ids, rows, columns, points)`` of the SfM points it observed
    that project onto its depth grid (``shape_of(index) → (rows, columns)``)."""
    views = np.concatenate([np.asarray(v, np.int64) for v in solution.point_views] or [[]])
    views = views.astype(np.int64)
    owners = np.repeat(np.arange(len(solution.point_views)), [len(v) for v in solution.point_views])
    result = {}
    for index in indices:
        ids = owners[views == index]
        rows, columns = shape_of(index)
        camera = solution.cameras[index].resized(columns, rows)
        local = (
            solution.points[ids] @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
        )
        front = local[:, 2] > 1e-6
        pixel = local[front] @ camera.intrinsics.T
        u = np.round(pixel[:, 0] / pixel[:, 2]).astype(np.int64)
        v = np.round(pixel[:, 1] / pixel[:, 2]).astype(np.int64)
        inside = (u >= 0) & (u < columns) & (v >= 0) & (v < rows)
        ids = ids[front][inside]
        result[index] = (ids, v[inside], u[inside], solution.points[ids])
    return result


def world_planes(
    solution: Solution,
    train: list[int],
    depth_dir,
    labels_dir,
    settings: WorldSettings,
    log=print,
    threshold: float = 0.015,
):
    """Fit the world planes of a capture: ``(planes, up, counts, hypotheses)``."""
    depth_dir = Path(depth_dir)
    fits = json.loads((depth_dir / "alignment.json").read_text())
    scales_path = depth_dir / "metric" / "scale.json"
    scales = json.loads(scales_path.read_text()) if scales_path.exists() else {}
    rng = np.random.default_rng(0)
    stems = {i: solution.image_paths[i].stem for i in train}
    usable = [
        i
        for i in sorted(train)
        if stems[i] in fits and read_labels(labels_dir, stems[i]) is not None
    ]
    shape = {i: read_labels(labels_dir, stems[i]).shape for i in usable}
    sfm = sfm_frame_pixels(solution, usable, shape.get)

    hypotheses = []
    for position, index in enumerate(usable):
        depths = frame_depths(depth_dir, stems[index], fits, scales)
        if depths is None:
            continue
        stereo, mono = depths
        labels = read_labels(labels_dir, stems[index])
        rows, columns = labels.shape
        camera = solution.cameras[index].resized(columns, rows)
        rays = pixel_rays(camera.intrinsics, rows, columns)
        for code, normal, offset, evidence in frame_evidence(
            stereo, mono, labels, rays, camera.camera_to_world, rng, sfm[index], threshold=threshold
        ):
            hypotheses.append(FramePlane(code, index, position, normal, offset, evidence))
    log(f"planar: {len(hypotheses)} plane hypotheses in {len(usable)} frames")

    camera_up = -np.mean([solution.cameras[i].camera_to_world[:3, 1] for i in usable], axis=0)
    first_up = hypothesis_up(hypotheses, camera_up)
    hypotheses = plausible(hypotheses, first_up, settings)
    log(f"planar: {len(hypotheses)} hypotheses facing the right way")
    planes = cluster_planes(hypotheses, settings, rng)
    up = estimate_up(planes, first_up)
    counts = regularize(planes, up, settings)
    for k, plane in enumerate(planes):
        plane.id = k
    return planes, up, counts, hypotheses, usable


def world_targets(
    solution: Solution,
    planes: list[WorldPlane],
    extents: list[Extent],
    hypotheses: list[FramePlane],
    usable: list[int],
    depth_dir,
    labels_dir,
    settings: WorldSettings,
):
    """Yield ``(index, inverse, planar, plane, refused, labels)`` for every usable frame."""
    depth_dir = Path(depth_dir)
    fits = json.loads((depth_dir / "alignment.json").read_text())
    scales_path = depth_dir / "metric" / "scale.json"
    scales = json.loads(scales_path.read_text()) if scales_path.exists() else {}
    seen = [set() for _ in usable]  # plane ids per frame position
    for plane in planes:
        for m in plane.members:
            seen[hypotheses[m].position].add(plane.id)
    for position, index in enumerate(usable):
        stem = solution.image_paths[index].stem
        depths = frame_depths(depth_dir, stem, fits, scales)
        if depths is None:
            continue
        stereo, mono = depths
        labels = read_labels(labels_dir, stem)
        rows, columns = labels.shape
        camera = solution.cameras[index].resized(columns, rows)
        rays = pixel_rays(camera.intrinsics, rows, columns)
        nearby = range(
            max(0, position - settings.window), min(len(usable), position + settings.window + 1)
        )
        candidates = sorted(set().union(*(seen[p] for p in nearby)))
        yield (
            index,
            *render_target(
                planes,
                extents,
                candidates,
                stereo,
                mono,
                labels,
                rays,
                camera.world_to_camera,
                settings,
            ),
            labels,
        )


# --- Stage ------------------------------------------------------------------------------


def planar_priors(
    solution: Solution,
    train: list[int],
    depth_dir,
    device: str = "cuda:0",
    log=print,
    world: bool = True,
    settings: WorldSettings | None = None,
    output=None,
    labels_dir=None,
    min_share: float = 0.01,
    threshold: float = 0.015,
    min_inlier_share: float = 0.6,
) -> dict:
    """Write ``planar/`` (see the module docstring); ``output`` and ``labels_dir``
    default to ``<depth_dir>/planar`` and ``<depth_dir>/planar_labels``. In frame mode,
    frames that already have their file are kept, so re-sliced extra frames added later
    get theirs; world mode refits all frames whenever one is missing."""
    depth_dir = Path(depth_dir)
    output = Path(output) if output is not None else depth_dir / "planar"
    labels_dir = Path(labels_dir) if labels_dir is not None else depth_dir / "planar_labels"
    settings = settings or WorldSettings()
    summary_path = output / "summary.json"
    fits_path = depth_dir / "alignment.json"
    if not fits_path.exists():
        log("planar: no depth alignment; skipped")
        return {"frames": 0}

    # One mode per folder: files of the other mode (or other settings) are removed.
    mode = "world" if world else "frame"
    key = {"mode": mode, "threshold": threshold}
    if world:
        key["settings"] = settings.__dict__
    if summary_path.exists():
        previous = json.loads(summary_path.read_text())
        previous_key = {"mode": previous.get("mode", "frame"), "threshold": previous["threshold"]}
        if world and "settings" in previous:
            previous_key["settings"] = previous["settings"]
        if previous_key != key:
            log(f"planar: {output} holds {previous_key['mode']}-mode targets; rewriting")
            shutil.rmtree(output)
    stems = {i: solution.image_paths[i].stem for i in train}
    fits = json.loads(fits_path.read_text())
    todo = [
        i
        for i in sorted(train)
        if stems[i] in fits
        and (depth_dir / f"{stems[i]}.npy").exists()
        and not (output / f"{stems[i]}.npz").exists()
    ]
    if not todo and summary_path.exists():
        return json.loads(summary_path.read_text())

    shapes = {}
    for i in sorted(train) if world else todo:
        path = depth_dir / f"{stems[i]}.npy"
        if path.exists():
            shapes[stems[i]] = np.load(path, mmap_mode="r").shape
    segment_planar_labels(solution.image_paths, shapes, labels_dir, device, log)
    output.mkdir(parents=True, exist_ok=True)
    if world:
        summary = _write_world(
            solution, train, depth_dir, labels_dir, output, settings, log, threshold
        )
    else:
        summary = _write_frames(
            solution, todo, depth_dir, labels_dir, output, threshold, min_share, min_inlier_share
        )
    summary.update(key)
    write_text_atomic(summary_path, json.dumps(summary, indent=1) + "\n")
    log(f"planar: {json.dumps({k: v for k, v in summary.items() if k != 'settings'})}")
    return summary


def _save_target(path: Path, **arrays) -> None:
    write_atomic(path, lambda stream: np.savez_compressed(stream, **arrays))


def _write_frames(solution, todo, depth_dir, labels_dir, output, threshold, min_share, min_inlier):
    fits = json.loads((depth_dir / "alignment.json").read_text())
    scales_path = depth_dir / "metric" / "scale.json"
    scales = json.loads(scales_path.read_text()) if scales_path.exists() else {}
    rng = np.random.default_rng(0)
    for index in todo:
        stem = solution.image_paths[index].stem
        depths = frame_depths(depth_dir, stem, fits, scales)
        labels = read_labels(labels_dir, stem)
        if depths is None or labels is None:
            continue
        stereo, mono = depths
        depth = mono if stereo is None else np.where(stereo > 0, stereo, mono)
        rows, columns = depth.shape
        rays = pixel_rays(solution.cameras[index].resized(columns, rows).intrinsics, rows, columns)
        inverse, planar = frame_plane_target(
            depth,
            labels,
            rays,
            rng,
            threshold=threshold,
            min_share=min_share,
            min_inlier_share=min_inlier,
        )
        _save_target(output / f"{stem}.npz", inverse=inverse.astype(np.float16), planar=planar)
    shares = []
    for path in output.glob("*.npz"):
        with np.load(path) as planes:
            shares.append(float(planes["planar"].mean()))
    return {"frames": len(shares), "planar_share_mean": float(np.mean(shares)) if shares else 0.0}


def _write_world(solution, train, depth_dir, labels_dir, output, settings, log, threshold):
    planes, up, counts, hypotheses, usable = world_planes(
        solution, train, depth_dir, labels_dir, settings, log, threshold
    )
    extents = [Extent(p, up, settings) for p in planes]
    shares, refused, labelled = [], 0, 0
    for index, inverse, planar, plane, refuse, labels in world_targets(
        solution, planes, extents, hypotheses, usable, depth_dir, labels_dir, settings
    ):
        stem = solution.image_paths[index].stem
        _save_target(output / f"{stem}.npz", inverse=inverse, planar=planar, plane=plane)
        shares.append(float(planar.mean()))
        refused += int(refuse.sum())
        labelled += int((labels > 0).sum())
    document = planes_document(planes, extents, up, counts, settings)
    write_text_atomic(output / "planes.json", json.dumps(document, indent=1) + "\n")
    return {
        "frames": len(shares),
        "planar_share_mean": float(np.mean(shares)) if shares else 0.0,
        "planes": {kind: sum(p.kind == k + 1 for p in planes) for k, kind in enumerate(PLANAR)},
        "hypotheses": len(hypotheses),
        "refused_share": refused / max(labelled, 1),
        "rules": counts,
    }
