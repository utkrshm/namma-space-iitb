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


def frame_inputs(depth_dir, stem: str, image_path, fits: dict, scales: dict, fused: bool):
    """World-mode depth evidence of one frame on the depth grid: ``(stereo, mono,
    textureless)``, or None. ``stereo``: z-depth backed by stereo (0 elsewhere; the
    strict test), ``mono``: z-depth from monocular depth alone (0 elsewhere),
    ``textureless``: [0, 1] per pixel (1 = blank), or None.

    With ``fused``, both come from `spacegen.depth_fusion.fused_prior` (stereo-backed:
    its sliding-window and raw-stereo pixels; the texture gate recovered from its
    confidence, 0.2 + 0.8 · textureless on monocular pixels); otherwise from
    `frame_depths` (stereo where measured, the fitted monocular depth elsewhere)."""
    if fused:
        from .depth_fusion import GLOBAL_FIT, METRIC_NEAR, STEREO_DETAIL, STEREO_FIT, fused_prior

        image = image_path if image_path is not None and Path(image_path).exists() else None
        result = fused_prior(depth_dir, stem, image)
        if result is not None:
            backed = np.isin(result.source_map, (STEREO_FIT, STEREO_DETAIL))
            alone = np.isin(result.source_map, (GLOBAL_FIT, METRIC_NEAR))
            stereo = np.where(backed, result.depth, 0).astype(np.float32)
            mono = np.where(alone, result.depth, 0).astype(np.float32)
            textureless = np.clip((result.confidence - 0.2) / 0.8, 0, 1).astype(np.float32)
            return stereo, mono, np.where(alone, textureless, 0)
    depths = frame_depths(depth_dir, stem, fits, scales)
    if depths is None:
        return None
    stereo, mono = depths
    if stereo is not None:
        mono = np.where(stereo > 0, 0, mono)
    return stereo, mono, None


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


def _box(evidence: Evidence) -> tuple:
    """``(low, high, scale)``: bounding box of 5–95 % of the points (world) and their
    median distance from the camera."""
    low, high = np.percentile(evidence.points, [5, 95], axis=0)
    return low, high, float(np.median(evidence.scale))


@dataclass
class WorldSettings:
    """Thresholds of the world-plane fit. Angles in degrees; ``*_noise`` and ``*_rel``
    are fractions of the distance from the camera; ``margin`` is a fraction of the
    median distance."""

    angle_deg: float = 8.0  # wall hypotheses within this of a direction take it
    anchor_points: int = 30  # stereo + SfM points that make a hypothesis an anchor
    trusted_noise: float = 0.015  # offset uncertainty of an anchored hypothesis
    mono_noise: float = 0.03  # ... of a monocular-only one (its frame's scale error)
    trusted_floor: float = 0.0075  # a group's uncertainty never drops below this
    mono_floor: float = 0.02  # ... nor below this without an anchor (shared mono bias)
    merge_sigmas: float = 2.5  # one surface: offsets within this many uncertainties
    attach_rel: float = 0.12  # a weakly supported wall joins an overlapping strong one
    attach_share: float = 0.2  # ... this close, when it has under this share of its support
    margin: float = 0.15  # one surface: extents this close along the wall
    min_frames: int = 3  # planes seen in fewer frames are dropped
    mono_weight: float = 0.05  # monocular evidence when stereo and SfM suffice
    snap_deg: float = 5.0  # Manhattan: walls within this of the dominant axes
    snap_tolerance: float = 0.1  # a regularity is kept when the robust residual grows
    snap_floor: float = 0.001  # by less than this share plus this (relative to depth)
    manhattan_share: float = 0.5  # anchored wall support near the axes needed for Manhattan
    axis_deg: float = 15.0  # in a Manhattan room, walls within this of an axis take it
    kind_deg: float = 20.0  # hypotheses must face as their label says within this
    window: int = 30  # a frame's candidate planes: those seen within this many frames
    fused: bool = True  # evidence from `spacegen.depth_fusion` (else stereo / mono files)
    erode: int = 1  # label border (pixels) without a target: segmentation is unsure there
    fill: int = 4  # pixels without depth take the plane this close to agreeing ones
    # A pixel's stereo-backed depth must lie this close to its plane (vyas: 3 % → 63 %,
    # 5 % → 74 % of labelled pixels; relief nearer than 5 % of the distance, about 12 cm
    # at 2.5 m, is flattened)
    stereo_rel: float = 0.05
    mono_rel: float = 0.03  # ... or its monocular depth, rescaled per frame and plane,
    mono_blank_rel: float = 0.05  # ... this plus this × its textureless weight
    # A frame's depth is off by a few % as a whole (MVSAnywhere too: median 2.8 %, p90
    # 9.7 % against the world planes on room_m); agreement is tested after one rescale
    # per frame ("frame") or per frame and plane ("plane"), at most mono_scale_rel.
    rescale: str = "frame"
    prefer_rel: float = 0.03  # agreement a pixel gives up for the best-supported plane
    mono_scale_rel: float = 0.15  # larger per-frame rescaling: the plane is not in view
    # Keep stereo this close to the plane as the target (0: off). Off by default: kept
    # stereo values carry stereo noise into the normal target (new_home_r2: p90 16°
    # against 0.02° without; cross-frame p90 0.45 % against 0.27 %).
    keep_stereo: float = 0.0


def hypothesis_up(hypotheses: list[FramePlane], fallback: np.ndarray) -> np.ndarray:
    """Up from the frames' floor and (negated) ceiling hypotheses, by voting (used only
    without a scene frame): each one's normal is a candidate, and the candidate with
    most support within 15° wins (weights: stereo and SfM points plus one). Then the
    weighted mean within 15° of it, and within 10° of that. ``fallback`` when there are
    no floor or ceiling hypotheses."""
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
    kept = []
    for h in hypotheses:
        along = h.normal @ up
        if h.kind == 1:
            ok = abs(along) < np.sin(np.radians(settings.kind_deg))
        else:
            ok = (along if h.kind == 2 else -along) > np.cos(np.radians(settings.kind_deg))
        if ok:
            kept.append(h)
    return kept


def _allowed(free_score: float, settings: WorldSettings) -> float:
    return free_score * (1 + settings.snap_tolerance) + settings.snap_floor


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def horizontal_basis(up: np.ndarray):
    """Two horizontal unit axes ``(across, along)`` with ``across × along = up``."""
    across = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    across /= np.linalg.norm(across)
    return across, np.cross(up, across)


@dataclass
class _Item:
    """A group of hypotheses of one direction: ``rho`` = normal · x on the plane,
    ``sigma`` its uncertainty, ``low``/``high`` its extent along the wall (world units),
    ``scale`` its median distance from the camera, ``anchored`` whether a member has
    stereo or SfM support."""

    members: list[int]
    rho: float
    sigma: float
    low: float
    high: float
    scale: float
    anchored: bool


def _item(index: int, h: FramePlane, normal, along_axis, settings) -> _Item:
    evidence = h.evidence
    trusted = evidence.source != MONO
    anchored = int(trusted.sum()) >= settings.anchor_points
    chosen = evidence.take(trusted) if anchored else evidence
    weights = 1 / np.maximum(chosen.scale, 1e-6) ** 2
    rho = _weighted_median(chosen.points @ normal, weights)
    scale = float(np.median(chosen.scale))
    noise = settings.trusted_noise if anchored else settings.mono_noise
    low, high = (0.0, 0.0)  # floors and ceilings: no extent test
    if along_axis is not None:
        low, high = np.percentile(evidence.points @ along_axis, [5, 95])
    return _Item([index], rho, noise * scale, float(low), float(high), scale, anchored)


def cluster_offsets(items: list[_Item], settings: WorldSettings) -> list[_Item]:
    """Agglomerative clustering of parallel hypotheses by offset: the pair with the
    smallest offset gap in units of their combined uncertainty merges first, while that
    gap is below ``merge_sigmas`` and their extents along the wall touch. A merged
    group's offset is the inverse-variance mean; its uncertainty shrinks with members but
    not below ``trusted_floor`` (``mono_floor`` without an anchor: frames share part of
    the monocular bias)."""
    items = list(items)
    while len(items) > 1:
        rho = np.array([i.rho for i in items])
        sigma = np.array([i.sigma for i in items])
        low = np.array([i.low for i in items])
        high = np.array([i.high for i in items])
        scale = np.array([i.scale for i in items])
        pad = settings.margin * np.maximum(scale[:, None], scale[None])
        touch = (low[:, None] - pad <= high[None]) & (low[None] - pad <= high[:, None])
        gap = np.abs(rho[:, None] - rho[None]) / np.hypot(sigma[:, None], sigma[None])
        gap[~touch] = np.inf
        np.fill_diagonal(gap, np.inf)
        a, b = np.unravel_index(np.argmin(gap), gap.shape)
        if gap[a, b] > settings.merge_sigmas:
            break
        first, second = items[a], items[b]
        wa, wb = first.sigma**-2, second.sigma**-2
        anchored = first.anchored or second.anchored
        scale_ab = (first.scale * wa + second.scale * wb) / (wa + wb)
        floor = (settings.trusted_floor if anchored else settings.mono_floor) * scale_ab
        merged = _Item(
            first.members + second.members,
            (first.rho * wa + second.rho * wb) / (wa + wb),
            max((wa + wb) ** -0.5, floor),
            min(first.low, second.low),
            max(first.high, second.high),
            scale_ab,
            anchored,
        )
        items = [i for k, i in enumerate(items) if k not in (a, b)] + [merged]
    return items


def wall_directions(walls: list[FramePlane], up: np.ndarray, settings: WorldSettings):
    """A horizontal direction (angle in `horizontal_basis`) per wall hypothesis, and how
    many walls the Manhattan rule was tried on. The dominant direction comes from the
    anchored walls (all walls when fewer than three are anchored); when
    ``manhattan_share`` of their support lies within ``snap_deg`` of its four axes, every
    wall within ``axis_deg`` of an axis takes that axis (monocular wall directions scatter
    by 10–15°; each wall group is gated against its own direction afterwards). The other
    walls are grouped by angle (within ``angle_deg``, strongest first) and take their
    group's mean."""
    across, along = horizontal_basis(up)
    angles = np.array([np.arctan2(h.normal @ along, h.normal @ across) for h in walls])
    trusted = np.array([int((h.evidence.source != MONO).sum()) for h in walls], float)
    anchored = trusted >= settings.anchor_points
    # Square roots: one wall with dense stereo must not outvote all the others.
    weights = (
        np.where(anchored, np.sqrt(trusted), 0.0) if anchored.sum() >= 3 else np.ones(len(walls))
    )
    direction = np.full(len(walls), np.nan)
    axes_tried = np.zeros(len(walls), bool)
    if len(walls) == 0:
        return direction, axes_tried
    # Dominant direction by voting: each wall's angle (modulo 90°) is a candidate; the
    # one with most support within snap_deg wins, then the mean of that support.
    folded = np.exp(4j * angles)
    near = np.abs(np.angle(folded[:, None] / folded[None])) / 4 < np.radians(settings.snap_deg)
    best = int(np.argmax(near.astype(float) @ weights))
    chosen = near[best]
    dominant = np.angle((weights[chosen] * folded[chosen]).sum()) / 4
    off = np.abs((angles - dominant + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    if weights[chosen].sum() >= settings.manhattan_share * weights.sum():
        axis = dominant + np.round((angles - dominant) / (np.pi / 2)) * np.pi / 2
        axes_tried = off < np.radians(settings.axis_deg)
        direction[axes_tried] = axis[axes_tried]

    # The rest: greedy grouping by angle, strongest first.
    order = np.argsort(-(trusted + 1e-3 * np.arange(len(walls))[::-1]))
    groups: list[list[int]] = []
    for k in order:
        if axes_tried[k]:
            continue
        for group in groups:
            if abs(np.angle(np.exp(1j * (angles[k] - angles[group[0]])))) < np.radians(
                settings.angle_deg
            ):
                group.append(k)
                break
        else:
            groups.append([k])
    for group in groups:
        w = trusted[group] + 1
        direction[group] = np.angle((w * np.exp(1j * angles[group])).sum())
    return direction, axes_tried


def _plane_from(members, hypotheses, kind, normal, settings) -> WorldPlane:
    evidence = Evidence.join([hypotheses[m].evidence for m in members]).unique()
    offset = robust_plane(evidence, normal, settings.mono_weight, normal=normal)[1]
    plane = WorldPlane(kind, normal, offset, list(members), evidence)
    plane.residual = plane_residual(evidence, normal, offset)
    plane.frames = len({hypotheses[m].frame for m in members})
    return plane


def _gate(plane: WorldPlane, free_normal: np.ndarray, settings, rule: str) -> bool:
    """Keep the regular normal when its robust residual is within the tolerance of the
    fit with ``free_normal``; otherwise switch to that. Returns whether it was kept."""
    free_offset = robust_plane(
        plane.evidence, free_normal, settings.mono_weight, normal=free_normal
    )[1]
    free = plane_residual(plane.evidence, free_normal, free_offset)
    plane.free_score = free["score"]
    if plane.residual["score"] <= _allowed(free["score"], settings):
        plane.rules.append(rule)
        return True
    plane.normal, plane.offset, plane.residual = free_normal, free_offset, free
    return False


def world_surfaces(
    hypotheses: list[FramePlane],
    up: np.ndarray,
    floor_height: float | None,
    settings: WorldSettings,
):
    """One plane per wall face, ceiling and floor level: ``(planes, counts)``.

    - Floor: the scene frame's floor (``up · x = floor_height``); floor hypotheses whose
      offset is within their uncertainty of it support it, the rest are dropped (counted;
      bed and table tops the segmenter called floor). Without ``floor_height``, the
      floor-hypothesis group with most support.
    - Ceilings: level, clustered by height (`cluster_offsets`), each gated against its
      free fit.
    - Walls: a direction each (`wall_directions`), vertical by construction, clustered by
      offset per direction and facing (the two faces of a wall face opposite ways),
      refitted with the normal held; the Manhattan direction is then gated against the
      group's own vertical direction, and vertical against the free fit.
    """
    counts = {
        rule: {"tried": 0, "fired": 0} for rule in ("one_floor", "level", "vertical", "manhattan")
    }
    planes: list[WorldPlane] = []

    # Floor and ceilings: offsets along up.
    for kind, normal in ((2, up), (3, -up)):
        members = [k for k, h in enumerate(hypotheses) if h.kind == kind]
        items = [_item(k, hypotheses[k], normal, None, settings) for k in members]
        if kind == 2 and floor_height is not None and items:
            on = [
                i
                for i in items
                if abs(i.rho - floor_height)
                <= settings.merge_sigmas * np.hypot(i.sigma, settings.trusted_floor * i.scale)
            ]
            counts["one_floor"] = {"tried": len(items), "fired": len(on)}
            if on:
                plane = _plane_from(
                    [m for i in on for m in i.members], hypotheses, 2, up.copy(), settings
                )
                plane.offset = -float(floor_height)
                plane.residual = plane_residual(plane.evidence, up, plane.offset)
                plane.rules.append("scene_floor")
                planes.append(plane)
            continue
        groups = cluster_offsets(items, settings)
        groups = [
            g
            for g in groups
            if len({hypotheses[m].frame for m in g.members}) >= settings.min_frames
        ]
        if kind == 2 and groups:
            groups = [max(groups, key=lambda g: g.sigma**-2)]
        for group in groups:
            plane = _plane_from(group.members, hypotheses, kind, normal.copy(), settings)
            counts["level"]["tried"] += 1
            free = robust_plane(plane.evidence, normal, settings.mono_weight)[0]
            counts["level"]["fired"] += _gate(plane, free, settings, "level")
            planes.append(plane)

    # Walls.
    walls = [k for k, h in enumerate(hypotheses) if h.kind == 1]
    direction, on_axis = wall_directions([hypotheses[k] for k in walls], up, settings)
    across, along = horizontal_basis(up)
    keys = np.round(np.degrees(direction), 3)
    grouped = []  # (plane, free normal, free vertical normal, on a Manhattan axis)
    for key in np.unique(keys):
        chosen = [walls[k] for k in np.flatnonzero(keys == key)]
        angle = np.radians(key)
        normal = np.cos(angle) * across + np.sin(angle) * along
        wall_axis = np.cross(up, normal)
        items = [_item(k, hypotheses[k], normal, wall_axis, settings) for k in chosen]
        snapped = bool(on_axis[np.flatnonzero(keys == key)[0]])
        for group in cluster_offsets(items, settings):
            if len({hypotheses[m].frame for m in group.members}) < settings.min_frames:
                continue
            plane = _plane_from(group.members, hypotheses, 1, normal.copy(), settings)
            free = robust_plane(plane.evidence, normal, settings.mono_weight)[0]
            vertical = free - (free @ up) * up
            grouped.append((plane, free, vertical / np.linalg.norm(vertical), snapped))

    # The Manhattan axes again, now from the groups' own fitted directions (weights:
    # stereo and SfM support), so that the axes are not tilted by single-frame fits.
    snapped_groups = [g for g in grouped if g[3]]
    if snapped_groups:
        angles = np.array([np.arctan2(v @ along, v @ across) for _, _, v, _ in snapped_groups])
        weights = np.array(
            [1 + int((p.evidence.source != MONO).sum()) for p, _, _, _ in snapped_groups], float
        )
        dominant = np.angle((np.sqrt(weights) * np.exp(4j * angles)).sum()) / 4
        for (plane, _, _, _), angle in zip(snapped_groups, angles, strict=True):
            axis = dominant + np.round((angle - dominant) / (np.pi / 2)) * np.pi / 2
            normal = np.cos(axis) * across + np.sin(axis) * along
            refit = _plane_from(plane.members, hypotheses, 1, normal, settings)
            plane.normal, plane.offset, plane.residual = normal, refit.offset, refit.residual
    for plane, free, vertical, snapped in grouped:
        if snapped:
            counts["manhattan"]["tried"] += 1
            counts["manhattan"]["fired"] += _gate(plane, vertical, settings, "manhattan")
        counts["vertical"]["tried"] += 1
        counts["vertical"]["fired"] += _gate(plane, free, settings, "vertical")
        planes.append(plane)

    counts["merge"] = merge_duplicates(planes, settings)
    for k, plane in enumerate(planes):
        plane.id = k
    return planes, counts


def merge_duplicates(planes: list[WorldPlane], settings: WorldSettings) -> dict:
    """Join planes of one kind that face the same way within ``snap_deg``, whose extents
    touch and whose offsets differ by less than ``merge_sigmas`` × ``mono_floor`` of the
    distance, when one plane through both (normal of the better-supported one, offset
    refitted) fits within the tolerance of the worse part alone: groups that a gate
    turned a little apart, or whose offsets just missed. Returns tried / fired counts."""
    counts = {"tried": 0, "fired": 0}
    for plane in planes:
        plane.box = _box(plane.evidence)
    refused: set = set()
    merged = True
    while merged:
        merged = False
        order = sorted(planes, key=lambda p: -int((p.evidence.source != MONO).sum()))
        for a, b in itertools.combinations(order, 2):
            if (id(a), id(b)) in refused or a.kind != b.kind:
                continue
            if a.normal @ b.normal < np.cos(np.radians(settings.snap_deg)):
                continue
            # A plane with under ``attach_share`` of the other's stereo and SfM points
            # attaches to it when they overlap within ``attach_rel`` (its offset is
            # mostly a monocular guess); two planes of similar support need
            # ``merge_sigmas`` × ``mono_floor`` and touching extents.
            support = sorted(int((p.evidence.source != MONO).sum()) for p in (a, b))
            attach = support[0] < settings.attach_share * support[1]
            pad = 0.0 if attach else settings.margin * max(a.box[2], b.box[2])
            if not (np.all(a.box[0] - pad <= b.box[1]) and np.all(b.box[0] - pad <= a.box[1])):
                continue
            scale = max(a.box[2], b.box[2])
            gap = abs(a.offset - b.offset + (b.normal - a.normal) @ b.evidence.points.mean(0))
            limit = settings.attach_rel if attach else settings.merge_sigmas * settings.mono_floor
            if gap > limit * scale:
                continue
            counts["tried"] += 1
            joined = Evidence.join([a.evidence, b.evidence])
            offset = robust_plane(joined, a.normal, settings.mono_weight, normal=a.normal)[1]
            residual = plane_residual(joined, a.normal, offset)
            if residual["score"] > _allowed(
                max(a.residual["score"], b.residual["score"]), settings
            ):
                refused.add((id(a), id(b)))
                continue
            counts["fired"] += 1
            a.offset, a.evidence, a.residual = offset, joined, residual
            a.members = a.members + b.members
            a.frames += b.frames
            a.box = _box(joined)
            a.rules = sorted(set(a.rules) | {"merge"})
            planes.remove(b)
            merged = True
            break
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
    """Where a plane was observed: the cells of its in-plane grid that hold evidence
    within 3 % of it, closed over gaps of ``margin`` / 2 × the median distance from the
    camera (sparse sampling) and grown by a tenth of that, for fast lookups. A wall
    therefore ends where its evidence ends instead of running on to the convex hull."""

    def __init__(self, plane: WorldPlane, up: np.ndarray, settings: WorldSettings, cells=192):
        from scipy.spatial import ConvexHull

        self.u, self.v = plane_basis(plane, up)
        evidence = plane.evidence
        near = np.abs(evidence.points @ plane.normal + plane.offset) / evidence.scale
        points = evidence.points[near < 0.03]
        if len(points) < 3:
            points = evidence.points
        coordinates = np.stack((points @ self.u, points @ self.v), 1)
        self.origin = -plane.offset * plane.normal
        scale = float(np.median(evidence.scale))
        low, high = np.percentile(coordinates, [1, 99], axis=0)
        keep = np.all((coordinates >= low) & (coordinates <= high), axis=1)
        coordinates = coordinates[keep] if keep.sum() >= 3 else coordinates
        self.coordinates = coordinates
        pad = 0.1 * settings.margin * scale
        self.low = coordinates.min(0) - pad
        self.cell = max(float((coordinates.max(0) + pad - self.low).max()) / cells, 1e-6)
        size = np.ceil((coordinates.max(0) + pad - self.low) / self.cell).astype(int) + 1
        mask = np.zeros((size[1], size[0]), np.uint8)
        index = np.floor((coordinates - self.low) / self.cell).astype(int)
        mask[index[:, 1], index[:, 0]] = 1
        gap = max(1, round(settings.margin / 2 * scale / self.cell))
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1,) * 2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, disc)
        grow = max(1, round(pad / self.cell))
        self.mask = cv2.dilate(
            mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)
        )
        try:
            self.hull = coordinates[ConvexHull(coordinates).vertices]
        except Exception:  # degenerate (collinear) evidence
            self.hull = coordinates[[0, -1]]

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
        """The convex hull of the evidence as world points [K,3] (on the plane)."""
        return self.origin + self.hull[:, :1] * self.u + self.hull[:, 1:] * self.v

    def share(self) -> float:
        """Share of the polygon's area that holds evidence (1: no gaps)."""
        filled = cv2.erode(self.mask, np.ones((3, 3), np.uint8)).sum() * self.cell**2
        from scipy.spatial import ConvexHull

        try:
            return float(min(1.0, filled / ConvexHull(self.coordinates).volume))
        except Exception:
            return 1.0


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
    textureless=None,
):
    """Plane target of one frame: ``(inverse float32, planar bool, plane int16, refused
    bool)``. Each wall, floor or ceiling pixel (labels eroded by ``erode`` pixels) takes
    the candidate plane of its kind that it lies on (inside the plane's extent) and that
    its own depth agrees with best, after the depth is rescaled once per frame
    (``rescale``; a frame's depth is off by a few % as a whole):

    - stereo-backed depth (``stereo`` > 0) within ``stereo_rel``: real relief (a door
      frame, furniture in front of a wall) keeps its own depth;
    - monocular-only depth (``mono`` > 0) within ``mono_rel`` + ``mono_blank_rel`` ×
      ``textureless``: on a blank wall the plane is the better estimate;
    - no depth at all: next to (``fill`` pixels) agreeing pixels of the same plane.

    ``refused`` marks pixels that some candidate covered but none agreed with."""
    rows, columns = labels.shape
    rotation, translation = world_to_camera[:3, :3], world_to_camera[:3, 3]
    has_stereo = np.zeros((rows, columns), bool) if stereo is None else stereo > 0
    blank = np.zeros((rows, columns), np.float32) if textureless is None else textureless
    mono_limit = settings.mono_rel + settings.mono_blank_rel * blank
    size = 2 * settings.erode + 1
    eroded = {
        code: cv2.erode((labels == code).astype(np.uint8), np.ones((size, size), np.uint8)).astype(
            bool
        )
        for code in range(1, len(PLANAR) + 1)
    }
    any_planar = eroded[1] | eroded[2] | eroded[3]
    fill_kernel = np.ones((2 * settings.fill + 1,) * 2, np.uint8)
    camera_to_world = np.linalg.inv(world_to_camera)
    best = np.full((rows, columns), np.inf, np.float32)
    inverse = np.zeros((rows, columns), np.float32)
    plane_id = np.full((rows, columns), -1, np.int16)
    covered = np.zeros((rows, columns), bool)
    depth = np.where(has_stereo, stereo if stereo is not None else 0, mono)
    has_depth = depth > 0
    strict_limit = np.where(has_stereo, settings.stereo_rel, mono_limit)

    # Pass 1: each candidate's target and region, and the depth's scale against it (the
    # median of plane depth / own depth).
    rendered = []
    for k in candidates:
        plane = planes[k]
        normal = rotation @ plane.normal
        offset = float(plane.offset - normal @ translation)
        target = plane_inverse_depth(rays, normal, offset).astype(np.float32)
        # Any wall, floor or ceiling pixel may take any plane: segmenters call a floor
        # seen from above "wall" (room_m: 36 frames). Another kind's plane must pass the
        # strict test.
        region = any_planar & (target > 0)
        if not region.any():
            continue
        z = np.where(region, 1 / np.maximum(target, 1e-9), 0)
        world = (rays * z[..., None]) @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
        region &= extents[k].contains(world)
        if not region.any():
            continue
        same_kind = eroded[plane.kind]
        covered |= region & same_kind
        measured = region & has_depth
        own = measured & same_kind  # the scale is judged on the plane's own kind
        ratio = 1 / (target[own] * depth[own]) if own.any() else np.ones(1)
        rendered.append(
            (plane, target, region, measured, same_kind, float(np.median(ratio)), own.sum())
        )

    # The frame's depth scale against the world: one robust value for all planes, so a
    # surface off by its own amount (furniture called wall) still disagrees.
    scales = np.array([r[5] for r in rendered if abs(r[5] - 1) < settings.mono_scale_rel])
    weights = np.array([r[6] for r in rendered if abs(r[5] - 1) < settings.mono_scale_rel], float)
    frame_scale = _weighted_median(scales, weights + 1e-9) if len(scales) else 1.0

    # Pass 2: agreement after rescaling. Among the planes a pixel agrees with, the better
    # supported one is preferred (up to ``prefer_rel`` of extra disagreement), so that
    # all frames pick the same of two nearly coincident planes.
    support = {id(r[0]): np.log1p(int((r[0].evidence.source != MONO).sum())) for r in rendered}
    strongest = max(support.values(), default=1.0) or 1.0
    for plane, target, region, measured, same_kind, plane_scale, own in rendered:
        penalty = settings.prefer_rel * (1 - support[id(plane)] / strongest)
        scale = plane_scale if settings.rescale == "plane" else frame_scale
        if own and abs(plane_scale - 1) >= settings.mono_scale_rel:
            continue
        error = np.full((rows, columns), np.inf, np.float32)
        ratio = 1 / (target[measured] * depth[measured])
        relative = np.abs(ratio / scale - 1)
        limit = np.where(same_kind[measured], strict_limit[measured], settings.stereo_rel)
        error[measured] = np.where(relative < limit, relative, np.inf)
        agreeing = np.isfinite(error)
        empty = region & same_kind & ~has_depth
        if empty.any() and agreeing.any():
            near = cv2.dilate(agreeing.astype(np.uint8), fill_kernel).astype(bool)
            error[empty & near] = settings.stereo_rel
        better = error + penalty < best
        best[better] = error[better] + penalty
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
    frame=None,
):
    """Fit the world planes of a capture: ``(planes, up, counts, hypotheses, usable)``.
    ``frame`` (`spacegen.scene_frame.SceneFrame`) gives up and the floor; without it, up
    is voted from the floor and ceiling hypotheses."""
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
        inputs = frame_inputs(
            depth_dir, stems[index], solution.image_paths[index], fits, scales, settings.fused
        )
        if inputs is None:
            continue
        stereo, mono, _ = inputs
        labels = read_labels(labels_dir, stems[index])
        rows, columns = labels.shape
        camera = solution.cameras[index].resized(columns, rows)
        rays = pixel_rays(camera.intrinsics, rows, columns)
        for code, normal, offset, evidence in frame_evidence(
            stereo, mono, labels, rays, camera.camera_to_world, rng, sfm[index], threshold=threshold
        ):
            hypotheses.append(FramePlane(code, index, position, normal, offset, evidence))
    log(f"planar: {len(hypotheses)} plane hypotheses in {len(usable)} frames")

    if frame is not None:
        up, floor_height = frame.up, float(frame.up @ frame.origin)
    else:
        camera_up = -np.mean([solution.cameras[i].camera_to_world[:3, 1] for i in usable], 0)
        up, floor_height = hypothesis_up(hypotheses, camera_up), None
    hypotheses = plausible(hypotheses, up, settings)
    log(f"planar: {len(hypotheses)} hypotheses facing as labelled")
    planes, counts = world_surfaces(hypotheses, up, floor_height, settings)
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
        inputs = frame_inputs(
            depth_dir, stem, solution.image_paths[index], fits, scales, settings.fused
        )
        if inputs is None:
            continue
        stereo, mono, textureless = inputs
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
                textureless,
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
    frame=None,
) -> dict:
    """Write ``planar/`` (see the module docstring); ``output`` and ``labels_dir``
    default to ``<depth_dir>/planar`` and ``<depth_dir>/planar_labels``. In frame mode,
    frames that already have their file are kept, so re-sliced extra frames added later
    get theirs; world mode refits all frames whenever one is missing. ``frame``
    (`spacegen.scene_frame.SceneFrame`) gives world mode its up and floor."""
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
        if frame is not None:
            key["frame"] = {
                "up": np.round(frame.up, 5).tolist(),
                "floor": round(float(frame.up @ frame.origin), 5),
            }
    if summary_path.exists():
        previous = json.loads(summary_path.read_text())
        previous_key = {"mode": previous.get("mode", "frame"), "threshold": previous["threshold"]}
        if world and "settings" in previous:
            previous_key["settings"] = previous["settings"]
        if world and "frame" in previous:
            previous_key["frame"] = previous["frame"]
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
            solution, train, depth_dir, labels_dir, output, settings, log, threshold, frame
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


def _write_world(solution, train, depth_dir, labels_dir, output, settings, log, threshold, frame):
    planes, up, counts, hypotheses, usable = world_planes(
        solution, train, depth_dir, labels_dir, settings, log, threshold, frame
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
