"""Navigation map: a walkable-area grid and a route planner from posed depth maps.

Inputs: undistorted cameras with poses (`sfm.load_solution`), a scene frame
(`scene_frame.SceneFrame`: floor, up, camera height), one z-depth map per frame in world
units (`load_depth`) and, optionally, opening planes from ``reflectors.json``.

**Floor frame.** x, y in metres on the floor, z up in metres, floor z = 0, right-handed
(looking down from +z, x points right and y up). ``metres_per_unit`` converts world (SfM)
units to metres: the frame's own ``metres_per_unit`` when it has one, else 1.5 m divided
by the camera height in world units. ``floor = (world - origin) @ rotation.T * mpu`` and
``world = floor / mpu @ rotation + origin``.

**3D evidence.** Every frame casts rays (about 56 × 100 pixels). Each ray marks the voxels
(5 cm) it crosses as seen-free and the voxel at its depth as a hit; both are counted once
per frame. A voxel is occupied when it has at least ``min_hits`` hits and
``hits >= occupied_ratio * free``, so a flying pixel at a depth edge is outvoted by the
rays that cross it. Pixels beyond ``max_range``, below ``min_confidence`` and on depth
edges are skipped. Voxels within 10 cm of the floor are never carved (glossy floors give
depth below the floor, whose rays would otherwise delete the floor). Planes of kind
mirror/glass are solid: rays stop where they cross the plane inside its bounds, so nothing
behind is seen. Planes of kind "doorway" stay free: the cells under them are protected.

**2D grid** (5 cm cells; arrays are ``[row, col] = [iy, ix]``, row-major, **y up**: row 0
has the smallest y; the centre of cell (iy, ix) is ``origin_xy + (ix + .5, iy + .5) * cell``).
Layers, all uint8 0/1 unless noted:

- ``floor_seen``: a surface observed within 10 cm of z = 0; gaps under
  ``floor_close_radius`` between floor hits are closed where rays crossed the air above.
  Enclosed holes of at most
  ``max_hole_m2`` that contain no obstacle are closed (plain tiles without depth); holes
  that touch the border or an obstacle (the floor behind a box) stay open.
- ``obstacle``: at least ``min_obstacle_voxels`` occupied voxels between 0.10 and 1.80 m.
- ``unknown``: no ray ever touched the cell column and no camera passed.
- ``camera_path``: cells within ``path_radius`` of the filmed camera positions (consecutive
  positions less than 1 m apart are joined). Always free; obstacle and inflation never
  close them.
- ``walkable``: floor seen (or camera path), no obstacle after inflation by
  ``agent_radius``, in a 4-connected component that the camera path touches.
- ``other_walkable``: walkable cells of components the camera path does not touch.
- ``clearance`` (uint8, cells, capped at 255): distance to the nearest non-walkable cell.

Planner: `route` runs A* (8-connected, no corner cutting, cost = length × (1 + weight ×
clearance penalty)) and smooths by line of sight on the same grid. The same planner is to
be ported to JavaScript from ``grid.json`` + ``grid_codes.png``.

Output ``<out>/nav/``: ``grid.npz`` (layers), ``grid.json`` (origin, cell size, shape,
axes, transform, legend, parameters, statistics, components), ``grid.png`` (picture; north
up, ``scale`` pixels per cell), ``grid_codes.png`` (one byte per cell, same size as the
grid, row 0 of the image = last array row; codes in the legend) and ``routes_demo.json``.
"""

from __future__ import annotations

import heapq
import itertools
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from .config import NavmapConfig
from .contracts import Camera, write_text_atomic

# Codes of grid_codes.png.
CODES = {
    "unknown": 0,
    "floor_not_walkable": 1,
    "walkable": 2,
    "obstacle": 3,
    "other_walkable": 4,
    "camera_path": 5,
}
FLOOR_BAND = 0.10  # metres around z = 0 that count as floor
Z_MARGIN = 0.15  # the voxel grid starts this far below the floor
# Kinds of `reflectors.read_reflectors`: mirror and glass are solid, a doorway stays free,
# "unknown" follows the depth.
SOLID_KINDS = ("mirror", "glass")

NavConfig = NavmapConfig


def metres_per_unit(frame) -> float:
    """Metres per world unit: the frame's own value, else a 1.5 m camera height."""
    own = getattr(frame, "metres_per_unit", None)
    return float(own) if own else 1.5 / float(frame.camera_height)


# --------------------------------------------------------------------------- depth input


def load_depth(
    depth_dir, stem: str, image=None, prefer_fused: bool = False
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """``(z_depth, confidence)`` of one frame on the depth grid, world units, or None.

    Zero depth means none. ``confidence`` is a [0, 1] map of the same shape, or None.
    Sources, in order:

    1. ``depth_fusion.fused_prior`` (depth and confidence) when ``prefer_fused``; it
       costs about 0.4 s a frame.
    2. ``depth/mvsa/<stem>.npy`` (MVSAnywhere; confidence from ``depth/confidence/<stem>.npy``
       when present, else None).
    3. ``depth_fusion.fused_prior`` again (own stereo over fitted monocular depth, with
       confidence); ``image`` (path or RGB array) switches on its texture gate.
    4. What `reflectors._frame_depth` assembles, no confidence.
    """
    depth_dir = Path(depth_dir)
    from .depth_fusion import fused_prior

    def fused():
        try:
            found = fused_prior(depth_dir, stem, image)
        except (OSError, ValueError, KeyError):
            return None
        return None if found is None else (found.depth, found.confidence)

    out = fused() if prefer_fused else None
    depth = conf = None
    if out is not None:
        depth, conf = out
    elif (depth_dir / "mvsa" / f"{stem}.npy").exists():
        depth = np.load(depth_dir / "mvsa" / f"{stem}.npy")
        conf_path = depth_dir / "confidence" / f"{stem}.npy"
        conf = np.load(conf_path) if conf_path.exists() else None
    else:
        out = fused()
        if out is not None:
            depth, conf = out
        else:
            fits_path = depth_dir / "alignment.json"
            if fits_path.exists():
                from .reflectors import _frame_depth

                depth = _frame_depth(depth_dir, stem, json.loads(fits_path.read_text()))
    if depth is None:
        return None
    depth = np.nan_to_num(np.asarray(depth, dtype=np.float32), nan=0.0, posinf=0.0)
    if conf is not None:
        conf = np.asarray(conf, dtype=np.float32)
        if conf.shape != depth.shape:
            conf = None
    return depth, conf


def load_openings(depth_dir) -> list[dict]:
    """Opening planes of ``<depth_dir>/reflectors.json`` except the floor: dicts with
    ``plane`` (n, d; ``n · x + d = 0`` in world units), ``kind``, ``axes``, ``bounds``."""
    path = Path(depth_dir) / "reflectors.json"
    if not path.exists():
        return []
    from .reflectors import read_reflectors

    value = read_reflectors(json.loads(path.read_text()))
    out = []
    for i, kind in enumerate(value.get("kinds", [])):
        if kind == "floor":
            continue
        out.append(
            {
                "plane": value["planes"][i],
                "kind": kind,
                "axes": value["axes"][i],
                "bounds": value["bounds"][i],
            }
        )
    return out


# ------------------------------------------------------------------------------ the grid


@dataclass
class NavGrid:
    """Layers on a regular floor-frame grid (see the module docstring)."""

    layers: dict[str, np.ndarray]
    origin_xy: tuple[float, float]  # lower-left corner of cell (0, 0), metres
    cell: float
    rotation: np.ndarray  # world → aligned
    origin: np.ndarray  # world point of the floor-frame origin
    mpu: float
    camera_path_xy: np.ndarray  # [N, 2] metres, capture order
    params: dict
    stats: dict = field(default_factory=dict)
    components: list[dict] = field(default_factory=list)
    path_breaks: list[int] = field(default_factory=list)  # i: camera i → i+1 is a jump

    @property
    def shape(self) -> tuple[int, int]:
        return self.layers["walkable"].shape

    @property
    def walkable(self) -> np.ndarray:
        return self.layers["walkable"].astype(bool)

    def to_floor(self, world: np.ndarray) -> np.ndarray:
        return (np.asarray(world, float) - self.origin) @ self.rotation.T * self.mpu

    def to_world(self, floor: np.ndarray) -> np.ndarray:
        return np.asarray(floor, float) / self.mpu @ self.rotation + self.origin

    def cell_of(self, xy) -> tuple[int, int]:
        """``(iy, ix)`` of the cell holding the point (may lie outside the grid)."""
        return (
            math.floor((xy[1] - self.origin_xy[1]) / self.cell),
            math.floor((xy[0] - self.origin_xy[0]) / self.cell),
        )

    def centre_of(self, iy: int, ix: int) -> tuple[float, float]:
        return (
            self.origin_xy[0] + (ix + 0.5) * self.cell,
            self.origin_xy[1] + (iy + 0.5) * self.cell,
        )


def _voxel_grid_size(cams_xy: np.ndarray, cfg: NavConfig, cap: int = 60_000_000):
    """Lower-left corner and shape (nx, ny, nz) of the voxel grid around the camera path."""
    nz = math.ceil((cfg.obstacle_high + Z_MARGIN) / cfg.voxel)
    pad = cfg.max_range
    while True:
        low = cams_xy.min(0) - pad
        high = cams_xy.max(0) + pad
        nx, ny = np.ceil((high - low) / cfg.voxel).astype(int)
        if nx * ny * nz <= cap or pad < 1.0:
            return low, (int(nx), int(ny), nz)
        pad *= 0.8


def _edge_mask(depth: np.ndarray, rel: float = 0.08) -> np.ndarray:
    """Pixels whose 3×3 neighbourhood spans more than ``rel`` of the depth (flying pixels)."""
    valid = depth > 0
    near = np.where(valid, depth, np.inf)
    far = np.where(valid, depth, 0.0)
    kernel = np.ones((3, 3), np.uint8)
    low = cv2.erode(near.astype(np.float32), kernel)
    high = cv2.dilate(far.astype(np.float32), kernel)
    with np.errstate(invalid="ignore"):
        return valid & ((high - low) > rel * depth) | ~np.isfinite(low)


def _plane_hits(
    centre: np.ndarray, rays: np.ndarray, planes: list[dict]
) -> tuple[np.ndarray, np.ndarray]:
    """z-depth where each ray crosses the nearest solid plane inside its bounds (inf if none)
    and whether a doorway lies on the way. ``rays`` are [R, 3] world directions of z = 1."""
    best = np.full(len(rays), np.inf)
    for plane in planes:
        if plane["kind"] not in SOLID_KINDS:
            continue
        n = np.asarray(plane["plane"][:3], float)
        d = float(plane["plane"][3])
        along = rays @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -(centre @ n + d) / along
        ok = np.isfinite(t) & (t > 0)
        point = centre + rays * np.where(ok, t, 0.0)[:, None]
        u = point @ np.asarray(plane["axes"][0], float)
        v = point @ np.asarray(plane["axes"][1], float)
        b = plane["bounds"]
        inside = ok & (u >= b[0]) & (u <= b[1]) & (v >= b[2]) & (v <= b[3])
        best = np.where(inside & (t < best), t, best)
    return best


def _integrate(cameras, depth_of, frame, openings, cfg: NavConfig, indices, log=print):
    """Ray-cast every chosen frame into per-voxel hit and free counts.
    Returns (hits, free, low_xy) with arrays [nx, ny, nz] int16."""
    mpu = metres_per_unit(frame)
    rot = np.asarray(frame.rotation, float)
    org = np.asarray(frame.origin, float)
    centres_f = np.array([((cameras[i].centre - org) @ rot.T) * mpu for i in indices])
    low, (nx, ny, nz) = _voxel_grid_size(centres_f[:, :2], cfg)
    vs = cfg.voxel
    hits = np.zeros((nx, ny, nz), np.int16)
    free = np.zeros((nx, ny, nz), np.int16)
    hits_flat, free_flat = hits.reshape(-1), free.reshape(-1)
    steps = math.ceil(cfg.max_range / vs)
    s_grid = (np.arange(1, steps + 1) * vs).astype(np.float32)
    floor_k = round((FLOOR_BAND + Z_MARGIN) / vs)  # voxels below this are the floor band
    lo3 = np.array([low[0], low[1], -Z_MARGIN])

    def voxel_index(p):
        k = np.floor((p - lo3) / vs).astype(np.int64)
        ok = (
            (k[:, 0] >= 0) & (k[:, 0] < nx) & (k[:, 1] >= 0) & (k[:, 1] < ny)
            & (k[:, 2] >= 0) & (k[:, 2] < nz)
        )  # fmt: skip
        return (k[:, 0] * ny + k[:, 1]) * nz + k[:, 2], k[:, 2], ok

    used = 0
    for i in indices:
        loaded = depth_of(i)
        if loaded is None:
            continue
        depth, conf = loaded
        rows, cols = depth.shape
        cam = cameras[i].resized(cols, rows)
        good = depth > 0
        if conf is not None:
            good &= conf >= cfg.min_confidence
        good &= ~_edge_mask(depth)
        ys = np.linspace(0, rows - 1, min(cfg.ray_rows, rows)).round().astype(int)
        xs = np.linspace(0, cols - 1, min(cfg.ray_cols, cols)).round().astype(int)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        yy, xx = yy.ravel(), xx.ravel()
        z = depth[yy, xx].astype(np.float64)
        keep = good[yy, xx]
        k = cam.intrinsics
        rays = (
            np.stack(((xx - k[0, 2]) / k[0, 0], (yy - k[1, 2]) / k[1, 1], np.ones(len(xx))), -1)
            @ cam.camera_to_world[:3, :3].T
        )
        centre = cam.centre

        # Solid planes cut the ray: depth behind them (or none) becomes the plane's depth.
        stop = _plane_hits(centre, rays, openings) if openings else np.full(len(z), np.inf)
        z = np.where(np.isfinite(stop) & ((z <= 0) | (z > stop)), stop, z)
        keep = (keep | np.isfinite(stop)) & (z > 0)
        if not keep.any():
            continue
        rays_f = (rays[keep] @ rot.T) * mpu
        z = z[keep]
        length = np.linalg.norm(rays_f, axis=1)
        s_hit = z * length
        within = s_hit <= cfg.max_range
        rays_f, s_hit, length = rays_f[within], s_hit[within], length[within]
        if len(s_hit) == 0:
            continue
        direction = rays_f / length[:, None]
        origin = ((centre - org) @ rot.T) * mpu

        margin = np.maximum(0.08, 0.02 * s_hit)
        before = s_grid[None, :] < (s_hit - margin)[:, None]
        ray_i, step_i = np.nonzero(before)
        points = origin + direction[ray_i] * s_grid[step_i][:, None]
        idx, kz, ok = voxel_index(points)
        ok &= kz >= floor_k
        free_flat[np.unique(idx[ok])] += 1

        idx, _, ok = voxel_index(origin + direction * s_hit[:, None])
        hits_flat[np.unique(idx[ok])] += 1
        used += 1
    log(f"navmap: {used} frames integrated, voxel grid {nx}×{ny}×{nz}")
    return hits, free, low, used


def path_joins(path_xy: np.ndarray, cfg: NavConfig) -> np.ndarray:
    """[N-1] bool: whether consecutive camera positions are one walked stretch. A step over
    ``path_join_factor`` × the median step (at least 0.3 m, at most ``path_join_max``) is
    a jump and joins nothing."""
    if len(path_xy) < 2:
        return np.zeros(0, bool)
    steps = np.linalg.norm(np.diff(path_xy, axis=0), axis=1)
    limit = min(cfg.path_join_max, max(0.3, cfg.path_join_factor * float(np.median(steps))))
    return (steps > 0) & (steps < limit)


def _camera_ribbon(path_xy: np.ndarray, step: float, joined: np.ndarray) -> np.ndarray:
    """Camera positions, with the ``joined`` consecutive ones connected by points ``step``
    apart; across a jump (not joined) nothing is added."""
    if len(path_xy) == 0:
        return path_xy
    out = [path_xy[:1]]
    for a, b, join in zip(path_xy[:-1], path_xy[1:], joined, strict=True):
        if join:
            gap = float(np.linalg.norm(b - a))
            t = np.linspace(0, 1, max(2, math.ceil(gap / step)) + 1)[1:, None]
            out.append(a + (b - a) * t)
        else:
            out.append(b[None])
    return np.concatenate(out)


def _disk_mask(shape, points_xy, origin_xy, cell, radius) -> np.ndarray:
    """Cells whose centre lies within ``radius`` of any point."""
    seeds = np.zeros(shape, bool)
    iy = np.floor((points_xy[:, 1] - origin_xy[1]) / cell).astype(int)
    ix = np.floor((points_xy[:, 0] - origin_xy[0]) / cell).astype(int)
    ok = (iy >= 0) & (iy < shape[0]) & (ix >= 0) & (ix < shape[1])
    seeds[iy[ok], ix[ok]] = True
    if not seeds.any():
        return seeds
    return ndimage.distance_transform_edt(~seeds) * cell <= radius


def _label4(mask: np.ndarray):
    return ndimage.label(mask, structure=ndimage.generate_binary_structure(2, 1))


def build_navgrid(
    cameras: list[Camera],
    depth_of,
    frame,
    openings: list[dict] | None = None,
    config: NavConfig | None = None,
    indices=None,
    log=print,
) -> NavGrid:
    """The walkable grid from ``cameras[i]`` and ``depth_of(i) -> (depth, confidence) | None``.

    ``indices`` picks the frames (default all). ``openings`` are `load_openings` dicts.
    Frames without depth are skipped; the camera path of the chosen frames is always free.
    """
    cfg = config or NavConfig()
    started = time.perf_counter()
    openings = openings or []
    indices = list(range(len(cameras))) if indices is None else list(indices)
    mpu = metres_per_unit(frame)
    rot = np.asarray(frame.rotation, float)
    org = np.asarray(frame.origin, float)
    path_all = np.array([((cameras[i].centre - org) @ rot.T) * mpu for i in indices])

    hits, free, low, used = _integrate(cameras, depth_of, frame, openings, cfg, indices, log)
    vs = cfg.voxel
    ratio = hits.astype(np.float32) >= cfg.occupied_ratio * free.astype(np.float32)
    occupied = (hits >= cfg.min_hits) & ratio
    floor_k = round((FLOOR_BAND + Z_MARGIN) / vs)
    obs_lo = round((cfg.obstacle_low + Z_MARGIN) / vs)
    obs_hi = math.ceil((cfg.obstacle_high + Z_MARGIN) / vs)

    # Voxel columns → cell layers, [ix, iy] → [iy, ix].
    floor_seen = (hits[:, :, 1:floor_k] >= cfg.min_hits).any(2).T
    obstacle = (occupied[:, :, obs_lo:obs_hi].sum(2) >= cfg.min_obstacle_voxels).T
    touched = ((hits[:, :, 1:obs_hi] > 0) | (free[:, :, 1:obs_hi] > 0)).any(2).T

    # Far floor is sampled sparsely (a pixel covers more floor with range): close gaps
    # smaller than ``floor_close_radius`` between floor hits, but only in cells whose air
    # column rays crossed (observed), so unseen floor is never invented.
    radius = max(1, round(cfg.floor_close_radius / vs))
    disk = np.hypot(*np.mgrid[-radius : radius + 1, -radius : radius + 1]) <= radius
    floor_seen |= (
        ndimage.binary_closing(np.pad(floor_seen, radius), disk)[radius:-radius, radius:-radius]
        & touched
    )

    # Crop to the evidence and the camera path, with a margin.
    cell = vs  # cells equal voxels, so columns map one to one
    if abs(cfg.cell - cfg.voxel) > 1e-9:
        raise ValueError("navmap: cell must equal voxel size")
    evidence = floor_seen | obstacle | touched
    ys, xs = np.nonzero(evidence)
    pad = 6
    if len(ys) == 0:
        y0, y1, x0, x1 = 0, 1, 0, 1
    else:
        y0, y1, x0, x1 = (max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0),
                          xs.max() + pad)  # fmt: skip
    sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
    floor_seen, obstacle, touched = floor_seen[sl], obstacle[sl], touched[sl]
    origin_xy = (low[0] + x0 * cell, low[1] + y0 * cell)
    shape = floor_seen.shape

    doorways = np.zeros(shape, bool)
    for plane in openings:
        if plane["kind"] == "doorway":
            doorways |= _doorway_cells(plane, frame, mpu, shape, origin_xy, cell)
    grid = grid_from_layers(
        floor_seen,
        obstacle,
        touched,
        origin_xy,
        cell,
        path_all[:, :2],
        rot,
        org,
        mpu,
        cfg,
        doorways,
    )
    grid.stats = {
        "frames_used": used,
        "frames_given": len(indices),
        **grid.stats,
        "openings_used": [o["kind"] for o in openings],
        "runtime_s": round(time.perf_counter() - started, 1),
    }
    return grid


def grid_from_layers(
    floor_seen: np.ndarray,
    obstacle: np.ndarray,
    touched: np.ndarray,
    origin_xy,
    cell: float,
    path_xy: np.ndarray,
    rotation: np.ndarray,
    origin: np.ndarray,
    mpu: float,
    config: NavConfig | None = None,
    protected: np.ndarray | None = None,
) -> NavGrid:
    """The walkable grid from evidence layers on one 2D grid (the second half of
    `build_navgrid`, shared with `spacegen.mesh.navsurface`).

    ``floor_seen``, ``obstacle`` and ``touched`` (some ray or surface reached the cell's
    column) are bool ``[iy, ix]`` arrays; ``path_xy`` is the camera path in floor metres,
    capture order; ``protected`` marks extra cells that stay free (doorways). Applies:
    the camera path stays free, small enclosed floor holes without obstacles close, obstacles
    grow by the agent radius, and only components the path touches are walkable.
    """
    cfg = config or NavConfig()
    floor_seen = np.asarray(floor_seen, bool).copy()
    obstacle = np.asarray(obstacle, bool).copy()
    touched = np.asarray(touched, bool)
    shape = floor_seen.shape

    # The filmed path is ground truth: free, whatever the evidence says.
    joined = path_joins(path_xy, cfg)
    ribbon = _camera_ribbon(path_xy, cell / 2, joined)
    path_cells = _disk_mask(shape, ribbon, origin_xy, cell, cfg.path_radius)
    protected = path_cells | (False if protected is None else np.asarray(protected, bool))
    obstacle &= ~protected

    # Close small enclosed holes of the floor evidence (no obstacle, away from the border).
    gaps, count = _label4(~floor_seen)
    closed = 0
    if count:
        sizes = ndimage.sum(np.ones(shape), gaps, np.arange(1, count + 1))
        has_obstacle = ndimage.maximum(obstacle, gaps, np.arange(1, count + 1))
        border = np.unique(np.concatenate((gaps[0], gaps[-1], gaps[:, 0], gaps[:, -1])))
        for label in range(1, count + 1):
            if (
                sizes[label - 1] * cell * cell <= cfg.max_hole_m2
                and not has_obstacle[label - 1]
                and label not in border
            ):
                floor_seen[gaps == label] = True
                closed += int(sizes[label - 1])

    inflated = ndimage.distance_transform_edt(~obstacle) * cell <= cfg.agent_radius
    candidate = (floor_seen | protected) & ~(inflated & ~protected) & ~(obstacle & ~protected)
    candidate |= path_cells

    labels, count = _label4(candidate)
    on_path = set(np.unique(labels[path_cells]).tolist()) - {0}
    kept = np.isin(labels, list(on_path)) if on_path else np.zeros(shape, bool)
    other = candidate & ~kept
    unknown = ~(touched | floor_seen | path_cells)

    clearance = np.minimum(ndimage.distance_transform_edt(kept), 255).astype(np.uint8)
    components = []
    for label in range(1, count + 1):
        member = labels == label
        yy, xx = np.nonzero(member)
        components.append(
            {
                "id": label,
                "cells": int(member.sum()),
                "area_m2": round(float(member.sum() * cell * cell), 3),
                "bbox_xy_m": [
                    round(origin_xy[0] + xx.min() * cell, 3),
                    round(origin_xy[1] + yy.min() * cell, 3),
                    round(origin_xy[0] + (xx.max() + 1) * cell, 3),
                    round(origin_xy[1] + (yy.max() + 1) * cell, 3),
                ],
                "touches_camera_path": label in on_path,
                "kept": label in on_path,
            }
        )
    components.sort(key=lambda c: -c["cells"])

    layers = {
        "floor_seen": floor_seen,
        "obstacle": obstacle,
        "unknown": unknown,
        "camera_path": path_cells,
        "walkable": kept,
        "other_walkable": other,
    }
    layers = {k: v.astype(np.uint8) for k, v in layers.items()}
    layers["clearance"] = clearance

    path_free = float(kept[path_cells].mean()) if path_cells.any() else 1.0
    stats = {
        "walkable_area_m2": round(float(kept.sum() * cell * cell), 2),
        "other_walkable_area_m2": round(float(other.sum() * cell * cell), 2),
        "obstacle_area_m2": round(float(obstacle.sum() * cell * cell), 2),
        "unknown_area_m2": round(float(unknown.sum() * cell * cell), 2),
        "camera_path_free_share": path_free,
        "hole_cells_closed": closed,
        "components": len(components),
        "components_kept": len(on_path),
    }
    return NavGrid(
        layers,
        (float(origin_xy[0]), float(origin_xy[1])),
        cell,
        np.asarray(rotation, float),
        np.asarray(origin, float),
        float(mpu),
        np.asarray(path_xy, float),
        asdict(cfg),
        stats,
        components,
        np.nonzero(~joined)[0].tolist(),
    )


def _doorway_cells(plane, frame, mpu, shape, origin_xy, cell) -> np.ndarray:
    """Cells under a doorway plane, from its horizontal extent, widened by 0.15 m."""
    axes = np.asarray(plane["axes"], float)
    b = plane["bounds"]
    n = np.asarray(plane["plane"][:3], float)
    point = -float(plane["plane"][3]) * n  # a point on the plane
    point = point - (point @ axes[0]) * axes[0] - (point @ axes[1]) * axes[1]
    ends = [point + axes[0] * b[0], point + axes[0] * b[1]]
    mid_v = 0.5 * (b[2] + b[3])
    ends = [e + axes[1] * mid_v for e in ends]
    rot = np.asarray(frame.rotation, float)
    org = np.asarray(frame.origin, float)
    a, c = [((e - org) @ rot.T * mpu)[:2] for e in ends]
    ribbon = _camera_ribbon(np.stack((a, c)), cell / 2, np.ones(1, bool))
    return _disk_mask(shape, ribbon, origin_xy, cell, 0.15)


# ---------------------------------------------------------------------------- planning


@dataclass
class Route:
    """A planned route; ``polyline`` is None (with ``reason``) when none exists.

    ``polyline`` is [N, 2] floor-frame metres, ``polyline_world`` [N, 3] world units at the
    floor, ``steps`` turn-by-turn dicts ``{"go_m", "turn", "turn_deg", "text"}``.
    """

    polyline: np.ndarray | None
    polyline_world: np.ndarray | None = None
    length_m: float = 0.0
    steps: list[dict] = field(default_factory=list)
    start_cell: tuple[int, int] | None = None
    goal_cell: tuple[int, int] | None = None
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "found": self.polyline is not None,
            "reason": self.reason,
            "length_m": round(self.length_m, 3),
            "polyline_floor_m": None
            if self.polyline is None
            else np.round(self.polyline, 3).tolist(),
            "polyline_world": None
            if self.polyline_world is None
            else np.round(self.polyline_world, 4).tolist(),
            "steps": self.steps,
        }


def snap(grid: NavGrid, xy, limit: float | None = None):
    """Nearest walkable cell ``(iy, ix)`` to the point within ``limit`` m, else None."""
    limit = grid.params.get("snap_limit", 0.5) if limit is None else limit
    walk = grid.walkable
    iy, ix = grid.cell_of(xy)
    h, w = walk.shape
    r = math.ceil(limit / grid.cell) + 1
    y0, y1, x0, x1 = max(iy - r, 0), min(iy + r + 1, h), max(ix - r, 0), min(ix + r + 1, w)
    if y0 >= y1 or x0 >= x1:
        return None
    ys, xs = np.nonzero(walk[y0:y1, x0:x1])
    if len(ys) == 0:
        return None
    cx = grid.origin_xy[0] + (xs + x0 + 0.5) * grid.cell
    cy = grid.origin_xy[1] + (ys + y0 + 0.5) * grid.cell
    dist = np.hypot(cx - xy[0], cy - xy[1])
    j = int(dist.argmin())
    if dist[j] > limit:
        return None
    return int(ys[j] + y0), int(xs[j] + x0)


def _astar(walk: np.ndarray, penalty: np.ndarray, start, goal):
    """8-connected A* without corner cutting; cost = step length × (1 + penalty)."""
    h, w = walk.shape
    flat_walk = walk.ravel().tolist()
    flat_pen = penalty.ravel().tolist()
    s, g = start[0] * w + start[1], goal[0] * w + goal[1]
    gy, gx = goal
    root2 = math.sqrt(2.0)
    best = {s: 0.0}
    parent = {s: -1}
    heap = [(0.0, 0.0, s)]
    moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
             (-1, -1, root2), (-1, 1, root2), (1, -1, root2), (1, 1, root2)]  # fmt: skip
    while heap:
        _, cost, cur = heapq.heappop(heap)
        if cur == g:
            break
        if cost > best.get(cur, 1e18):
            continue
        cy, cx = divmod(cur, w)
        for dy, dx, step in moves:
            ny_, nx_ = cy + dy, cx + dx
            if ny_ < 0 or ny_ >= h or nx_ < 0 or nx_ >= w:
                continue
            n = ny_ * w + nx_
            if not flat_walk[n]:
                continue
            if dy and dx and not (flat_walk[cy * w + nx_] and flat_walk[ny_ * w + cx]):
                continue
            new = cost + step * (1.0 + flat_pen[n])
            if new < best.get(n, 1e18):
                best[n] = new
                parent[n] = cur
                ddy, ddx = abs(ny_ - gy), abs(nx_ - gx)
                heur = (ddy + ddx) + (root2 - 2) * min(ddy, ddx)
                heapq.heappush(heap, (new + heur, new, n))
    if g not in parent:
        return None
    cells, cur = [], g
    while cur != -1:
        cells.append(divmod(cur, w))
        cur = parent[cur]
    return cells[::-1]


def segment_free(walk: np.ndarray, a, b) -> bool:
    """Whether the straight segment between cell centres ``a`` and ``b`` ((iy, ix) pairs,
    fractional allowed) crosses only walkable cells (grid traversal over every cell the
    segment touches; through a cell corner both neighbours must be free)."""
    h, w = walk.shape
    y0, x0 = a[0] + 0.5, a[1] + 0.5
    y1, x1 = b[0] + 0.5, b[1] + 0.5
    cy, cx = math.floor(y0), math.floor(x0)
    ey, ex = math.floor(y1), math.floor(x1)
    dy, dx = y1 - y0, x1 - x0
    sy, sx = (1 if dy > 0 else -1), (1 if dx > 0 else -1)
    t_y = ((cy + (sy > 0)) - y0) / dy if dy else math.inf
    t_x = ((cx + (sx > 0)) - x0) / dx if dx else math.inf
    d_y = abs(1 / dy) if dy else math.inf
    d_x = abs(1 / dx) if dx else math.inf

    def ok(y, x):
        return 0 <= y < h and 0 <= x < w and bool(walk[y, x])

    if not ok(cy, cx):
        return False
    for _ in range(int(abs(ey - cy) + abs(ex - cx)) + 2):
        if (cy, cx) == (ey, ex):
            return True
        if abs(t_x - t_y) < 1e-12 and t_x <= 1.0:
            if not (ok(cy + sy, cx) and ok(cy, cx + sx)):
                return False
            cy += sy
            cx += sx
            t_x += d_x
            t_y += d_y
        elif t_x < t_y:
            cx += sx
            t_x += d_x
        else:
            cy += sy
            t_y += d_y
        if not ok(cy, cx):
            return False
    return (cy, cx) == (ey, ex)


def _smooth(walk: np.ndarray, cells: list) -> list:
    """Greedy line-of-sight smoothing: skip to the farthest cell visible from the anchor."""
    out = [cells[0]]
    anchor, i = 0, 1
    while i < len(cells):
        far = i
        for j in range(len(cells) - 1, i - 1, -1):
            if segment_free(walk, cells[anchor], cells[j]):
                far = j
                break
        out.append(cells[far])
        anchor, i = far, far + 1
    return out


def turn_steps(polyline: np.ndarray, min_turn_deg: float = 25.0) -> list[dict]:
    """Turn-by-turn data from a polyline: go ``go_m`` metres, then turn (left/right, signed
    degrees positive = left when looking down at the floor) or arrive. Turns under
    ``min_turn_deg`` merge legs."""
    if len(polyline) < 2:
        return [{"go_m": 0.0, "turn": "arrive", "turn_deg": 0.0, "text": "You are there"}]
    vec = np.diff(polyline, axis=0)
    legs = [(float(np.linalg.norm(v)), math.atan2(v[1], v[0])) for v in vec]
    merged = []
    for length, heading in legs:
        if length < 1e-9:
            continue
        if merged:
            delta = (heading - merged[-1][1] + math.pi) % (2 * math.pi) - math.pi
            if abs(math.degrees(delta)) < min_turn_deg:
                merged[-1][0] += length
                continue
        merged.append([length, heading])
    steps = []
    for k, (length, heading) in enumerate(merged):
        if k + 1 < len(merged):
            delta = math.degrees((merged[k + 1][1] - heading + math.pi) % (2 * math.pi) - math.pi)
            turn = "left" if delta > 0 else "right"
            text = f"Go {length:.1f} m, turn {turn}"
        else:
            delta, turn, text = 0.0, "arrive", f"Go {length:.1f} m, you have arrived"
        steps.append(
            {"go_m": round(length, 2), "turn": turn, "turn_deg": round(delta, 1), "text": text}
        )
    return steps


def route(grid: NavGrid, start_xy, goal_xy) -> Route:
    """Shortest walkable route between two floor-frame points (metres).

    Start and goal snap to the nearest walkable cell within ``snap_limit``; the polyline
    runs from the snapped start to the snapped goal. ``polyline`` is None with a reason
    when a point cannot be snapped or the two lie in different walkable regions.
    """
    s = snap(grid, start_xy)
    if s is None:
        return Route(None, reason="start is not near a walkable cell")
    g = snap(grid, goal_xy)
    if g is None:
        return Route(None, start_cell=s, reason="goal is not near a walkable cell")
    walk = grid.walkable
    cfg = grid.params
    pref = max(cfg.get("clearance_preferred", 0.5) / grid.cell, 1.0)
    clearance = grid.layers["clearance"].astype(np.float32)
    penalty = cfg.get("clearance_weight", 2.0) * np.clip(1 - clearance / pref, 0, 1)
    cells = _astar(walk, penalty, s, g)
    if cells is None:
        return Route(None, start_cell=s, goal_cell=g, reason="goal is not reachable from start")
    cells = _smooth(walk, cells)
    poly = np.array([grid.centre_of(*c) for c in cells])
    length = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum()) if len(poly) > 1 else 0.0
    world = grid.to_world(np.column_stack((poly, np.zeros(len(poly)))))
    return Route(poly, world, length, turn_steps(poly), s, g)


def route_is_free(grid: NavGrid, polyline: np.ndarray, step: float = 0.005) -> bool:
    """Independent check: dense samples along the polyline all lie in walkable cells."""
    walk = grid.walkable
    for a, b in itertools.pairwise(polyline):
        n = max(2, int(np.linalg.norm(b - a) / step) + 1)
        t = np.linspace(0, 1, n)[:, None]
        pts = a + (b - a) * t
        iy = np.floor((pts[:, 1] - grid.origin_xy[1]) / grid.cell).astype(int)
        ix = np.floor((pts[:, 0] - grid.origin_xy[0]) / grid.cell).astype(int)
        h, w = walk.shape
        if ((iy < 0) | (iy >= h) | (ix < 0) | (ix >= w)).any() or not walk[iy, ix].all():
            return False
    return True


# ------------------------------------------------------------------------------ output


def _picture(grid: NavGrid, scale: int = 2) -> np.ndarray:
    lay = grid.layers
    rgb = np.full((*grid.shape, 3), 70, np.uint8)  # unknown: dark grey
    rgb[~lay["unknown"].astype(bool)] = (200, 200, 200)  # seen, not walkable
    rgb[lay["floor_seen"].astype(bool)] = (235, 200, 170)  # floor seen but blocked
    rgb[lay["other_walkable"].astype(bool)] = (230, 160, 60)
    rgb[lay["walkable"].astype(bool)] = (110, 200, 110)
    rgb[lay["obstacle"].astype(bool)] = (30, 30, 200)
    rgb = rgb[::-1]  # north up
    rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    pts = grid.camera_path_xy
    if len(pts):
        px = ((pts[:, 0] - grid.origin_xy[0]) / grid.cell * scale).astype(int)
        py = ((grid.shape[0] - (pts[:, 1] - grid.origin_xy[1]) / grid.cell) * scale).astype(int)
        line = np.stack((px, py), 1)
        cut = np.split(np.arange(len(line)), np.asarray(grid.path_breaks, int) + 1)
        for part in cut:  # a jump is not drawn as walked
            cv2.polylines(rgb, [line[part].reshape(-1, 1, 2)], False, (0, 220, 255), 1, cv2.LINE_AA)
    bar = round(1.0 / grid.cell * scale)
    cv2.line(rgb, (8, rgb.shape[0] - 10), (8 + bar, rgb.shape[0] - 10), (0, 0, 0), 3)
    cv2.putText(rgb, "1 m", (10, rgb.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return rgb[..., ::-1].copy()  # cv2 writes BGR; the arrays above are RGB


def demo_routes(grid: NavGrid, count: int = 5, seed: int = 0) -> list[dict]:
    """A few routes between random walkable cells, the longest of a larger sample first."""
    ys, xs = np.nonzero(grid.walkable)
    if len(ys) < 2:
        return []
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count * 4):
        a, b = rng.choice(len(ys), 2, replace=False)
        r = route(grid, grid.centre_of(ys[a], xs[a]), grid.centre_of(ys[b], xs[b]))
        if r.polyline is not None:
            out.append(r)
    out.sort(key=lambda r: -r.length_m)
    return [r.to_dict() for r in out[:count]]


def save_navgrid(grid: NavGrid, out_dir) -> Path:
    """Write the files listed in the module docstring to ``<out_dir>/nav/``."""
    nav = Path(out_dir) / "nav"
    nav.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(nav / "grid.npz", **grid.layers)
    lay = grid.layers
    codes = np.zeros(grid.shape, np.uint8)
    codes[lay["floor_seen"] == 1] = CODES["floor_not_walkable"]
    codes[lay["other_walkable"] == 1] = CODES["other_walkable"]
    codes[lay["walkable"] == 1] = CODES["walkable"]
    codes[lay["obstacle"] == 1] = CODES["obstacle"]
    codes[lay["camera_path"] == 1] = CODES["camera_path"]
    cv2.imwrite(str(nav / "grid_codes.png"), codes[::-1])
    cv2.imwrite(str(nav / "grid.png"), _picture(grid))
    meta = {
        "version": 1,
        "frame": "floor-aligned: x, y metres on the floor (y up), z up, floor z = 0",
        "array_layout": "row-major [iy, ix]; row 0 = smallest y; "
        "cell centre = origin_xy + (ix + 0.5, iy + 0.5) * cell",
        "image_layout": "grid_codes.png row r = array row (ny - 1 - r); grid.png is north up",
        "origin_xy": list(grid.origin_xy),
        "cell_m": grid.cell,
        "shape_yx": list(grid.shape),
        "metres_per_unit": grid.mpu,
        "world_to_floor": {
            "rotation": grid.rotation.tolist(),
            "origin": grid.origin.tolist(),
            "formula": "floor = (world - origin) @ rotation.T * metres_per_unit",
        },
        "legend": {
            "layers": {
                "floor_seen": "surface observed near z = 0",
                "obstacle": "occupied voxels 0.10–1.80 m above the floor",
                "unknown": "never observed",
                "camera_path": "cells near filmed camera positions, always free",
                "walkable": "route here: floor, no inflated obstacle, touches the camera path",
                "other_walkable": "walkable but disconnected from the camera path",
                "clearance": "cells to the nearest non-walkable cell, capped at 255",
            },
            "grid_codes.png": CODES,
        },
        "parameters": grid.params,
        "statistics": grid.stats,
        "components": grid.components,
        "camera_path_xy_m": np.round(grid.camera_path_xy, 3).tolist(),
        "camera_path_breaks": grid.path_breaks,
    }
    write_text_atomic(nav / "grid.json", json.dumps(meta, indent=1) + "\n")
    write_text_atomic(nav / "routes_demo.json", json.dumps(demo_routes(grid), indent=1) + "\n")
    return nav


def load_navgrid(nav_dir) -> NavGrid:
    """Read ``grid.json`` + ``grid.npz`` back."""
    nav = Path(nav_dir)
    meta = json.loads((nav / "grid.json").read_text())
    layers = dict(np.load(nav / "grid.npz"))
    return NavGrid(
        layers,
        tuple(meta["origin_xy"]),
        meta["cell_m"],
        np.array(meta["world_to_floor"]["rotation"]),
        np.array(meta["world_to_floor"]["origin"]),
        meta["metres_per_unit"],
        np.array(meta["camera_path_xy_m"]),
        meta["parameters"],
        meta["statistics"],
        meta["components"],
        meta.get("camera_path_breaks", []),
    )


def current_frame(run, solution):
    """The run's scene frame of the current floor rule (`scene_frame.FRAME_VERSION`).

    ``<run>/scene_frame.json`` when it is current; when missing or made by an older rule
    (it took a bed top for the floor) the frame is estimated again from ``solution`` and
    the run's dense depth, in memory only: the run folder is never written.
    """
    from .scene_frame import FRAME_VERSION, SceneFrame, estimate_frame

    path = Path(run) / "scene_frame.json"
    frame = SceneFrame.load(path) if path.exists() else None
    if frame is not None and frame.version >= FRAME_VERSION:
        return frame

    from .floor import dense_points
    from .scale import metric_depth_vote

    tracks = np.array([len(v) for v in solution.point_views])
    dense = dense_points(run, solution) if (Path(run) / "depth").is_dir() else None
    vote = metric_depth_vote(Path(run) / "depth" / "metric" / "scale.json")
    return estimate_frame(
        solution.cameras, solution.points, tracks=tracks, dense=dense, votes=[vote]
    )


def build_run(run, out_dir=None, config: NavConfig | None = None, indices=None, log=print):
    """Build and save the navigation map of a run folder (``sfm/``, ``frames/``, ``depth/``).

    ``indices`` may be "odd" or "even" (camera index parity). The scene frame is
    ``<run>/scene_frame.json`` when current, else estimated again (not written). Returns the
    `NavGrid`; files go to ``<out_dir or run>/nav/``.
    """
    from .sfm import load_solution

    run = Path(run)
    solution = load_solution(run / "sfm", run / "frames")
    frame = current_frame(run, solution)
    if indices in ("odd", "even"):
        indices = range(1 if indices == "odd" else 0, len(solution.cameras), 2)
    depth_dir = run / "depth"
    stems = [p.stem for p in solution.image_paths]
    grid = build_navgrid(
        solution.cameras,
        lambda i: load_depth(depth_dir, stems[i], solution.image_paths[i]),
        frame,
        load_openings(depth_dir),
        config,
        indices,
        log,
    )
    grid.stats["floor_found"] = bool(frame.floor_found)
    grid.stats["camera_height_units"] = float(frame.camera_height)
    save_navgrid(grid, out_dir if out_dir is not None else run)
    return grid
