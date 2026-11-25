"""Walkable surface from a mesh, on the 5 cm grid of `spacegen.navmap`.

Input: a mesh in the floor frame (metres, z up, floor z = 0; unit vertex normals into
free space). Evidence layers per cell (arrays ``[iy, ix]``, row 0 = smallest y, cell
centre = ``origin_xy + (ix + ½, iy + ½) × cell``):

- ``floor_seen``: up-facing triangles (normal z ≥ ``min_up``) with centroid height within
  ``floor_band`` of the floor cover at least ``floor_share`` of the cell;
- ``obstacle``: triangle area with centroid between ``obstacle_low`` and ``obstacle_high``
  above the floor (any orientation) of at least ``obstacle_share`` × cell area;
- ``touched``: any triangle below ``obstacle_high`` in the column.

The floor is z = 0 of the frame (``floor="frame"``, as `spacegen.navmap`) or a local
floor height (``floor="local"``, `local_floor`): splat floors are not flat (New Home's
rooms sit 1–21 cm above the frame's floor), and a floor 12 cm up would otherwise count as
an obstacle.

Area is credited to the cell holding the triangle's centroid (triangles are smaller than
a cell at 2 cm voxels). Then `spacegen.navmap.grid_from_layers` applies the same rules as
the depth-based grid (camera path free, small holes closed, obstacles grown by the agent
radius, components on the camera path). The result is a `NavGrid`, saved by
`spacegen.navmap.save_navgrid` in the same files and format.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import NavmapConfig
from ..navmap import NavGrid, grid_from_layers
from .checks import face_geometry


def lattice_for(points_xy: np.ndarray, cell: float, anchor_xy=(0.0, 0.0), pad: int = 6):
    """Origin (on the lattice through ``anchor_xy``) and shape ``(ny, nx)`` covering the
    points with ``pad`` cells to spare."""
    anchor = np.asarray(anchor_xy, float)
    low = np.floor((points_xy.min(0) - anchor) / cell) - pad
    high = np.ceil((points_xy.max(0) - anchor) / cell) + pad
    origin = anchor + low * cell
    nx, ny = (high - low).astype(int)
    return (float(origin[0]), float(origin[1])), (int(ny), int(nx))


def _cell_sum(xy, values, origin_xy, shape, cell) -> np.ndarray:
    ix = np.floor((xy[:, 0] - origin_xy[0]) / cell).astype(int)
    iy = np.floor((xy[:, 1] - origin_xy[1]) / cell).astype(int)
    ok = (ix >= 0) & (ix < shape[1]) & (iy >= 0) & (iy < shape[0])
    out = np.zeros(shape[0] * shape[1])
    np.add.at(out, iy[ok] * shape[1] + ix[ok], values[ok])
    return out.reshape(shape)


def local_floor(
    centre: np.ndarray,
    area: np.ndarray,
    unit: np.ndarray,
    origin_xy,
    shape,
    cell: float,
    min_up: float = 0.9,
    lowest: float = -0.15,
    highest: float = 0.30,
    block: float = 0.5,
    min_area: float = 0.02,
) -> np.ndarray:
    """Floor height (metres) per cell, ``shape``: the area-weighted median height of
    up-facing faces between ``lowest`` and ``highest`` in ``block``-sized squares (at
    least ``min_area`` m² of them), filled from the nearest square that has one, then a
    3 × 3 median over squares (rugs and low boxes are outvoted). 0 where nothing is known."""
    from scipy import ndimage

    candidate = (unit[:, 2] >= min_up) & (centre[:, 2] >= lowest) & (centre[:, 2] <= highest)
    xy, z, w = centre[candidate, :2], centre[candidate, 2], area[candidate]
    per = max(1, round(block / cell))
    by, bx = -(-shape[0] // per), -(-shape[1] // per)
    ix = np.floor((xy[:, 0] - origin_xy[0]) / (cell * per)).astype(int)
    iy = np.floor((xy[:, 1] - origin_xy[1]) / (cell * per)).astype(int)
    ok = (ix >= 0) & (ix < bx) & (iy >= 0) & (iy < by)
    key = iy[ok] * bx + ix[ok]
    order = np.lexsort((z[ok], key))
    key, zs, ws = key[order], z[ok][order], w[ok][order]

    heights = np.full(by * bx, np.nan)
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if len(key) else np.zeros(0, int)
    ends = np.r_[starts[1:], len(key)]
    for a, b in zip(starts, ends, strict=True):
        weights = ws[a:b]
        if weights.sum() < min_area:
            continue
        cumulative = np.cumsum(weights)
        heights[key[a]] = zs[a:b][np.searchsorted(cumulative, cumulative[-1] / 2)]
    heights = heights.reshape(by, bx)

    known = np.isfinite(heights)
    if not known.any():
        return np.zeros(shape)
    _, (ny_, nx_) = ndimage.distance_transform_edt(~known, return_indices=True)
    heights = ndimage.median_filter(heights[ny_, nx_], size=3, mode="nearest")
    return np.repeat(np.repeat(heights, per, 0), per, 1)[: shape[0], : shape[1]]


def mesh_evidence(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    origin_xy,
    shape,
    cell: float = 0.05,
    min_up: float = 0.9,
    floor_band: float = 0.10,
    obstacle_low: float = 0.10,
    obstacle_high: float = 1.80,
    floor_share: float = 0.2,
    obstacle_share: float = 0.25,
    floor: str = "local",
) -> dict[str, np.ndarray]:
    """``floor_seen``, ``obstacle``, ``touched`` (bool), ``floor_area``/``obstacle_area``
    (m² per cell) and ``floor_height`` (metres) on the given lattice; see the module
    docstring."""
    centre, area, unit = face_geometry(vertices, faces, normals)
    if floor == "local":
        floor_height = local_floor(centre, area, unit, origin_xy, shape, cell, min_up)
    elif floor == "frame":
        floor_height = np.zeros(shape)
    else:
        raise ValueError(f"floor must be 'local' or 'frame', not {floor!r}")
    ix = np.clip(np.floor((centre[:, 0] - origin_xy[0]) / cell).astype(int), 0, shape[1] - 1)
    iy = np.clip(np.floor((centre[:, 1] - origin_xy[1]) / cell).astype(int), 0, shape[0] - 1)
    height = centre[:, 2] - floor_height[iy, ix]

    floor_faces = (unit[:, 2] >= min_up) & (np.abs(height) <= floor_band)
    raised = (height >= obstacle_low) & (height <= obstacle_high)
    below = height <= obstacle_high
    floor_area = _cell_sum(centre[floor_faces, :2], area[floor_faces], origin_xy, shape, cell)
    obstacle_area = _cell_sum(centre[raised, :2], area[raised], origin_xy, shape, cell)
    any_area = _cell_sum(centre[below, :2], area[below], origin_xy, shape, cell)
    return {
        "floor_seen": floor_area >= floor_share * cell * cell,
        "obstacle": obstacle_area >= obstacle_share * cell * cell,
        "touched": any_area > 0,
        "floor_area": floor_area,
        "obstacle_area": obstacle_area,
        "floor_height": floor_height,
    }


def mesh_navgrid(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    path_xy: np.ndarray,
    transform,
    config: NavmapConfig | None = None,
    anchor_xy=(0.0, 0.0),
    min_up: float = 0.9,
    floor: str = "local",
) -> NavGrid:
    """A `NavGrid` from the mesh: evidence by `mesh_evidence`, then the nav-grid rules.

    ``path_xy`` is the camera path (floor metres, capture order); ``transform`` a
    `spacegen.mesh.volume.FloorTransform`; ``anchor_xy`` puts the cells on another grid's
    lattice (its ``origin_xy``) so the two compare cell by cell; ``floor`` is "local" or
    "frame" (see the module docstring). ``layers["floor_height"]`` is not saved by
    `save_navgrid`'s codes but is kept in ``grid.npz`` as centimetres (int16).
    """
    cfg = config or NavmapConfig()
    cell = cfg.cell
    low_faces = vertices[faces].mean(1)[:, 2] <= cfg.obstacle_high
    extent = np.concatenate((vertices[np.unique(faces[low_faces])][:, :2], path_xy))
    origin_xy, shape = lattice_for(extent, cell, anchor_xy)
    evidence = mesh_evidence(
        vertices,
        faces,
        normals,
        origin_xy,
        shape,
        cell,
        min_up=min_up,
        obstacle_low=cfg.obstacle_low,
        obstacle_high=cfg.obstacle_high,
        floor=floor,
    )
    grid = grid_from_layers(
        evidence["floor_seen"],
        evidence["obstacle"],
        evidence["touched"],
        origin_xy,
        cell,
        path_xy,
        transform.rotation,
        transform.origin,
        transform.mpu,
        cfg,
    )
    grid.layers["floor_height_cm"] = np.round(evidence["floor_height"] * 100).astype(np.int16)
    seen = evidence["floor_seen"]
    grid.stats["source"] = "mesh"
    grid.stats["floor_rule"] = floor
    if seen.any():
        heights = evidence["floor_height"][seen]
        grid.stats["floor_height_m"] = {
            "median": round(float(np.median(heights)), 3),
            "p05": round(float(np.percentile(heights, 5)), 3),
            "p95": round(float(np.percentile(heights, 95)), 3),
        }
    grid.stats["floor_seen_area_m2"] = round(float(evidence["floor_seen"].sum() * cell * cell), 2)
    return grid


def on_common_lattice(a: NavGrid, b: NavGrid, layer: str) -> tuple[np.ndarray, np.ndarray]:
    """Layer ``layer`` of two grids with the same cell size and lattice, padded to the
    union of their extents (bool arrays of one shape)."""
    if abs(a.cell - b.cell) > 1e-9:
        raise ValueError("grids have different cells")
    shift = (np.asarray(b.origin_xy) - np.asarray(a.origin_xy)) / a.cell
    if np.abs(shift - np.round(shift)).max() > 1e-3:
        raise ValueError("grids are not on one lattice")
    dx, dy = np.round(shift).astype(int)
    x0, y0 = min(0, dx), min(0, dy)
    x1 = max(a.shape[1], dx + b.shape[1])
    y1 = max(a.shape[0], dy + b.shape[0])
    out_a = np.zeros((y1 - y0, x1 - x0), bool)
    out_b = np.zeros_like(out_a)
    out_a[-y0 : -y0 + a.shape[0], -x0 : -x0 + a.shape[1]] = a.layers[layer].astype(bool)
    out_b[dy - y0 : dy - y0 + b.shape[0], dx - x0 : dx - x0 + b.shape[1]] = b.layers[layer].astype(
        bool
    )
    return out_a, out_b


def iou(a: np.ndarray, b: np.ndarray) -> dict:
    """Intersection over union of two bool masks, with the areas only in one of them."""
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return {
        "iou": inter / union if union else None,
        "both_cells": inter,
        "only_first_cells": int((a & ~b).sum()),
        "only_second_cells": int((b & ~a).sum()),
    }


def compare_grids(reference: NavGrid, mesh: NavGrid) -> dict:
    """IoU per layer (walkable, floor_seen, obstacle), areas in m² (first = reference)."""
    cell_area = reference.cell**2
    out = {}
    for layer in ("walkable", "floor_seen", "obstacle"):
        a, b = on_common_lattice(reference, mesh, layer)
        result = iou(a, b)
        out[layer] = {
            "iou": None if result["iou"] is None else round(result["iou"], 3),
            "both_m2": round(result["both_cells"] * cell_area, 2),
            "reference_only_m2": round(result["only_first_cells"] * cell_area, 2),
            "mesh_only_m2": round(result["only_second_cells"] * cell_area, 2),
        }
    return out


def overlay_picture(
    reference: NavGrid, mesh: NavGrid, layer: str = "walkable", scale: int = 4
) -> np.ndarray:
    """BGR picture, north up: ``layer`` in both grids (green), reference only (red), mesh
    only (blue); mesh floor beige, mesh obstacles dark grey, camera path yellow, 1 m bar."""
    walk_ref, walk_mesh = on_common_lattice(reference, mesh, layer)
    _, obstacle = on_common_lattice(reference, mesh, "obstacle")
    _, floor = on_common_lattice(reference, mesh, "floor_seen")
    rgb = np.full((*walk_ref.shape, 3), 245, np.uint8)
    rgb[floor] = (225, 215, 195)
    rgb[obstacle] = (90, 90, 90)
    rgb[walk_ref & walk_mesh] = (110, 200, 110)
    rgb[walk_ref & ~walk_mesh] = (220, 60, 60)
    rgb[walk_mesh & ~walk_ref] = (60, 90, 230)
    rgb = cv2.resize(rgb[::-1], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    shift = (np.asarray(mesh.origin_xy) - np.asarray(reference.origin_xy)) / reference.cell
    origin = np.asarray(reference.origin_xy) + np.minimum(np.round(shift), 0) * reference.cell
    pts = reference.camera_path_xy
    if len(pts):
        px = (pts[:, 0] - origin[0]) / reference.cell * scale
        py = (walk_ref.shape[0] - (pts[:, 1] - origin[1]) / reference.cell) * scale
        line = np.stack((px, py), 1).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(rgb, [line], False, (230, 200, 0), 1, cv2.LINE_AA)
    bar = round(1.0 / reference.cell * scale)
    cv2.line(rgb, (10, rgb.shape[0] - 12), (10 + bar, rgb.shape[0] - 12), (0, 0, 0), 3)
    cv2.putText(rgb, "1 m", (12, rgb.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return rgb[..., ::-1].copy()
