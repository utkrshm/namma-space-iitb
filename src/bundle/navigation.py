"""Walk grid, local floor heights, outline, collider and start view for the web viewer.

Inputs are the RGB-D mesh and the capture-camera centres, both in the floor frame (metres, z up;
see ``geometry.estimate_frame``), with cameras in capture order. Grid arrays are indexed
``[row, column] = [y, x]``; cell centres sit at ``origin + (index + 0.5) * cell``, as in the
viewer's nav kit.

The floor need not be one plane. Residual vertical drift of the capture makes it rise and fall
slowly across a large scene (SJT, old poses: +1.1 m over 24 minutes), so every height here is
measured from a local floor height per grid cell:

1. Each camera's floor is the dominant up-facing mesh height a plausible eye height below it.
   Where the mesh has none, the camera height gives it (eye height = the measured median).
2. Those camera floors become a smooth height field over the grid (normalised Gaussian
   convolution); up-facing mesh near that field refines it per cell, again smoothed.
3. Floor support is up-facing mesh within ``floor_band_m`` of the local floor; obstacles are any
   mesh between ``obstacle_low_m`` and ``obstacle_high_m`` above it, grown by the body radius.
4. The walk grid is support minus obstacles, plus the capture path widened by
   ``path_radius_m`` (a person walked there), reduced to one connected component holding every
   capture camera. Separate pieces are joined by narrow straight bridges; specks are dropped.

The viewer reads the heights as ``grid.floor`` (src/floor-height.ts in the web viewer).
"""

from __future__ import annotations

import base64
import dataclasses
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

# Longest subdivision of one triangle when sampling its surface (huge decimated triangles).
MAX_SUBDIVISIONS = 128


@dataclass(frozen=True)
class NavigationSettings:
    """Navigation and collider rules, metres unless noted. Config: ``[bundle.navigation]``."""

    # Camera floors: up-facing mesh within this radius of each camera, this far below its eye.
    floor_search_radius_m: float = 0.6
    eye_min_m: float = 0.9
    eye_max_m: float = 2.3
    min_floor_samples: int = 8
    # A camera floor this far from the median of its neighbours in capture order is not used.
    floor_outlier_m: float = 0.25
    floor_outlier_window: int = 15
    # Eye height for cameras without a mesh floor; 0 = the measured median.
    eye_height_m: float = 0.0
    # Smoothing of the camera-floor field, and of the mesh refinement on top of it.
    floor_smoothing_m: float = 1.5
    refine_band_m: float = 0.3
    refine_smoothing_m: float = 0.5
    # Classification against the local floor.
    min_up_normal: float = 0.7
    floor_band_m: float = 0.15
    obstacle_low_m: float = 0.3
    obstacle_high_m: float = 1.8
    body_radius_m: float = 0.2
    # Capture path: consecutive cameras closer than max_path_step_m are joined.
    path_radius_m: float = 0.4
    max_path_step_m: float = 1.5
    bridge_radius_m: float = 0.25
    # walkable.png: filled walk grid grown by this much (the viewer's off-map tolerance is 1.2 m).
    outline_margin_m: float = 1.2
    # Collider: mesh at body height this close to the capture path is removed.
    corridor_clear_radius_m: float = 0.25
    corridor_clear_low_m: float = 0.3
    corridor_clear_high_m: float = 2.0
    collider_max_triangles: int = 2_000_000
    # Start view: the first capture camera with this much clearance on the walk grid.
    start_clearance_m: float = 0.3
    start_look_ahead_m: float = 1.0

    @classmethod
    def from_config(cls, table: dict | None) -> NavigationSettings:
        """Settings from a config table; unknown keys and non-positive values are errors."""
        table = dict(table or {})
        fields = {f.name: f for f in dataclasses.fields(cls)}
        unknown = set(table) - set(fields)
        if unknown:
            raise ValueError(f"Unknown settings in [bundle.navigation]: {sorted(unknown)}")
        for key, value in table.items():
            integer = fields[key].type in ("int", int)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"bundle.navigation.{key} must be a number")
            if integer and type(value) is not int:
                raise ValueError(f"bundle.navigation.{key} must be an integer")
            if not np.isfinite(value) or value < 0 or (value == 0 and key != "eye_height_m"):
                raise ValueError(f"bundle.navigation.{key} must be positive")
        settings = cls(**table)
        if settings.eye_min_m >= settings.eye_max_m:
            raise ValueError("bundle.navigation.eye_min_m must be below eye_max_m")
        if settings.obstacle_low_m <= settings.floor_band_m:
            raise ValueError("bundle.navigation.obstacle_low_m must exceed floor_band_m")
        return settings


# ── Mesh sampling ─────────────────────────────────────────────────────────


def triangle_normals_z(triangles):
    """z component of each triangle's unit normal (0 for degenerate triangles)."""
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normal, axis=1)
    return np.divide(normal[:, 2], length, out=np.zeros(len(normal)), where=length > 1e-12)


def surface_samples(triangles, spacing):
    """Points on every triangle no more than about ``spacing`` apart, and each point's triangle.

    Triangles shorter than the spacing give their centroid; longer ones a barycentric lattice.
    """
    longest = np.max(np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2), axis=1)
    steps = np.clip(np.ceil(longest / spacing), 1, MAX_SUBDIVISIONS).astype(int)
    small = np.flatnonzero(steps == 1)
    points = [triangles[small].mean(axis=1)]
    owners = [small]
    for k in np.unique(steps[steps > 1]):
        index = np.flatnonzero(steps == k)
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
        keep = i + j <= k
        weights = np.column_stack([k - i[keep] - j[keep], i[keep], j[keep]]) / k
        points.append(np.einsum("mv,tvc->tmc", weights, triangles[index]).reshape(-1, 3))
        owners.append(np.repeat(index, len(weights)))
    return np.concatenate(points).astype(np.float32), np.concatenate(owners)


# ── Grid helpers ──────────────────────────────────────────────────────────


def cells_of(xy, origin, cell, shape):
    """[row, column] of floor points and whether they lie inside the grid."""
    ij = np.floor((np.asarray(xy)[:, :2] - origin) / cell).astype(np.int64)
    inside = (ij[:, 0] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[0])
    return ij[:, 1], ij[:, 0], inside


def floor_at(grid, xy):
    """Local floor z under floor points (x, y), bilinear between cell centres (as the viewer)."""
    floor = grid["floor"]
    ny, nx = floor.shape
    f = (np.asarray(xy, float)[:, :2] - grid["origin"]) / grid["cell"] - 0.5
    fx = np.clip(f[:, 0], 0, nx - 1)
    fy = np.clip(f[:, 1], 0, ny - 1)
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    x1, y1 = np.minimum(x0 + 1, nx - 1), np.minimum(y0 + 1, ny - 1)
    ax, ay = fx - x0, fy - y0
    low = floor[y0, x0] * (1 - ax) + floor[y0, x1] * ax
    high = floor[y1, x0] * (1 - ax) + floor[y1, x1] * ax
    return low * (1 - ay) + high * ay


def disk(mask, radius_cells):
    """Cells within ``radius_cells`` of a set cell (Euclidean)."""
    if not mask.any():
        return mask.copy()
    # A small tolerance: 1.2 m / 0.1 m is 11.999... in floating point.
    return ndimage.distance_transform_edt(~mask) <= radius_cells + 1e-6


def smooth_fill(values, weights, sigma_cells):
    """Normalised Gaussian convolution of weighted samples; empty areas take the nearest value."""
    numerator = ndimage.gaussian_filter(values * weights, sigma_cells, mode="nearest")
    denominator = ndimage.gaussian_filter(weights, sigma_cells, mode="nearest")
    known = denominator > 1e-4 * max(float(denominator.max()), 1e-12)
    out = np.where(known, numerator / np.maximum(denominator, 1e-12), 0.0)
    if known.any() and not known.all():
        _, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
        out = out[iy, ix]
    return out


def path_points(cameras_floor, max_step, spacing):
    """Dense floor points along the capture path: cameras, and joins between close neighbours."""
    xy = np.asarray(cameras_floor, float)[:, :2]
    points = [xy]
    for a, b in pairwise(xy):
        length = float(np.hypot(*(b - a)))
        if length <= max_step and length > spacing:
            t = np.linspace(0, 1, int(np.ceil(length / spacing)) + 1)[1:-1, None]
            points.append(a + t * (b - a))
    return np.concatenate(points)


def draw_points(shape, origin, cell, xy):
    mask = np.zeros(shape, bool)
    rows, cols, inside = cells_of(xy, origin, cell, shape)
    mask[rows[inside], cols[inside]] = True
    return mask


# ── Floor heights ─────────────────────────────────────────────────────────


def camera_floors(up_points, cameras_floor, settings):
    """Per camera: floor z (NaN where the mesh gives none) from up-facing mesh under it."""
    tree = cKDTree(up_points[:, :2])
    near = tree.query_ball_point(cameras_floor[:, :2], settings.floor_search_radius_m, workers=-1)
    floors = np.full(len(cameras_floor), np.nan)
    for i, (camera, index) in enumerate(zip(cameras_floor, near, strict=True)):
        if not index:
            continue
        z = up_points[index, 2]
        z = z[(z <= camera[2] - settings.eye_min_m) & (z >= camera[2] - settings.eye_max_m)]
        if len(z) < settings.min_floor_samples:
            continue
        # The densest 5 cm height band: the floor, not a table top or a stair edge.
        bins = np.arange(z.min(), z.max() + 0.1, 0.05)
        counts, edges = np.histogram(z, bins=bins)
        peak = int(counts.argmax())
        band = z[(z >= edges[peak] - 0.05) & (z <= edges[peak + 1] + 0.05)]
        floors[i] = float(np.median(band))
    # Drop floors far from their neighbours in capture order (a desk under the phone).
    window = settings.floor_outlier_window
    measured = np.flatnonzero(np.isfinite(floors))
    if len(measured) > 2:
        cleaned = floors.copy()
        for i in measured:
            near_i = measured[np.abs(measured - i) <= window]
            if abs(floors[i] - np.median(floors[near_i])) > settings.floor_outlier_m:
                cleaned[i] = np.nan
        floors = cleaned
    return floors


def floor_heights(shape, origin, cell, cameras_floor, camera_floor, eye, up_points, settings):
    """Local floor z per grid cell: camera floors smoothed, then refined by up-facing mesh."""
    xy = cameras_floor[:, :2]
    measured = np.isfinite(camera_floor)
    floors = np.where(measured, camera_floor, cameras_floor[:, 2] - eye)
    # A camera-height floor counts a quarter of a measured one: phone height varies by hand.
    weight = np.where(measured, 1.0, 0.25)
    rows, cols, inside = cells_of(xy, origin, cell, shape)
    values = np.zeros(shape)
    weights = np.zeros(shape)
    np.add.at(values, (rows[inside], cols[inside]), floors[inside] * weight[inside])
    np.add.at(weights, (rows[inside], cols[inside]), weight[inside])
    sums = np.divide(values, weights, out=np.zeros(shape), where=weights > 0)
    prior = smooth_fill(sums, weights, settings.floor_smoothing_m / cell)

    # Refine with the mesh: up-facing surfaces near the prior floor, per cell, smoothed residual.
    rows, cols, inside = cells_of(up_points, origin, cell, shape)
    z = up_points[inside, 2]
    rows, cols = rows[inside], cols[inside]
    near = np.abs(z - prior[rows, cols]) <= settings.refine_band_m
    flat = rows[near] * shape[1] + cols[near]
    count = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape)
    total = np.bincount(flat, weights=z[near], minlength=shape[0] * shape[1]).reshape(shape)
    mean = np.divide(total, count, out=np.zeros(shape), where=count > 0)
    residual = np.where(count > 0, mean - prior, 0.0)
    residual = smooth_fill(residual, (count > 0).astype(float), settings.refine_smoothing_m / cell)
    if not (count > 0).any():
        residual = np.zeros(shape)
    return (prior + residual).astype(np.float32)


# ── Walk grid ─────────────────────────────────────────────────────────────


def _segment_cells(shape, origin, cell, a, b, radius):
    length = float(np.hypot(*(np.asarray(b) - a)))
    t = np.linspace(0, 1, max(2, int(np.ceil(length / (cell / 4))) + 1))[:, None]
    return disk(draw_points(shape, origin, cell, a + t * (np.asarray(b) - a)), radius / cell)


def connect(walk, path, origin, cell, radius):
    """One component holding every path cell: others are bridged to the main one, specks dropped."""
    eight = np.ones((3, 3), bool)
    bridges = 0
    while True:
        labels, _ = ndimage.label(walk, structure=eight)
        held = np.unique(labels[path & walk])
        held = held[held > 0]
        if len(held) <= 1:
            break
        sizes = np.bincount(labels[path & walk], minlength=labels.max() + 1)
        main = int(np.argmax(sizes))
        distance, (iy, ix) = ndimage.distance_transform_edt(labels != main, return_indices=True)
        # The other component closest to the main one, joined at its nearest cells.
        others = np.isin(labels, held[held != main])
        rows, cols = np.nonzero(others)
        k = int(np.argmin(distance[rows, cols]))
        a = origin + (np.array([cols[k], rows[k]]) + 0.5) * cell
        b = origin + (np.array([ix[rows[k], cols[k]], iy[rows[k], cols[k]]]) + 0.5) * cell
        walk = walk | _segment_cells(walk.shape, origin, cell, a, b, radius)
        bridges += 1
    labels, _ = ndimage.label(walk, structure=eight)
    held = labels[path & walk]
    main = int(np.bincount(held[held > 0]).argmax()) if (held > 0).any() else 0
    return (labels == main) & walk, bridges


def navigation(vertices, faces, cameras_floor, cell=0.1, settings=None):
    """Walk grid with local floor heights from the mesh and the capture path (floor frame).

    ``cameras_floor`` holds camera centres in capture order. Returns the grid record arrays:
    ``origin``, ``cell``, ``walk``, ``clear`` (clearance in cells), ``rooms`` (zones),
    ``floor`` (local floor z per cell, metres), ``camera_floor`` (per camera, NaN where the mesh
    gave none), ``eye_height`` and ``bridges`` (joins made to connect the capture path).
    """
    settings = settings or NavigationSettings()
    vertices = np.asarray(vertices, float)
    cameras_floor = np.asarray(cameras_floor, float).reshape(-1, 3)
    lo = np.minimum(vertices[:, :2].min(0), cameras_floor[:, :2].min(0)) - 0.5
    hi = np.maximum(vertices[:, :2].max(0), cameras_floor[:, :2].max(0)) + 0.5
    nx, ny = np.ceil((hi - lo) / cell).astype(int) + 1
    if nx * ny > 16_000_000:
        raise ValueError("Navigation grid exceeds 16M cells; increase bundle.nav_cell")
    shape = (int(ny), int(nx))

    triangles = vertices.astype(np.float32)[np.asarray(faces)]
    up_triangle = triangle_normals_z(triangles) >= settings.min_up_normal
    points, owners = surface_samples(triangles, cell / 2)
    del triangles
    up = up_triangle[owners]
    up_points = points[up]

    camera_floor = camera_floors(up_points, cameras_floor, settings)
    measured = np.isfinite(camera_floor)
    if not measured.any():
        raise ValueError("No mesh-supported navigable floor at capture cameras")
    eye = settings.eye_height_m or float(
        np.median(cameras_floor[measured, 2] - camera_floor[measured])
    )
    floor = floor_heights(shape, lo, cell, cameras_floor, camera_floor, eye, up_points, settings)

    # Support and obstacles, each measured from the local floor under it.
    rows, cols, inside = cells_of(points, lo, cell, shape)
    rows, cols, up = rows[inside], cols[inside], up[inside]
    height = points[inside, 2] - floor[rows, cols]
    del points
    support = np.zeros(shape, bool)
    on_floor = up & (np.abs(height) <= settings.floor_band_m)
    support[rows[on_floor], cols[on_floor]] = True
    body = np.zeros(shape, bool)
    blocking = (height > settings.obstacle_low_m) & (height < settings.obstacle_high_m)
    body[rows[blocking], cols[blocking]] = True
    support = ndimage.binary_closing(support, iterations=2)
    body = disk(body, settings.body_radius_m / cell)

    # The capture path is walkable: a person walked there, whatever the mesh shows.
    dense = path_points(cameras_floor, settings.max_path_step_m, cell / 4)
    path = draw_points(shape, lo, cell, dense)
    cameras = draw_points(shape, lo, cell, cameras_floor)
    corridor = disk(path, settings.path_radius_m / cell)
    walk, bridges = connect(
        (support & ~body) | corridor, cameras, lo, cell, settings.bridge_radius_m
    )

    clearance = ndimage.distance_transform_edt(walk)
    cores, count = ndimage.label(clearance > max(2, 0.35 / cell))
    if not count:
        cores, count = ndimage.label(walk)
    # Flood room cores through free floor, but never through a wall.
    cost = np.uint8(255 - np.minimum(clearance * 20, 254))
    from skimage.segmentation import watershed

    labels = watershed(cost, cores.astype(np.int32), mask=walk)
    labels[~walk] = 0
    return {
        "origin": lo,
        "cell": cell,
        "walk": walk,
        "clear": np.clip(clearance, 0, 255).astype(np.uint8),
        "rooms": labels,
        "floor": floor,
        "floor_smoothing_m": np.float64(settings.floor_smoothing_m),
        "camera_floor": camera_floor.astype(np.float32),
        "eye_height": np.float64(eye),
        "bridges": np.int64(bridges),
    }


def floor_record(grid):
    """The viewer's ``grid.floor``: int16 centimetres of floor z per cell, row-major, base64."""
    centimetres = np.clip(np.round(np.asarray(grid["floor"], float) * 100), -32768, 32767)
    return {
        "units": "centimetres of floor-frame z (metres x 100)",
        "encoding": "int16-le-base64",
        "smoothing_m": float(grid.get("floor_smoothing_m", 0.0)),
        "b64": base64.b64encode(centimetres.astype("<i2").tobytes()).decode(),
    }


def outline(walk, cell, margin_m):
    """walkable.png content: the walk grid with holes filled, grown by ``margin_m``."""
    return disk(ndimage.binary_fill_holes(walk), margin_m / cell)


# ── Collider ──────────────────────────────────────────────────────────────


def _corridor_hits(triangles, grid, tree, settings):
    """Triangles at body height within the corridor-clear radius of the capture path."""
    flat = triangles.reshape(-1, 3)
    height = (flat[:, 2] - floor_at(grid, flat)).reshape(-1, 3)
    band = (height.max(1) >= settings.corridor_clear_low_m) & (
        height.min(1) <= settings.corridor_clear_high_m
    )
    index = np.flatnonzero(band)
    if not len(index):
        return np.zeros(len(triangles), bool)
    radius = settings.corridor_clear_radius_m
    # Points on each triangle no more than 6 cm apart, so a large (decimated) triangle whose
    # vertices lie outside the radius but whose surface passes the path is still caught.
    points, owners = surface_samples(triangles[index], 0.06)
    distance, _ = tree.query(points[:, :2], distance_upper_bound=radius + 1e-6, workers=-1)
    near = np.zeros(len(index), bool)
    near[owners[distance <= radius]] = True
    hits = np.zeros(len(triangles), bool)
    hits[index[near]] = True
    return hits


def _decimate(vertices, faces, target):
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(vertices, float)),
        o3d.utility.Vector3iVector(np.asarray(faces, np.int32)),
    )
    mesh.remove_unreferenced_vertices()
    mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=int(target))
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    return np.asarray(mesh.vertices), np.asarray(mesh.triangles)


def _floor_quads(grid, missing):
    """Two up-facing triangles per missing cell at the local floor, on a shared corner lattice."""
    floor = grid["floor"].astype(float)
    ny, nx = floor.shape
    padded = np.pad(floor, 1, mode="edge")
    corners = (padded[:-1, :-1] + padded[:-1, 1:] + padded[1:, :-1] + padded[1:, 1:]) / 4
    rows, cols = np.nonzero(missing)
    corner_id = np.full((ny + 1, nx + 1), -1, np.int64)
    used = np.zeros((ny + 1, nx + 1), bool)
    for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
        used[rows + dr, cols + dc] = True
    cy, cx = np.nonzero(used)
    corner_id[cy, cx] = np.arange(len(cy))
    origin, cell = np.asarray(grid["origin"], float), float(grid["cell"])
    vertices = np.column_stack([origin[0] + cx * cell, origin[1] + cy * cell, corners[cy, cx]])
    a, b = corner_id[rows, cols], corner_id[rows, cols + 1]
    c, d = corner_id[rows + 1, cols + 1], corner_id[rows + 1, cols]
    # Counter-clockwise seen from above: normals face +z.
    faces = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    return vertices, faces


def floor_supported(vertices, faces, grid, settings):
    """Grid cells fully covered by up-facing mesh within ``floor_band_m`` of the local floor.

    Coverage is checked on a half-cell raster: a cell counts only when all four of its quarters
    hold floor, so cracks and small holes inside a cell still get a floor quad.
    """
    triangles = np.asarray(vertices, np.float32)[np.asarray(faces)]
    up = triangle_normals_z(triangles) >= settings.min_up_normal
    cell = grid["cell"]
    points, _ = surface_samples(triangles[up], cell / 4)
    del triangles
    shape = grid["walk"].shape
    half = (shape[0] * 2, shape[1] * 2)
    rows, cols, inside = cells_of(points, grid["origin"], cell / 2, half)
    points = points[inside]
    near = np.abs(points[:, 2] - floor_at(grid, points)) <= settings.floor_band_m
    quarters = np.zeros(half, bool)
    quarters[rows[inside][near], cols[inside][near]] = True
    return quarters.reshape(shape[0], 2, shape[1], 2).all(axis=(1, 3))


def collider_mesh(vertices, faces, grid, cameras_floor, settings=None, logger=None):
    """Navigation collider (floor frame): the mesh with the capture corridor cleared at body
    height, decimated, plus floor quads wherever the walk grid lacks mesh floor support.

    The quads are placed after decimation (which can open small holes); their number is
    estimated beforehand to leave room in the triangle budget, and the mesh is decimated
    again in the rare case the estimate was short. Returns (vertices float32, faces uint32, stats).
    """
    settings = settings or NavigationSettings()
    budget = settings.collider_max_triangles
    vertices = np.asarray(vertices, np.float32)
    faces = np.asarray(faces, np.int64)
    tree = cKDTree(path_points(cameras_floor, settings.max_path_step_m, 0.02))
    stats = {"input_triangles": len(faces)}

    hits = _corridor_hits(vertices[faces], grid, tree, settings)
    faces = faces[~hits]
    stats["corridor_removed"] = int(hits.sum())
    estimate = 2 * int((grid["walk"] & ~floor_supported(vertices, faces, grid, settings)).sum())
    # Room for the floor quads: the estimate plus half again and 0.5 % of the budget.
    target = budget - int(1.5 * estimate) - budget // 200

    for _ in range(3):
        if target < 4:
            raise ValueError("collider_max_triangles leaves no room for the mesh and floor quads")
        if len(faces) > target:
            if logger:
                logger.info(
                    "decimating collider %s -> %s triangles", f"{len(faces):,}", f"{target:,}"
                )
            vertices, faces = _decimate(vertices, faces, target)
            vertices = vertices.astype(np.float32)
            faces = faces.astype(np.int64)
            # Decimation can stretch triangles back into the corridor.
            again = _corridor_hits(vertices[faces], grid, tree, settings)
            faces = faces[~again]
            stats["corridor_removed_after_decimation"] = int(again.sum())
        missing = grid["walk"] & ~floor_supported(vertices, faces, grid, settings)
        if len(faces) + 2 * int(missing.sum()) <= budget:
            break
        target = budget - 2 * int(missing.sum()) - budget // 200
    else:
        raise ValueError("could not fit the collider and its floor quads in the triangle budget")
    stats["mesh_triangles"] = len(faces)

    quad_vertices, quad_faces = _floor_quads(grid, missing)
    stats["floor_quad_cells"] = int(missing.sum())
    out_vertices = np.concatenate([vertices, quad_vertices.astype(np.float32)])
    out_faces = np.concatenate([faces, quad_faces + len(vertices)]).astype(np.uint32)
    stats["triangles"] = len(out_faces)
    return out_vertices, out_faces, stats


def navigation_provenance(grid):
    """One line for ``nav_bundle.json`` provenance: how the walk grid was made."""
    local = "local floor heights from up-facing mesh under the capture cameras"
    return (
        f"{local}; walk grid joined to the capture path ({int(grid.get('bridges', 0))} bridges)"
        if "floor" in grid
        else "single floor plane z = 0 (old navigation.npz)"
    )


def collider_record(stats, settings):
    """``collider.json``: what the collider holds and the rules that made it."""
    return {
        "source": "independent RGB-D TSDF mesh",
        "frame": "floor metres z up",
        "faces": stats["triangles"],
        "stats": stats,
        "rule": (
            f"mesh at {settings.corridor_clear_low_m}-{settings.corridor_clear_high_m} m above "
            f"the local floor within {settings.corridor_clear_radius_m} m of the capture path "
            f"removed; quadric-decimated to <= {settings.collider_max_triangles:,} triangles; "
            "floor quads at the local floor where the walk grid has no mesh floor"
        ),
    }


# ── Start view ────────────────────────────────────────────────────────────


def walking_eye_height(grid):
    """Eye height for walking in the viewer: the capture's measured median, kept in 1.2-1.8 m."""
    return float(np.clip(float(grid.get("eye_height", 1.5)), 1.2, 1.8))


def start_view(grid, cameras_floor, viewer_from_floor, settings=None):
    """The first capture camera on the walk grid with clearance, facing along the capture path.

    Returns ``index`` (camera), ``xy_m`` (floor), and the viewer's ``meta.start``: eye
    ``position`` and level ``look`` direction in viewer space.
    """
    settings = settings or NavigationSettings()
    cameras = np.asarray(cameras_floor, float)
    rows, cols, inside = cells_of(cameras, grid["origin"], grid["cell"], grid["walk"].shape)
    clear = np.zeros(len(cameras))
    on = inside.copy()
    on[inside] = grid["walk"][rows[inside], cols[inside]]
    clear[on] = grid["clear"][rows[on], cols[on]] * grid["cell"]
    good = np.flatnonzero(on & (clear >= settings.start_clearance_m))
    index = int(good[0]) if len(good) else int(np.argmax(clear))
    origin = cameras[index, :2]
    ahead = np.hypot(*(cameras[index:, :2] - origin).T)
    later = np.flatnonzero(ahead >= settings.start_look_ahead_m)
    direction = cameras[index + later[0], :2] - origin if len(later) else np.array([1.0, 0.0])
    direction = direction / np.linalg.norm(direction)
    eye = walking_eye_height(grid)
    floor_z = float(floor_at(grid, origin[None])[0])
    matrix = np.asarray(viewer_from_floor, float).reshape(4, 4)
    position = matrix @ np.array([origin[0], origin[1], floor_z + eye, 1.0])
    look = matrix[:3, :3] @ np.array([direction[0], direction[1], 0.0])
    return {
        "index": index,
        "xy_m": origin.tolist(),
        "position": position[:3].tolist(),
        "look": (look / np.linalg.norm(look)).tolist(),
        "eye_height_m": eye,
        "rule": (
            f"first capture camera on the walk grid with >= {settings.start_clearance_m} m "
            "clearance, at eye height over the local floor, facing along the capture path"
        ),
    }
