"""Shared world → floor → viewer contract, derived only from RGB-D geometry.

Floor is z-up in estimated metres; viewer is (x,z,-y)/1.5. No plane fitting.
The single saved frame is reused by labels, meshes, cameras and the runtime splat.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ALIGNED_TO_VIEWER = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def read_mesh(path):
    from plyfile import PlyData

    ply = PlyData.read(path)
    v = ply["vertex"].data
    xyz = np.column_stack([v[k] for k in ("x", "y", "z")]).astype(float)
    raw_faces = ply["face"].data["vertex_indices"]
    # Fixed-size PLY face lists are exposed as an object array by some plyfile
    # versions. Stack in NumPy rather than building millions of Python lists.
    if raw_faces.dtype == object:
        try:
            faces = np.stack(raw_faces).astype(np.int32, copy=False)
        except (ValueError, TypeError) as exc:
            raise ValueError("RGB-D mesh must contain fixed three-vertex triangles") from exc
    else:
        faces = np.asarray(raw_faces, dtype=np.int32)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("RGB-D mesh must contain fixed three-vertex triangles")
    colors = (
        np.column_stack([v[k] for k in ("red", "green", "blue")])
        if "red" in v.dtype.names
        else np.full(xyz.shape, 180, np.uint8)
    )
    if not len(xyz) or not len(faces) or not np.isfinite(xyz).all():
        raise ValueError("RGB-D mesh must contain finite vertices and triangles")
    if faces.min() < 0 or faces.max() >= len(xyz):
        raise ValueError("RGB-D mesh contains an out-of-range triangle vertex index")
    return xyz, faces, colors


def transform(points, matrix):
    matrix = np.asarray(matrix, float).reshape(4, 4)
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def estimate_frame(cameras, points):
    """Camera up plus the densest below-camera height band; not a fitted plane."""
    poses = np.array([np.linalg.inv(c.world_to_camera) for c in cameras])
    up = -np.median(poses[:, :3, 1], axis=0)
    norm = np.linalg.norm(up)
    if norm < 1e-6:
        raise ValueError("Camera up directions disagree; cannot establish floor frame")
    up /= norm
    centers = poses[:, :3, 3]
    reference = np.median(centers, axis=0)
    heights = (points - reference) @ up
    camera_heights = (centers - reference) @ up
    below = heights[
        (heights < np.percentile(camera_heights, 10) - 1e-4)
        & (heights >= np.percentile(heights, 0.5))
    ]
    if len(below) < 3 or np.ptp(below) < 1e-8:
        below = heights[heights < np.median(camera_heights)]
    if not len(below):
        raise ValueError("RGB-D geometry contains no surfaces below the cameras")
    hist, edges = np.histogram(below, bins=min(200, max(8, len(below) // 10)))
    peak = int(hist.argmax())
    floor = float(np.median(below[(below >= edges[peak]) & (below <= edges[peak + 1])]))
    height = float(np.median(camera_heights) - floor)
    if height <= 1e-6:
        raise ValueError("Invalid camera height above floor")
    seed = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = seed - seed.dot(up) * up
    x /= np.linalg.norm(x)
    rotation = np.stack([x, np.cross(up, x), up])
    origin = reference + floor * up
    unit = 1.5 / height
    floor_matrix = np.eye(4)
    floor_matrix[:3, :3] = rotation * unit
    floor_matrix[:3, 3] = -unit * rotation @ origin
    viewer_from_floor = np.eye(4)
    viewer_from_floor[:3, :3] = ALIGNED_TO_VIEWER / 1.5
    return {
        "rotation": rotation.tolist(),
        "origin": origin.tolist(),
        "metres_per_unit": unit,
        "camera_height_world_units": height,
        "source": "RGB-D mesh height distribution + median camera up; no plane fitting",
        "floor_from_world": floor_matrix.tolist(),
        "viewer_from_floor": viewer_from_floor.reshape(-1).tolist(),
        "viewer_from_world": (viewer_from_floor @ floor_matrix).reshape(-1).tolist(),
    }


EYE_HEIGHT_M = 1.5
# Local floor search band around the camera-derived reference floor (camera height - eye height).
# Above: small, so beds and table tops are never taken as floor. Below: room for a camera held
# high and for tiers lower than the aisle the capture walked.
FLOOR_ABOVE_REFERENCE_M = 0.25
FLOOR_BELOW_REFERENCE_M = 0.6
# Surfaces up to this far above the local floor are steps, not obstacles.
STEP_M = 0.25
# Neighbouring floor cells further apart in height than this are different levels (a bed, a
# table top, a stage edge): walkable only if reached by smaller steps from the capture path.
LEVEL_CUT_M = 0.35
# floor_mode "auto" uses local floors when the floor under the path spans more than this.
LOCAL_FLOOR_SPREAD_M = 0.5
BODY_TOP_M = 1.8
# Collider: mesh pieces whose lowest point is this far above the floor float (depth floaters).
FLOATING_LIFT_M = 1.0
# Smoothing of the floor heights the viewer walks on (tier steps become a slope).
FLOOR_SMOOTHING_M = 0.3
# The start view's floor level: within this of the lowest floor (2nd percentile); the start
# keeps at least START_EDGE_M from that level's edge.
START_LEVEL_BAND_M = 0.3
START_EDGE_M = 1.0


def _surface_samples(triangles, spacing, rng):
    """Points spread over each triangle, at least one per triangle (its centroid)."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    count = np.clip(np.ceil(area / spacing**2), 1, 400).astype(int)
    index = np.repeat(np.arange(len(triangles)), count)
    first = np.r_[0, np.cumsum(count)[:-1]]
    u, v = rng.random(len(index)), rng.random(len(index))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    # The first sample of every triangle is its centroid, so small triangles are never missed.
    u[first], v[first] = 1 / 3, 1 / 3
    points = a[index] + u[:, None] * (b - a)[index] + v[:, None] * (c - a)[index]
    return points, index


def horizontal_samples(vertices, faces, cell):
    """Points on near-horizontal mesh triangles (within 30 degrees of level), cell/2 apart."""
    triangles = vertices[faces]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normal, axis=1)
    horizontal = np.abs(normal[:, 2]) >= np.cos(np.radians(30)) * np.maximum(length, 1e-12)
    return _surface_samples(triangles[horizontal], cell / 2, np.random.default_rng(0))[0]


def choose_floor_mode(vertices, faces, cameras_floor, cell=0.1):
    """'local' when the floor under the capture path spans more than LOCAL_FLOOR_SPREAD_M
    (10th to 90th percentile), e.g. tiered seating; otherwise 'plane'."""
    under = camera_floor_heights(horizontal_samples(vertices, faces, cell), cameras_floor)
    spread = float(np.percentile(under, 90) - np.percentile(under, 10))
    mode = "local" if spread > LOCAL_FLOOR_SPREAD_M else "plane"
    print(f"floor under the capture path spans {spread:.2f} m: floor_mode {mode}")
    return mode


def camera_floor_heights(horizontal_points, cameras_floor, radius=0.3):
    """Floor height under each camera: the lowest near-horizontal surface below it.

    The lowest, not the highest: a camera passing over a table or bed still sees the floor
    around it within the radius.

    Cameras with no surface below, or an implausible gap, take the median gap; the result is
    median-filtered along the path so one frame over a seat or table does not move the floor.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(horizontal_points[:, :2])
    gap = np.full(len(cameras_floor), np.nan)
    for i, camera in enumerate(cameras_floor):
        z = horizontal_points[tree.query_ball_point(camera[:2], radius), 2]
        z = z[z < camera[2] - 0.3]
        if len(z):
            gap[i] = camera[2] - z.min()
    typical = np.nanmedian(gap) if np.isfinite(gap).any() else EYE_HEIGHT_M
    gap[~np.isfinite(gap) | (np.abs(gap - typical) > 0.8)] = typical
    gap = ndimage.median_filter(gap, size=9, mode="nearest")
    print(f"camera height above the floor below it: median {typical:.2f} m")
    return cameras_floor[:, 2] - gap


def local_floor_heights(vertices, faces, cameras_floor, lo, shape, cell):
    """Per-cell floor height (floor metres, z up) for floors that are not one plane.

    Tiered seating, ramps and split levels: the reference floor under each camera is the
    surface measured just below it (``camera_floor_heights``), spread to every cell from the
    nearest cameras. The local
    floor of a cell is the lowest near-horizontal mesh surface within a band around that
    reference. Cells with no such surface are NaN (no floor support).
    """
    from scipy.spatial import cKDTree

    ny, nx = shape
    points = horizontal_samples(vertices, faces, cell)
    under = camera_floor_heights(points, cameras_floor)
    # Reference floor: inverse-distance mean of the 8 nearest cameras' measured floor.
    gx, gy = np.meshgrid((np.arange(nx) + 0.5) * cell + lo[0], (np.arange(ny) + 0.5) * cell + lo[1])
    centres = np.column_stack([gx.ravel(), gy.ravel()])
    k = min(8, len(cameras_floor))
    distance, nearest = cKDTree(cameras_floor[:, :2]).query(centres, k=k)
    distance, nearest = distance.reshape(len(centres), k), nearest.reshape(len(centres), k)
    weight = 1 / np.maximum(distance, 0.25) ** 2
    reference = (weight * under[nearest]).sum(1) / weight.sum(1)
    reference = reference.reshape(ny, nx)

    ij = ((points[:, :2] - lo) / cell).astype(int)
    inside = (ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)
    points, ij = points[inside], ij[inside]
    ref = reference[ij[:, 1], ij[:, 0]]
    keep = (points[:, 2] >= ref - FLOOR_BELOW_REFERENCE_M) & (
        points[:, 2] <= ref + FLOOR_ABOVE_REFERENCE_M
    )
    floor = np.full(ny * nx, np.inf)
    np.minimum.at(floor, ij[keep, 1] * nx + ij[keep, 0], points[keep, 2])
    floor = floor.reshape(ny, nx)
    floor[~np.isfinite(floor)] = np.nan
    return floor, reference, under


def navigation(vertices, faces, cameras_floor, cell=0.1, floor_mode="auto"):
    """Rasterize floor support and body-band obstacles from the independent mesh.

    floor_mode "plane": one floor at z = 0 (the estimated frame's floor). "local": each cell's
    own floor height (``local_floor_heights``), for tiered or split-level spaces; obstacles are
    measured from that local floor. "auto" (default): ``choose_floor_mode``. Every mode returns
    the same grid contract, plus "floor" (per-cell floor height in metres, NaN where none).
    """
    from tqdm import tqdm

    if floor_mode not in ("auto", "plane", "local"):
        raise ValueError(f"Unknown bundle.floor_mode {floor_mode!r}; use auto, plane or local")
    if floor_mode == "auto":
        floor_mode = choose_floor_mode(vertices, faces, cameras_floor, cell)
    lo = np.minimum(vertices[:, :2].min(0), cameras_floor[:, :2].min(0)) - 0.5
    hi = np.maximum(vertices[:, :2].max(0), cameras_floor[:, :2].max(0)) + 0.5
    nx, ny = np.ceil((hi - lo) / cell).astype(int) + 1
    if nx * ny > 16_000_000:
        raise ValueError("Navigation grid exceeds 16M cells; increase bundle.nav_cell")
    if floor_mode == "local":
        support, body, floor, under, surface = _local_support_and_body(
            vertices, faces, cameras_floor, lo, (int(ny), int(nx)), cell
        )
        grid = _finish_navigation(support, body, floor, cameras_floor, lo, cell, under)
        # For the viewer (collision, walking) and the start view: the floor everywhere, and
        # the floor measured under each camera.
        grid["surface"] = surface.astype(np.float32)
        grid["camera_floor"] = under.astype(np.float32)
        return grid
    floor_image = Image.new("1", (int(nx), int(ny)))
    body_image = Image.new("1", (int(nx), int(ny)))
    floor_draw, body_draw = ImageDraw.Draw(floor_image), ImageDraw.Draw(body_image)
    triangles = vertices[faces]
    z_min = triangles[:, :, 2].min(axis=1)
    z_max = triangles[:, :, 2].max(axis=1)
    floor_indices = np.flatnonzero((z_max < 0.3) & (z_min > -0.3))
    body_indices = np.flatnonzero(
        (z_max > 0.15) & (z_min < 1.8) & ~((z_max < 0.3) & (z_min > -0.3))
    )
    candidates = np.unique(np.concatenate((floor_indices, body_indices)))
    print(f"navigation rasterizing {len(candidates):,}/{len(faces):,} candidate triangles")
    floor_set, body_set = np.zeros(len(faces), dtype=bool), np.zeros(len(faces), dtype=bool)
    floor_set[floor_indices], body_set[body_indices] = True, True
    for index in tqdm(candidates, desc="Navigation polygons", unit="triangle"):
        tri = triangles[index]
        polygon = [tuple(p) for p in ((tri[:, :2] - lo) / cell).tolist()]
        if floor_set[index]:
            floor_draw.polygon(polygon, fill=1)
        elif body_set[index]:
            body_draw.polygon(polygon, fill=1)
    support = ndimage.binary_closing(np.array(floor_image), iterations=2)
    floor = np.where(support, 0.0, np.nan)
    return _finish_navigation(support, np.array(body_image), floor, cameras_floor, lo, cell)


def _local_support_and_body(vertices, faces, cameras_floor, lo, shape, cell):
    """Floor support, body-band obstacles and floor heights measured from each cell's floor."""
    ny, nx = shape
    floor, _, under = local_floor_heights(vertices, faces, cameras_floor, lo, shape, cell)
    support = ndimage.binary_closing(np.isfinite(floor), iterations=2)
    # Holes the closing filled take the nearest measured floor height.
    _, nearest = ndimage.distance_transform_edt(~np.isfinite(floor), return_indices=True)
    filled = floor[nearest[0], nearest[1]]
    floor = np.where(support, filled, np.nan)
    # Mark the upper cell of every jump between levels, so raised surfaces (beds, table tops)
    # become separate components; _finish_navigation keeps only those the capture walked on.
    level = np.where(support, filled, -np.inf)
    edge = np.zeros_like(support)
    for axis in (0, 1):
        for shift in (1, -1):
            other = np.roll(level, shift, axis=axis)
            with np.errstate(invalid="ignore"):
                edge |= support & np.isfinite(other) & (level - other > LEVEL_CUT_M)
    support &= ~edge

    points, _ = _surface_samples(vertices[faces], cell / 2, np.random.default_rng(1))
    ij = ((points[:, :2] - lo) / cell).astype(int)
    inside = (ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)
    points, ij = points[inside], ij[inside]
    base = filled[ij[:, 1], ij[:, 0]]
    rise = points[:, 2] - base
    blocked = np.isfinite(base) & (rise > STEP_M) & (rise < BODY_TOP_M)
    body = np.zeros(ny * nx, bool)
    body[ij[blocked, 1] * nx + ij[blocked, 0]] = True
    print(
        f"local floor: {int(support.sum()):,} supported cells, heights "
        f"{np.nanmin(floor):.2f}..{np.nanmax(floor):.2f} m"
    )
    return support, body.reshape(ny, nx), floor, under, filled


def _finish_navigation(support, body_mask, floor, cameras_floor, lo, cell, camera_floor=None):
    """Walkable floor = support minus dilated obstacles, kept where the capture walked.

    With ``camera_floor`` (local floors), a camera only claims floor at its own level, so a bed
    or table top next to the path is not kept because a camera passed beside it.
    """
    ny, nx = support.shape
    body = ndimage.binary_dilation(body_mask, iterations=max(1, round(0.2 / cell)))
    walk = support & ~body
    # Retain only observed components, not unrelated surfaces beyond the capture.
    components, _ = ndimage.label(walk)
    ij = np.clip(((cameras_floor[:, :2] - lo) / cell).astype(int), 0, [nx - 1, ny - 1])

    def same_level(rows, cols, cameras):
        if camera_floor is None:
            return np.ones(len(rows), bool)
        return np.abs(floor[rows, cols] - camera_floor[cameras]) <= LEVEL_CUT_M

    here = same_level(ij[:, 1], ij[:, 0], np.arange(len(ij)))
    observed = np.unique(components[ij[here, 1], ij[here, 0]])
    # Capture centers can lie in small reconstruction holes or the obstacle
    # safety margin. Use the viewer's bounded 1m snap policy to associate them
    # with existing free floor; never manufacture support or clear obstacles.
    if walk.any():
        distances, nearest = ndimage.distance_transform_edt(~walk, return_indices=True)
        cy, cx = ij[:, 1], ij[:, 0]
        close = np.flatnonzero(distances[cy, cx] * cell <= 1.0)
        rows, cols = nearest[0, cy[close], cx[close]], nearest[1, cy[close], cx[close]]
        level = same_level(rows, cols, close)
        observed = np.union1d(observed, components[rows[level], cols[level]])
    walk &= np.isin(components, observed[observed > 0])
    if not walk.any():
        raise ValueError("No mesh-supported navigable floor at capture cameras")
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
        "floor": np.where(walk, floor, np.nan).astype(np.float32),
    }


def grid_record(grid):
    record = {
        "origin_xy": grid["origin"].tolist(),
        "cell": float(grid["cell"]),
        "ny": int(grid["walk"].shape[0]),
        "nx": int(grid["walk"].shape[1]),
        "params": {"snap_limit": 1.0, "clearance_weight": 1.0, "clearance_preferred": 0.4},
        "encoding": "base64",
        "clear_b64": base64.b64encode(grid["clear"].tobytes()).decode(),
    }
    if "surface" in grid:
        record["floor"] = floor_record(grid["surface"], float(grid["cell"]))
    return record


def floor_record(surface, cell, smoothing_m=FLOOR_SMOOTHING_M):
    """Local floor heights for the viewer: smoothed so walking climbs tiers as a slope.

    Row-major like ``clear`` (row = floor y, column = floor x, cell centres), int16 centimetres
    of floor-frame z, little-endian, base64.
    """
    smooth = ndimage.gaussian_filter(surface.astype(np.float64), smoothing_m / cell)
    centimetres = np.clip(np.round(smooth * 100), -32768, 32767).astype("<i2")
    return {
        "units": "centimetres, floor frame z",
        "encoding": "int16-le-base64",
        "smoothing_m": smoothing_m,
        "b64": base64.b64encode(centimetres.tobytes()).decode(),
    }


def start_view(grid, cameras_floor):
    """Start view for local floors: lowest floor, in front of the tiers, where the capture stood.

    The lowest floor level (walkable cells within START_LEVEL_BAND_M of the 2nd-percentile
    floor), its largest connected part, cells at least START_EDGE_M from that part's edge (away
    from the stage edge, the front row and walls), and there the cell with the most capture cameras
    on that level within 1.5 m: the best observed open floor. Splat density is not used: it peaks
    at objects (a lectern, the stage front), not on open floor. Returns the floor point (x, y, z),
    a unit level direction (x, y) toward the higher floor, and the eye height (the median camera
    height over the floor measured below it). See docs/PLANS.md (2026-12-14).
    """
    from scipy.spatial import cKDTree

    walk, floor, cell, lo = grid["walk"], grid["surface"], float(grid["cell"]), grid["origin"]
    lowest = np.percentile(floor[walk], 2) + START_LEVEL_BAND_M
    level = walk & (floor <= lowest)
    parts, count = ndimage.label(level)
    if not count:
        raise ValueError("No lowest floor level for the start view")
    largest = parts == 1 + np.argmax(ndimage.sum(level, parts, range(1, count + 1)))
    inside = ndimage.distance_transform_edt(largest) * cell
    rows, cols = np.nonzero(largest & (inside >= min(START_EDGE_M, 0.5 * inside.max())))
    centres = np.column_stack([lo[0] + (cols + 0.5) * cell, lo[1] + (rows + 0.5) * cell])

    on_level = grid["camera_floor"] <= lowest
    if not on_level.any():
        on_level[:] = True
    nearby = cKDTree(cameras_floor[on_level, :2]).query_ball_point(centres, 1.5)
    seen = np.array([len(n) for n in nearby])
    best = np.argmax(seen)
    row, col = rows[best], cols[best]
    start = np.array([*centres[best], floor[row, col]])

    higher = walk & (floor > start[2] + 0.5)
    target = grid_centroid(higher if higher.any() else walk, lo, cell)
    look = target - start[:2]
    look = look / max(np.linalg.norm(look), 1e-9)
    eye = float(np.median(cameras_floor[:, 2] - grid["camera_floor"]))
    print(
        f"start view: floor ({start[0]:.2f}, {start[1]:.2f}) at {start[2]:.2f} m, "
        f"{seen[best]} capture cameras within 1.5 m, {inside[row, col]:.1f} m from the level's "
        f"edge, eye {eye:.2f} m"
    )
    return start, look, eye


def floating_faces(vertices, faces, grid, lift_m=FLOATING_LIFT_M):
    """Faces of mesh pieces that float: not the largest connected piece, lowest point over lift_m.

    ``vertices`` in floor metres. The floor under each vertex is the grid's local floor
    (``surface``) when there is one, else the floor plane z = 0. Such pieces touch neither the floor
    nor the main structure; they are depth floaters, and in the collider they act as invisible walls
    at head height. Returns a boolean mask over faces.
    """
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    n = len(vertices)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    graph = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    count, label = connected_components(graph, directed=False)
    if "surface" in grid:
        ny, nx = grid["surface"].shape
        ij = np.clip(
            ((vertices[:, :2] - grid["origin"]) / grid["cell"]).astype(int), 0, [nx - 1, ny - 1]
        )
        rise = vertices[:, 2] - grid["surface"][ij[:, 1], ij[:, 0]]
    else:
        rise = vertices[:, 2]
    lowest = ndimage.minimum(rise, label, np.arange(count))
    size = np.bincount(label[faces[:, 0]], minlength=count)
    floating = lowest > lift_m
    floating[np.argmax(size)] = False
    return floating[label[faces[:, 0]]]


def grid_centroid(walk, lo, cell):
    rows, cols = np.nonzero(walk)
    return np.array([lo[0] + (cols.mean() + 0.5) * cell, lo[1] + (rows.mean() + 0.5) * cell])


def room_records(grid):
    import cv2

    records = []
    for number in np.unique(grid["rooms"]):
        if not number:
            continue
        mask = grid["rooms"] == number
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contour = max(contours, key=cv2.contourArea)
        polygon = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2)
        if len(polygon) < 3:
            continue
        polygon = (polygon + 0.5) * grid["cell"] + grid["origin"]
        iy, ix = np.unravel_index(
            np.argmax(np.where(mask, grid["clear"].astype(np.int16), -1)), mask.shape
        )
        center = (np.array([ix, iy]) + 0.5) * grid["cell"] + grid["origin"]
        records.append(
            {
                "id": f"room-{number}",
                "label": "unknown",
                "aliases": [],
                "confidence": 0.0,
                "polygon_m": polygon.tolist(),
                "area_m2": float(mask.sum() * grid["cell"] ** 2),
                "centre_m": center.tolist(),
                "standing_point": {"xy_m": center.tolist()},
                "route_from_start": None,
                "pois": [],
                "room_images": [],
            }
        )
    return records


def save_geometry(output: Path, frame, grid):
    (output / "scene_frame.json").write_text(json.dumps(frame, indent=2) + "\n")
    np.savez_compressed(output / "navigation.npz", **grid)
