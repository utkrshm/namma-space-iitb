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


def navigation(vertices, faces, cameras_floor, cell=0.1):
    """Rasterize floor support and body-band obstacles from the independent mesh."""
    from tqdm import tqdm

    lo = np.minimum(vertices[:, :2].min(0), cameras_floor[:, :2].min(0)) - 0.5
    hi = np.maximum(vertices[:, :2].max(0), cameras_floor[:, :2].max(0)) + 0.5
    nx, ny = np.ceil((hi - lo) / cell).astype(int) + 1
    if nx * ny > 16_000_000:
        raise ValueError("Navigation grid exceeds 16M cells; increase bundle.nav_cell")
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
    body = ndimage.binary_dilation(np.array(body_image), iterations=max(1, round(0.2 / cell)))
    walk = support & ~body
    # Retain only observed components, not unrelated surfaces beyond the capture.
    components, _ = ndimage.label(walk)
    ij = np.clip(((cameras_floor[:, :2] - lo) / cell).astype(int), 0, [nx - 1, ny - 1])
    observed = np.unique(components[ij[:, 1], ij[:, 0]])
    # Capture centers can lie in small reconstruction holes or the obstacle
    # safety margin. Use the viewer's bounded 1m snap policy to associate them
    # with existing free floor; never manufacture support or clear obstacles.
    if walk.any():
        distances, nearest = ndimage.distance_transform_edt(~walk, return_indices=True)
        cy, cx = ij[:, 1], ij[:, 0]
        close = distances[cy, cx] * cell <= 1.0
        observed = np.union1d(
            observed, components[nearest[0, cy[close], cx[close]], nearest[1, cy[close], cx[close]]]
        )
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
    }


def grid_record(grid):
    return {
        "origin_xy": grid["origin"].tolist(),
        "cell": float(grid["cell"]),
        "ny": int(grid["walk"].shape[0]),
        "nx": int(grid["walk"].shape[1]),
        "params": {"snap_limit": 1.0, "clearance_weight": 1.0, "clearance_preferred": 0.4},
        "encoding": "base64",
        "clear_b64": base64.b64encode(grid["clear"].tobytes()).decode(),
    }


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
