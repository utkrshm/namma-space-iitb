"""Render aligned splat/mesh comparisons from an existing Spacegen run.

No training or data-generation is performed. The mesh is in the floor frame and the
splat/captured cameras are in the SfM world frame. ``mesh.json``'s exact
``world_to_floor`` transform is used to convert between them. Outputs are written to a
new directory, with camera provenance in ``camera_manifest.json``.

Example (after the delayed experiment has been approved):
    uv run --extra splatting python experiments/new-home-volumetric/compare_views.py \
        RUN --output RUN/new_home_comparison
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

CACHED_GSPLAT = Path(__file__).resolve().parents[1] / "mirror-seg-n-depth/splat-adapter/cached_gsplat.py"


def ensure_cached_gsplat():
    """Load the exact cached training extension before importing Spacegen render code."""
    if not CACHED_GSPLAT.is_file():
        raise FileNotFoundError(f"cached gsplat loader not found: {CACHED_GSPLAT}")
    spec = importlib.util.spec_from_file_location("new_home_cached_gsplat", CACHED_GSPLAT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load cached gsplat loader: {CACHED_GSPLAT}")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    result = loader.ensure_extension()
    print(f"gsplat extension: {json.dumps(result, sort_keys=True)}")
    return result


def load_spacegen(root: Path):
    """Import the source checkout's API, not this worktree's unrelated ``src`` package."""
    source = root.resolve() / "src"
    if not (source / "spacegen" / "splat" / "model.py").exists():
        raise FileNotFoundError(f"Spacegen source checkout not found under {source}")
    ensure_cached_gsplat()
    sys.path.insert(0, str(source))
    from spacegen.contracts import Camera, look_at
    from spacegen.splat.model import load_ply, render_camera
    from spacegen.splat.train import load_cameras

    return Camera, look_at, load_ply, render_camera, load_cameras


def floor_transform(mesh_metadata: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """Return transform fields matching spacegen.mesh.volume.FloorTransform."""
    value = mesh_metadata["world_to_floor"]
    rotation = np.asarray(value["rotation"], dtype=float)
    origin = np.asarray(value["origin"], dtype=float)
    metres_per_unit = float(value["metres_per_unit"])
    if (
        rotation.shape != (3, 3)
        or origin.shape != (3,)
        or not np.isfinite(rotation).all()
        or not np.isfinite(origin).all()
        or not np.isfinite(metres_per_unit)
        or metres_per_unit <= 0
        or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4)
    ):
        raise ValueError("Invalid world_to_floor transform in mesh.json")
    return rotation, origin, metres_per_unit


def to_floor(points: np.ndarray, transform) -> np.ndarray:
    rotation, origin, scale = transform
    return (np.asarray(points, dtype=float) - origin) @ rotation.T * scale


def to_world(points: np.ndarray, transform) -> np.ndarray:
    rotation, origin, scale = transform
    return np.asarray(points, dtype=float) / scale @ rotation + origin


# Retain these two small utility names for the CPU-only synthetic tests.
floor_to_world = to_world


def camera_from_pose(
    frame_id: str,
    centre: np.ndarray,
    target: np.ndarray,
    width: int,
    height: int,
    intrinsics: np.ndarray,
) -> dict:
    """Return a valid OpenCV camera record (utility for deterministic CPU tests)."""
    forward = np.asarray(target, dtype=float) - np.asarray(centre, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    camera_to_world = np.eye(4)
    camera_to_world[:3, :3] = np.column_stack((right, down, forward))
    camera_to_world[:3, 3] = centre
    return {
        "name": frame_id,
        "width": width,
        "height": height,
        "intrinsics": np.asarray(intrinsics).tolist(),
        "world_to_camera": np.linalg.inv(camera_to_world).tolist(),
    }


def projected_bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Cannot validate empty or non-finite geometry")
    return points.min(axis=0), points.max(axis=0)


def load_coloured_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the generated binary PLY using Spacegen's declared ``plyfile`` dependency."""
    from plyfile import PlyData

    ply = PlyData.read(str(path))
    vertex_data = ply["vertex"].data
    fields = set(vertex_data.dtype.names or ())
    if not {"x", "y", "z", "red", "green", "blue"} <= fields:
        raise ValueError("mesh.ply must contain xyz vertices and per-vertex red/green/blue")
    vertices = np.column_stack([vertex_data[axis] for axis in ("x", "y", "z")]).astype(float)
    colours = np.column_stack([vertex_data[channel] for channel in ("red", "green", "blue")])
    face_data = ply["face"].data
    face_field = "vertex_indices" if "vertex_indices" in face_data.dtype.names else "vertex_index"
    triangles = []
    for polygon in face_data[face_field]:
        indices = np.asarray(polygon, dtype=np.int64)
        if len(indices) < 3:
            continue
        triangles.extend(
            np.column_stack((np.full(len(indices) - 2, indices[0]), indices[1:-1], indices[2:]))
        )
    if not triangles:
        raise ValueError("mesh.ply contains no faces")
    return vertices, np.asarray(triangles, dtype=np.int64), colours


def prepare_render_mesh(vertices, faces, colours, face_budget: int):
    """Deterministically cluster full mesh geometry to a documented CPU render budget."""
    if face_budget < 1:
        raise ValueError("Mesh render face budget must be positive")
    if len(faces) <= face_budget:
        return vertices, faces, colours, 0.0
    from spacegen.mesh.simplify import decimate_to

    small_vertices, small_faces, _, small_colours, cell = decimate_to(
        vertices, faces, face_budget, colours=colours, tolerance=0.05
    )
    if small_colours is None or not len(small_faces):
        raise ValueError("Deterministic mesh clustering produced no renderable faces")
    return small_vertices, small_faces, small_colours, float(cell)


def floor_world_axes(transform) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World directions of floor X, floor horizontal Y and floor up Z."""
    rotation = transform[0]
    return rotation[0].copy(), rotation[1].copy(), rotation[2].copy()


def exterior_world_to_camera(eye_world, target_world, transform, look_at):
    """Look at the room from outside, keeping camera-up aligned with the floor normal."""
    floor_up_world = floor_world_axes(transform)[2]
    return look_at(eye_world, target_world, up=floor_up_world)


def exterior_position_outside_bounds(mesh_bounds, splat_bounds) -> np.ndarray:
    """Return a deterministic floor-frame eye outside both geometry AABBs."""
    mesh_low, mesh_high = mesh_bounds
    splat_low, splat_high = splat_bounds
    combined_low = np.minimum(mesh_low, splat_low)
    combined_high = np.maximum(mesh_high, splat_high)
    centre = (combined_low + combined_high) / 2
    half_diagonal = np.linalg.norm((combined_high - combined_low) / 2)
    direction = np.array([1.0, -1.0, 0.65])
    direction /= np.linalg.norm(direction)
    eye = centre + direction * (half_diagonal + 1.0)
    outside_mesh = bool(np.any((eye < mesh_low) | (eye > mesh_high)))
    outside_splat = bool(np.any((eye < splat_low) | (eye > splat_high)))
    if not (outside_mesh and outside_splat):
        raise ValueError("Could not place exterior camera outside both mesh and splat bounds")
    return eye


def build_triangle_surface_index(vertices: np.ndarray, faces: np.ndarray):
    """Build a spatial index with a conservative radius for exact nearby-triangle queries."""
    from scipy.spatial import cKDTree

    triangles = np.asarray(vertices)[np.asarray(faces, dtype=np.int64)]
    centres = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centres[:, None, :], axis=2).max(axis=1)
    return triangles, cKDTree(centres), float(radii.max(initial=0.0))


def _point_triangle_distances(point: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Vectorized exact point-to-triangle distances, including degenerate edge fallback."""
    point = np.asarray(point, dtype=float)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]

    def segment_distance(start, end):
        edge = end - start
        length_squared = np.einsum("ij,ij->i", edge, edge)
        fraction = np.einsum("ij,ij->i", point - start, edge) / np.maximum(length_squared, 1e-20)
        closest = start + np.clip(fraction, 0, 1)[:, None] * edge
        return np.linalg.norm(point - closest, axis=1)

    edge_distance = np.minimum.reduce(
        (segment_distance(a, b), segment_distance(b, c), segment_distance(c, a))
    )
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    normal_squared = np.einsum("ij,ij->i", normal, normal)
    plane_distance = np.einsum("ij,ij->i", point - a, normal) / np.sqrt(
        np.maximum(normal_squared, 1e-20)
    )
    projected = (
        point
        - plane_distance[:, None] * normal / np.sqrt(np.maximum(normal_squared, 1e-20))[:, None]
    )
    d00 = np.einsum("ij,ij->i", ab, ab)
    d01 = np.einsum("ij,ij->i", ab, ac)
    d11 = np.einsum("ij,ij->i", ac, ac)
    relative = projected - a
    d20 = np.einsum("ij,ij->i", relative, ab)
    d21 = np.einsum("ij,ij->i", relative, ac)
    denominator = d00 * d11 - d01 * d01
    safe_denominator = np.where(np.abs(denominator) > 1e-20, denominator, 1.0)
    v = (d11 * d20 - d01 * d21) / safe_denominator
    w = (d00 * d21 - d01 * d20) / safe_denominator
    u = 1 - v - w
    inside = (normal_squared > 1e-20) & (u >= 0) & (v >= 0) & (w >= 0)
    return np.where(inside, np.abs(plane_distance), edge_distance)


def nearby_triangle_surface_distance(
    point: np.ndarray, surface_index, clearance_m: float = 0.12, batch_size: int = 10000
) -> float | None:
    """Exact distance if a triangle surface is within clearance; otherwise return None.

    The centroid tree uses ``clearance + maximum_triangle_radius`` so every triangle
    that can intersect the clearance ball is included. AABB cropping and bounded
    batches avoid allocating an all-faces-by-camera distance matrix.
    """
    triangles, tree, max_radius = surface_index
    candidate_indices = tree.query_ball_point(point, clearance_m + max_radius)
    if not candidate_indices:
        return None
    point = np.asarray(point, dtype=float)
    closest = np.inf
    for start in range(0, len(candidate_indices), batch_size):
        batch = triangles[candidate_indices[start : start + batch_size]]
        lower, upper = batch.min(axis=1), batch.max(axis=1)
        box_delta = np.maximum(np.maximum(lower - point, point - upper), 0)
        potentially_close = np.einsum("ij,ij->i", box_delta, box_delta) <= clearance_m**2
        if not potentially_close.any():
            continue
        distances = _point_triangle_distances(point, batch[potentially_close])
        closest = min(closest, float(distances.min(initial=np.inf)))
    return closest if closest <= clearance_m else None


def novel_base_order(camera_count: int, requested: int) -> list[int]:
    """Try an evenly-spaced first pass, then every omitted capture in source order."""
    if camera_count < 1 or requested < 1:
        return []
    initial = np.linspace(0, camera_count - 1, min(requested, camera_count)).round().astype(int)
    order = [int(index) for index in initial]
    order.extend(index for index in range(camera_count) if index not in order)
    return order


def validate_alignment(mesh_floor: np.ndarray, splat_floor: np.ndarray) -> dict:
    """Check mesh and Gaussian-centre extents overlap in the documented floor frame."""
    mesh_low, mesh_high = projected_bounds(mesh_floor)
    splat_low, splat_high = projected_bounds(splat_floor)
    intersection = np.maximum(
        0, np.minimum(mesh_high, splat_high) - np.maximum(mesh_low, splat_low)
    )
    mesh_size = np.maximum(mesh_high - mesh_low, 1e-8)
    splat_size = np.maximum(splat_high - splat_low, 1e-8)
    mesh_volume = float(np.prod(mesh_size))
    splat_volume = float(np.prod(splat_size))
    intersection_volume = float(np.prod(intersection))
    score = intersection_volume / max(min(mesh_volume, splat_volume), 1e-12)
    if score < 0.01:
        raise ValueError(
            "Mesh and splat bounds are incoherent after world_to_floor: "
            f"overlap ratio={score:.4f}. Check scene/frame correspondence."
        )
    return {
        "coordinate_frame": "floor metres, z-up",
        "mesh_bounds": [mesh_low.tolist(), mesh_high.tolist()],
        "splat_gaussian_centres_bounds": [splat_low.tolist(), splat_high.tolist()],
        "overlap_fraction_of_smaller_bounds": score,
    }


def rasterize_vertex_rgb(
    vertices: np.ndarray,
    faces: np.ndarray,
    colours: np.ndarray,
    world_to_camera: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
    near: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """CPU z-buffer rasterizer with integer-centre coverage and perspective RGB.

    The implementation intentionally uses no display, OpenGL context, or optional
    renderer package. Each triangle is clipped to the image before pixel work; for
    very dense meshes this will be CPU-bound, but remains deterministic and exact in
    camera/intrinsics convention.
    """
    camera_vertices = vertices @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.full((height, width), np.inf, dtype=np.float32)
    vertex_rgb = np.asarray(colours[:, :3], dtype=np.float32)
    if vertex_rgb.max(initial=0) > 1:
        vertex_rgb /= 255.0

    def raster_triangle(triangle, triangle_colours):
        z = triangle[:, 2]
        points = np.column_stack(
            (
                intrinsics[0, 0] * triangle[:, 0] / z + intrinsics[0, 2],
                intrinsics[1, 1] * triangle[:, 1] / z + intrinsics[1, 2],
            )
        )
        x0 = max(0, int(np.ceil(points[:, 0].min())))
        x1 = min(width - 1, int(np.floor(points[:, 0].max())))
        y0 = max(0, int(np.ceil(points[:, 1].min())))
        y1 = min(height - 1, int(np.floor(points[:, 1].max())))
        if x0 > x1 or y0 > y1:
            return
        a, b, c = points
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-10:
            return
        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        w0 = ((b[0] - xx) * (c[1] - yy) - (b[1] - yy) * (c[0] - xx)) / area
        w1 = ((c[0] - xx) * (a[1] - yy) - (c[1] - yy) * (a[0] - xx)) / area
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-8) & (w1 >= -1e-8) & (w2 >= -1e-8)
        inverse_z = w0 / z[0] + w1 / z[1] + w2 / z[2]
        candidate_z = 1 / np.maximum(inverse_z, 1e-12)
        depth_region = depth[y0 : y1 + 1, x0 : x1 + 1]
        visible = inside & (candidate_z < depth_region)
        if not visible.any():
            return
        weights = np.stack((w0 / z[0], w1 / z[1], w2 / z[2]), axis=-1)
        weights /= np.maximum(inverse_z[..., None], 1e-12)
        pixels = weights @ triangle_colours
        depth_region[visible] = candidate_z[visible]
        rgb_region = rgb[y0 : y1 + 1, x0 : x1 + 1]
        rgb_region[visible] = np.clip(pixels[visible] * 255, 0, 255).astype(np.uint8)

    for face in faces:
        polygon = [(camera_vertices[index].copy(), vertex_rgb[index].copy()) for index in face]
        clipped = []
        previous, previous_colour = polygon[-1]
        previous_inside = previous[2] >= near
        for current, current_colour in polygon:
            current_inside = current[2] >= near
            if current_inside != previous_inside:
                fraction = (near - previous[2]) / (current[2] - previous[2])
                intersection = previous + fraction * (current - previous)
                colour = previous_colour + fraction * (current_colour - previous_colour)
                clipped.append((intersection, colour))
            if current_inside:
                clipped.append((current, current_colour))
            previous, previous_colour = current, current_colour
            previous_inside = current_inside
        if len(clipped) < 3:
            continue
        for index in range(1, len(clipped) - 1):
            triangle = np.stack((clipped[0][0], clipped[index][0], clipped[index + 1][0]))
            triangle_colours = np.stack((clipped[0][1], clipped[index][1], clipped[index + 1][1]))
            raster_triangle(triangle, triangle_colours)
    depth[~np.isfinite(depth)] = 0
    return rgb, depth


def uint8_rgb(image) -> np.ndarray:
    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 1) * 255
        image = np.rint(image).astype(np.uint8)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(f"Expected an RGB image, got {image.shape}")
    return image[..., :3]


def write_image(path: Path, rgb: np.ndarray) -> None:
    if not cv2.imwrite(str(path), np.ascontiguousarray(rgb[..., ::-1])):
        raise OSError(f"Could not write image {path}")


def make_panel(images: list[tuple[str, np.ndarray]]) -> np.ndarray:
    """Label and concatenate same-sized RGB tiles, keeping a real empty tile black."""
    height, width = images[0][1].shape[:2]
    tiles = []
    for title, image in images:
        if image.shape[:2] != (height, width):
            raise ValueError("Panel images must have identical dimensions")
        tile = image.copy()
        cv2.rectangle(tile, (0, 0), (width, 30), (0, 0, 0), -1)
        cv2.putText(
            tile, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
        tiles.append(tile)
    return np.concatenate(tiles, axis=1)


def choose_captured(cameras, image_paths: list[Path], count: int) -> list[int]:
    eligible = [i for i, path in enumerate(image_paths) if path.exists()]
    if len(eligible) < count:
        raise ValueError(f"Need {count} captured RGB images; found {len(eligible)}")
    positions = np.linspace(0, len(eligible) - 1, count).round().astype(int)
    selected = [eligible[i] for i in positions]
    if len(set(selected)) != count:
        raise ValueError("Could not choose distinct captured cameras")
    return selected


def make_novel_records(
    cameras,
    transform,
    mesh_floor: np.ndarray,
    mesh_faces: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
    Camera,
    count: int = 5,
) -> tuple[list[tuple[object, dict]], dict]:
    """Search perturbed real poses; return successes and unresolved count without raising."""
    centers = np.stack([to_floor(camera.centre, transform) for camera in cameras])
    surface_index = build_triangle_surface_index(mesh_floor, mesh_faces)
    floor_rotation = transform[0]
    result = []
    rejected = {"too_close_to_capture": 0, "too_close_to_novel": 0, "triangle_surface_collision": 0}
    base_indices = novel_base_order(len(cameras), count)
    # Sweep lateral, forward and diagonal translations at several scales. Camera
    # orientations remain those of the real source pose; no pose interpolation occurs.
    directions = (
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (1, 1, 0),
        (-1, 1, 0),
        (1, -1, 0),
        (-1, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    )
    radii = (0.25, 0.40, 0.60, 0.85, 1.10)
    for base_index in base_indices:
        source = cameras[int(base_index)]
        source_pose = source.camera_to_world
        # Convert source-local right/forward axes to the common floor frame.
        local_right = source_pose[:3, 0] @ floor_rotation.T
        local_forward = source_pose[:3, 2] @ floor_rotation.T
        axes = (local_right, local_forward, np.array([0.0, 0.0, 1.0]))
        for radius in radii:
            for direction in directions:
                delta = direction[0] * axes[0] + direction[1] * axes[1] + direction[2] * axes[2]
                norm = np.linalg.norm(delta)
                if norm < 1e-8:
                    continue
                offset = delta / norm * radius
                eye_floor = centers[int(base_index)] + offset
                capture_distances = np.linalg.norm(centers - eye_floor, axis=1)
                if capture_distances.min() < 0.20:
                    rejected["too_close_to_capture"] += 1
                    continue
                if (
                    result
                    and min(
                        np.linalg.norm(to_floor(item[0].centre, transform) - eye_floor)
                        for item in result
                    )
                    < 0.25
                ):
                    rejected["too_close_to_novel"] += 1
                    continue
                surface_distance = nearby_triangle_surface_distance(eye_floor, surface_index)
                if surface_distance is not None:
                    rejected["triangle_surface_collision"] += 1
                    continue
                pose = source_pose.copy()
                pose[:3, 3] = to_world(eye_floor[None], transform)[0]
                novel_camera = Camera(
                    f"novel_{len(result) + 1:02d}", width, height, intrinsics, np.linalg.inv(pose)
                )
                result.append(
                    (
                        novel_camera,
                        {
                            "base_capture": source.name,
                            "offset_floor_m": offset.tolist(),
                            "nearest_capture_centre_m": float(capture_distances.min()),
                            "nearest_mesh_surface_m": ">0.12"
                            if surface_distance is None
                            else surface_distance,
                            "source_rgb_available": False,
                            "label": "NOVEL CAMERA — NO SOURCE RGB (NOT A REFERENCE)",
                        },
                    )
                )
                if len(result) == count:
                    return result, {
                        "requested": count,
                        "rendered": len(result),
                        "unsolved": 0,
                        "rejected_candidates": rejected,
                        "capture_bases_considered": base_indices[
                            : base_indices.index(int(base_index)) + 1
                        ],
                    }
    return result, {
        "requested": count,
        "rendered": len(result),
        "unsolved": count - len(result),
        "rejected_candidates": rejected,
        "capture_bases_considered": base_indices,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="run directory with splat/, mesh/, sfm/ and scene_frame.json"
    )
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument(
        "--spacegen-root",
        type=Path,
        default=Path("/home/utkarsh/namma-r2/spacegen"),
        help="checkout containing the actual spacegen package",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--captured-count", type=int, default=5)
    parser.add_argument("--width", type=int, default=640, help="render width for every comparison")
    parser.add_argument(
        "--height", type=int, default=480, help="render height for every comparison"
    )
    parser.add_argument(
        "--mesh-face-budget",
        type=int,
        default=20000,
        help="deterministic vertex-cluster face limit for CPU renders; full mesh is retained for bounds",
    )
    args = parser.parse_args(argv)
    if (
        not 4 <= args.captured_count <= 6
        or args.width < 2
        or args.height < 2
        or args.mesh_face_budget < 1
    ):
        parser.error("captured count must be 4–6, dimensions at least 2, and face budget positive")
    run = args.run.resolve()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists; choose a fresh path: {output}")

    Camera, look_at, load_ply, render_camera, load_cameras = load_spacegen(args.spacegen_root)
    import torch

    mesh_path = run / "mesh" / "mesh.ply"
    mesh_metadata_path = run / "mesh" / "mesh.json"
    splat_path = run / "splat" / "scene.ply"
    cameras_path = run / "splat" / "cameras.json"
    for path in (mesh_path, mesh_metadata_path, splat_path, cameras_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    metadata = json.loads(mesh_metadata_path.read_text())
    transform = floor_transform(metadata)
    mesh_floor, full_faces, colours = load_coloured_mesh(mesh_path)
    render_vertices_floor, render_faces, render_colours, cluster_cell = prepare_render_mesh(
        mesh_floor, full_faces, colours, args.mesh_face_budget
    )
    if len(mesh_floor) == 0 or len(render_faces) == 0:
        raise ValueError("Mesh has no renderable triangle geometry")
    if len(colours) != len(mesh_floor) or not colours[:, :3].any():
        raise ValueError("mesh.ply needs nonempty per-vertex RGB colours")

    cameras, splits = load_cameras(cameras_path)
    if not cameras:
        raise ValueError("No cameras found in splat/cameras.json")
    model = load_ply(splat_path, args.device)
    if model.count == 0:
        raise ValueError("The splat model is empty")
    splat_floor = to_floor(model.params["means"].detach().cpu().numpy(), transform)
    alignment = validate_alignment(mesh_floor, splat_floor)
    camera_images = [
        run / "sfm" / "undistorted" / "images" / f"{camera.name}.jpg" for camera in cameras
    ]
    # The project source is generally JPG; accept exact-name PNG when that is the capture format.
    for index, camera in enumerate(cameras):
        if not camera_images[index].exists():
            candidate = run / "sfm" / "undistorted" / "images" / camera.name
            camera_images[index] = candidate
    selected = choose_captured(cameras, camera_images, args.captured_count)
    reference = cameras[selected[0]]
    resized_reference = reference.resized(args.width, args.height)
    intrinsic = resized_reference.intrinsics
    output.mkdir(parents=True)
    (output / "captured").mkdir()
    (output / "novel").mkdir()
    (output / "overview").mkdir()
    manifest = {
        "schema_version": 1,
        "camera_convention": "spacegen OpenCV world_to_camera; x right, y down, z forward",
        "intrinsics_convention": "integer pixel centres; spacegen renderer applies its documented +0.5 raster offset",
        "mesh_coordinate_frame": "floor metres, z up",
        "world_to_floor": {
            "rotation": transform[0].tolist(),
            "origin": transform[1].tolist(),
            "metres_per_unit": transform[2],
        },
        "alignment_check": alignment,
        "mesh_render_geometry": {
            "full_mesh_path": str(mesh_path),
            "full_mesh_metadata_path": str(mesh_metadata_path),
            "render_mesh_path": "in-memory simplification; full mesh remains at full_mesh_path",
            "source_faces": len(full_faces),
            "render_faces": len(render_faces),
            "method": "spacegen.mesh.simplify.decimate_to (deterministic vertex clustering)",
            "target_face_budget": int(args.mesh_face_budget),
            "cluster_cell_m": cluster_cell,
            "geometry_note": "Simplified only for CPU render speed; full mesh remains the bounds/validation/collision source.",
        },
        "evidence_policy": {
            "type": "transductive",
            "registered_camera_count": len(cameras),
            "all_capture_images_input_to_sfm": True,
            "mvsa_source_pool": "finite all_registered loader cameras; video-isolated poses are excluded when timestamps are present",
            "captured_comparison_count": len(selected),
            "captured_comparisons_are_independent_holdouts": False,
            "novel_views_have_source_rgb_or_ground_truth": False,
        },
        "render_size": {"width": args.width, "height": args.height},
        "coverage_outputs": {
            "splat_alpha": "uint8 opacity alpha; white means splat contribution",
            "mesh_coverage": "uint8 z-buffer coverage mask; white means a mesh triangle hit",
            "mesh_depth": "float32 camera-Z depth in scene world units; zero means uncovered",
        },
        "captured_views": [],
        "novel_views": [],
        "overview": {
            "top_down": "overview/top_down.png",
            "outside": "overview/outside.png",
            "outside_label": "SYNTHETIC CAMERA — NOT A CAPTURED REFERENCE",
        },
    }

    mesh_caption = f"SIMPLIFIED MESH ({len(render_faces):,}/{len(full_faces):,} faces)"

    def render_triplet(
        camera, source_rgb: np.ndarray | None, prefix: Path, novel_label: str | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            splat, _, splat_alpha, _ = render_camera(model, camera)
        splat_rgb = uint8_rgb(splat)
        mesh_rgb, mesh_depth = rasterize_vertex_rgb(
            to_world(render_vertices_floor, transform),
            render_faces,
            render_colours,
            camera.world_to_camera,
            camera.intrinsics,
            camera.width,
            camera.height,
            near=0.01,
        )
        alpha = (
            splat_alpha.detach().cpu().numpy()
            if hasattr(splat_alpha, "detach")
            else np.asarray(splat_alpha)
        )
        alpha = np.squeeze(alpha)
        alpha_png = np.clip(np.rint(alpha * 255), 0, 255).astype(np.uint8)
        mesh_coverage = (mesh_depth > 0).astype(np.uint8) * 255
        alpha_path = prefix.with_name(prefix.name + "_splat_alpha.png")
        coverage_path = prefix.with_name(prefix.name + "_mesh_coverage.png")
        depth_path = prefix.with_name(prefix.name + "_mesh_depth.npy")
        if not cv2.imwrite(str(alpha_path), alpha_png):
            raise OSError(f"Could not write splat alpha {alpha_path}")
        if not cv2.imwrite(str(coverage_path), mesh_coverage):
            raise OSError(f"Could not write mesh coverage {coverage_path}")
        np.save(depth_path, mesh_depth, allow_pickle=False)
        write_image(prefix.with_name(prefix.name + "_splat.png"), splat_rgb)
        write_image(prefix.with_name(prefix.name + "_mesh.png"), mesh_rgb)
        images = []
        if source_rgb is not None:
            write_image(prefix.with_name(prefix.name + "_rgb.png"), source_rgb)
            images.append(("CAPTURED RGB", source_rgb))
        elif novel_label:
            placeholder = np.zeros_like(splat_rgb)
            cv2.putText(
                placeholder,
                "NO SOURCE RGB",
                (20, camera.height // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            images.append((novel_label, placeholder))
        images.extend((("3DGS SPLAT", splat_rgb), (mesh_caption, mesh_rgb)))
        panel = make_panel(images)
        write_image(prefix.with_name(prefix.name + "_panel.png"), panel)
        return splat_rgb, mesh_rgb

    for index in selected:
        original = cameras[index]
        camera = original.resized(args.width, args.height)
        source_bgr = cv2.imread(str(camera_images[index]), cv2.IMREAD_COLOR)
        if source_bgr is None:
            raise OSError(f"Could not read source RGB {camera_images[index]}")
        if source_bgr.shape[:2] != (original.height, original.width):
            raise ValueError(
                f"Captured image/camera size mismatch for {original.name}: "
                f"image={source_bgr.shape[1]}x{source_bgr.shape[0]}, "
                f"camera={original.width}x{original.height}"
            )
        source_rgb = cv2.resize(
            source_bgr[..., ::-1],
            (args.width, args.height),
            interpolation=cv2.INTER_AREA if args.width < original.width else cv2.INTER_LINEAR,
        )
        prefix = output / "captured" / f"{original.name}"
        render_triplet(camera, source_rgb, prefix)
        manifest["captured_views"].append(
            {
                **camera.to_dict(),
                "name": original.name,
                "split": splits[index],
                "source_rgb": str(camera_images[index]),
                "panel": str(prefix.with_name(prefix.name + "_panel.png").relative_to(output)),
                "splat_rgb": str(prefix.with_name(prefix.name + "_splat.png").relative_to(output)),
                "mesh_rgb": str(prefix.with_name(prefix.name + "_mesh.png").relative_to(output)),
                "splat_alpha": str(
                    prefix.with_name(prefix.name + "_splat_alpha.png").relative_to(output)
                ),
                "mesh_coverage": str(
                    prefix.with_name(prefix.name + "_mesh_coverage.png").relative_to(output)
                ),
                "mesh_depth": str(
                    prefix.with_name(prefix.name + "_mesh_depth.npy").relative_to(output)
                ),
            }
        )

    # One shared top-down camera in the floor frame and transformed into SfM world.
    floor_low, floor_high = projected_bounds(mesh_floor)
    floor_centre = (floor_low + floor_high) / 2
    span = max(float(np.max(floor_high[:2] - floor_low[:2])), 1.0)
    _, floor_horizontal_up_world, floor_up_world = floor_world_axes(transform)
    top_eye = floor_centre.copy()
    top_eye[2] = floor_high[2] + max(span * 1.5, floor_high[2] - floor_low[2], 0.5)
    top_target = floor_centre.copy()
    top_world_eye, top_world_target = to_world(np.stack((top_eye, top_target)), transform)
    top_w2c = look_at(top_world_eye, top_world_target, up=floor_horizontal_up_world)
    top_camera = Camera("overview_top_down", args.width, args.height, intrinsic, top_w2c)
    top_splat, top_mesh = render_triplet(
        top_camera, None, output / "overview" / "top_down", "NO SOURCE RGB — SYNTHETIC CAMERA"
    )
    write_image(
        output / "overview" / "top_down.png",
        make_panel(
            [
                ("TOP-DOWN 3DGS", top_splat),
                (f"TOP-DOWN SIMPLIFIED MESH ({len(render_faces):,} faces)", top_mesh),
            ]
        ),
    )

    # Exterior overview: outside the mesh bounds, looking toward its centre.
    splat_low, splat_high = projected_bounds(splat_floor)
    outside_floor = exterior_position_outside_bounds(
        (floor_low, floor_high), (splat_low, splat_high)
    )
    outside_is_outside_mesh = bool(
        np.any((outside_floor < floor_low) | (outside_floor > floor_high))
    )
    outside_is_outside_splat = bool(
        np.any((outside_floor < splat_low) | (outside_floor > splat_high))
    )
    if not (outside_is_outside_mesh and outside_is_outside_splat):
        raise RuntimeError("Exterior camera placement failed the mesh/splat bounds check")
    outside_world, outside_target = to_world(np.stack((outside_floor, floor_centre)), transform)
    outside_w2c = exterior_world_to_camera(outside_world, outside_target, transform, look_at)
    outside_intrinsics = intrinsic.copy()
    camera_distance = float(np.linalg.norm(outside_floor - floor_centre))
    object_span = max(float(np.linalg.norm(floor_high - floor_low)), 0.5)
    outside_focal = 0.8 * min(args.width, args.height) * camera_distance / object_span
    outside_intrinsics[0, 0] = outside_focal
    outside_intrinsics[1, 1] = outside_focal
    outside_intrinsics[0, 2] = (args.width - 1) / 2
    outside_intrinsics[1, 2] = (args.height - 1) / 2
    outside_camera = Camera(
        "overview_outside_synthetic", args.width, args.height, outside_intrinsics, outside_w2c
    )
    outside_splat, outside_mesh = render_triplet(
        outside_camera,
        None,
        output / "overview" / "outside",
        "NO SOURCE RGB — SYNTHETIC CAMERA (NOT A REFERENCE)",
    )
    write_image(
        output / "overview" / "outside.png",
        make_panel(
            [
                ("SYNTHETIC EXTERIOR — NOT A REFERENCE / 3DGS", outside_splat),
                (
                    f"SYNTHETIC EXTERIOR — NOT A REFERENCE / SIMPLIFIED MESH ({len(render_faces):,} faces)",
                    outside_mesh,
                ),
            ]
        ),
    )
    manifest["overview_cameras"] = [
        {
            **top_camera.to_dict(),
            "kind": "synthetic_top_down",
            "source_rgb": None,
            "world_floor_up": floor_up_world.tolist(),
            "world_horizontal_up_reference": floor_horizontal_up_world.tolist(),
        },
        {
            **outside_camera.to_dict(),
            "kind": "synthetic_exterior",
            "source_rgb": None,
            "outside_mesh_bounds": outside_is_outside_mesh,
            "outside_splat_bounds": outside_is_outside_splat,
        },
    ]

    novel, unsolved_novel_count = make_novel_records(
        cameras,
        transform,
        mesh_floor,
        full_faces,
        intrinsic,
        args.width,
        args.height,
        Camera,
        count=5,
    )
    for camera, provenance in novel:
        prefix = output / "novel" / camera.name
        render_triplet(camera, None, prefix, "NOVEL — NO SOURCE RGB")
        manifest["novel_views"].append(
            {
                **camera.to_dict(),
                "kind": "novel",
                "source_rgb": None,
                "panel": str(prefix.with_name(prefix.name + "_panel.png").relative_to(output)),
                "splat_rgb": str(prefix.with_name(prefix.name + "_splat.png").relative_to(output)),
                "mesh_rgb": str(prefix.with_name(prefix.name + "_mesh.png").relative_to(output)),
                "splat_alpha": str(
                    prefix.with_name(prefix.name + "_splat_alpha.png").relative_to(output)
                ),
                "mesh_coverage": str(
                    prefix.with_name(prefix.name + "_mesh_coverage.png").relative_to(output)
                ),
                "mesh_depth": str(
                    prefix.with_name(prefix.name + "_mesh_depth.npy").relative_to(output)
                ),
                **provenance,
            }
        )

    manifest["novel_search"] = {
        **unsolved_novel_count,
        "minimum_captured_centre_separation_m": 0.20,
        "minimum_novel_centre_separation_m": 0.25,
        "mesh_collision_check": "exact point-to-triangle distance for nearby full-mesh triangles; 0.12 m clearance",
    }

    (output / "camera_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Rendered {len(selected)} captured, {len(novel)}/5 novel and 2 synthetic overview cameras to {output}"
    )
    if unsolved_novel_count["unsolved"]:
        print(f"Novel search left unsolved views: {unsolved_novel_count}")
        raise RuntimeError(
            f"Could place only {len(novel)} of 5 novel cameras. Captured/overview renders and "
            f"manifest were persisted under {output}; see camera_manifest.json for rejections."
        )
    print(f"Alignment overlap fraction: {alignment['overlap_fraction_of_smaller_bounds']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
