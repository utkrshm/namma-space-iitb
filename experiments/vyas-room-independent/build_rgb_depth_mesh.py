"""Fuse the Vyas Room's captured RGB and WP2 raw MVSA/DA2 depths into a TSDF mesh.

Run in the shared environment with the depth checkout on ``PYTHONPATH``. Coordinates
are the exact Vyas site nav bundle world-to-floor frame in metres; no floor edits occur.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

DEPTH_CHECKOUT = Path("/home/utkarsh/r2-wt/depth/spacegen")
MESH_CHECKOUT = Path("/home/utkarsh/namma-r2/spacegen")
SOURCE_RUN = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/vyas_room_r2")
OUTPUT = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/vyas-room-mcmc-direct-20261128/mesh-job")
SITE_NAV_BUNDLE = Path(
    "/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/r2/"
    "viewer_kit/vyas_room_r2/nav_bundle.json"
)


def sanitize_depth(depth: np.ndarray, max_range_world: float) -> np.ndarray:
    """Replace invalid/nonpositive/far samples with zero, volume.py's invalid sentinel."""
    finite_positive = np.isfinite(depth) & (depth > 0) & (depth < max_range_world)
    return np.where(finite_positive, depth, 0).astype(np.float32)


def move_views_to_device(views, device, view_type):
    """Build fusion views with depth on the device used by volume.fuse_tsdf/vertex_colours."""
    return [view_type(view.camera, view.depth.to(device), view.rgb, view.split) for view in views]


def view_depth_bytes(views) -> int:
    """Exact resident depth tensor size for the depth maps, excluding allocator overhead."""
    return sum(view.depth.numel() * view.depth.element_size() for view in views)


def load_site_floor_transform(path, transform_type):
    """Read and validate the exact world-to-floor transform used by the site nav bundle."""
    bundle = json.loads(Path(path).read_text())
    data = bundle["transforms"]["world_to_floor"]
    rotation = np.asarray(data["rotation"], dtype=np.float64)
    origin = np.asarray(data["origin"], dtype=np.float64)
    mpu = float(data["metres_per_unit"])
    if rotation.shape != (3, 3) or origin.shape != (3,):
        raise ValueError("Site world_to_floor must contain a 3x3 rotation and 3-vector origin")
    if not np.isfinite(rotation).all() or not np.isfinite(origin).all() or not np.isfinite(mpu) or mpu <= 0:
        raise ValueError("Site world_to_floor contains non-finite values or invalid scale")
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5) or np.linalg.det(rotation) < 0.999:
        raise ValueError("Site world_to_floor rotation must be right-handed and orthonormal")
    return transform_type(rotation, origin, mpu), data


def load_wp2_package():
    """Load the frozen WP2 package under its own name, never shadow mesh ``spacegen``."""
    package_root = DEPTH_CHECKOUT / "src/spacegen"
    package = types.ModuleType("depth_checkout")
    package.__path__ = [str(package_root)]
    package.__package__ = "depth_checkout"
    sys.modules[package.__name__] = package
    for name in ("depth", "depth_fusion"):
        full_name = f"depth_checkout.{name}"
        spec = importlib.util.spec_from_file_location(full_name, package_root / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = module
        spec.loader.exec_module(module)
    sfm_package = types.ModuleType("depth_checkout.sfm")
    sfm_package.__path__ = [str(package_root / "sfm")]
    sfm_package.__package__ = "depth_checkout.sfm"
    sys.modules[sfm_package.__name__] = sfm_package
    loader = importlib.import_module("depth_checkout.sfm.solve").load_solution
    return sys.modules["depth_checkout.depth_fusion"].splat_depth_prior, loader


def build(output: Path = OUTPUT, voxel: float = 0.05, trunc: float = 0.15,
          max_range_m: float = 6.0, device: str = "cuda:0") -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if str(MESH_CHECKOUT / "src") not in sys.path:
        sys.path.insert(0, str(MESH_CHECKOUT / "src"))

    import cv2
    import torch
    import trimesh
    from spacegen.mesh import FloorTransform, View, extract_surface, fuse_tsdf, vertex_colours
    from spacegen.mesh.volume import VolumeBox

    splat_depth_prior, load_solution = load_wp2_package()

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        free_bytes, total_bytes = torch.cuda.mem_get_info(torch.device(device))
        if total_bytes > 16 * 1024**3 + 1024**3:
            raise RuntimeError(f"Unexpected GPU size ({total_bytes / 1024**3:.1f} GiB); expected <=16 GiB")

    transform, transform_data = load_site_floor_transform(SITE_NAV_BUNDLE, FloorTransform)
    # This is the depth checkout's SfM admission policy: continuity filtering, no point
    # count cutoff. Do not use run_solution, which can append re-sliced cameras.
    solution = load_solution(SOURCE_RUN / "sfm", SOURCE_RUN / "frames", min_points=0)
    if len(solution.cameras) != 393:
        raise ValueError(f"Expected the frozen continuity-filtered set of 393 cameras; got {len(solution.cameras)}")
    depth_dir = SOURCE_RUN / "depth"
    fits = json.loads((depth_dir / "alignment.json").read_text())
    views, centers, metadata = [], [], []
    max_world = max_range_m / transform.mpu
    for camera, image_path in zip(solution.cameras, solution.image_paths, strict=True):
        prior = splat_depth_prior(depth_dir, image_path.stem, image=image_path, fit=fits.get(image_path.stem, {}))
        if prior is None:
            raise ValueError(f"No WP2 depth grid for {image_path.stem}")
        depth = sanitize_depth(np.asarray(prior.depth), max_world)
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read captured RGB: {image_path}")
        rgb = cv2.cvtColor(cv2.resize(bgr, depth.shape[::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        small_camera = camera.resized(depth.shape[1], depth.shape[0])
        views.append(View(small_camera, torch.from_numpy(depth), np.ascontiguousarray(rgb)))
        centers.append(transform.to_floor(camera.centre))
        metadata.append({"stem": image_path.stem, "grid": list(depth.shape),
                         "raw_valid": int(np.asarray(prior.stereo_mask).sum()),
                         "fallback_valid": int(np.asarray(prior.fallback_mask).sum()),
                         "valid_after_range": int((depth > 0).sum())})

    if not views:
        raise ValueError("No input cameras")
    # Bound the scene by measured depth endpoints, not the full camera extent plus range.
    # Backproject the valid depth pixels in floor metres; fixed 0.5 m padding includes
    # surfaces around the observed envelope without allocating a room-sized empty cube.
    points_low, points_high = [], []
    for view in views:
        depth = view.depth.numpy()
        rows, cols = np.nonzero(depth > 0)
        if not len(rows):
            continue
        intrinsics = np.asarray(view.camera.intrinsics)
        z = depth[rows, cols]
        camera_points = np.column_stack(((cols - intrinsics[0, 2]) / intrinsics[0, 0] * z,
                                         (rows - intrinsics[1, 2]) / intrinsics[1, 1] * z, z))
        camera_to_world = np.asarray(view.camera.camera_to_world)
        world_points = camera_points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
        floor_points = transform.to_floor(world_points)
        points_low.append(floor_points.min(axis=0))
        points_high.append(floor_points.max(axis=0))
    if not points_low:
        raise ValueError("No finite positive depths remain within max range")
    low = np.min(points_low, axis=0) - 0.5
    high = np.max(points_high, axis=0) + 0.5
    low = np.floor(low / voxel) * voxel
    shape = tuple(np.ceil((high - low) / voxel).astype(int))
    box = VolumeBox(low, shape, voxel)
    if box.count > 45_000_000:
        raise ValueError(f"Volume has {box.count:,} voxels; increase --voxel (memory safety limit 45M)")

    # Keep CPU copies until all depth-dependent scene bounds are computed. Reserve their
    # exact transfer size in addition to 2 GiB for tile work, CUDA context, and allocator.
    depth_bytes = view_depth_bytes(views)
    if device.startswith("cuda"):
        free_bytes, _ = torch.cuda.mem_get_info(torch.device(device))
        required_bytes = depth_bytes + 2 * 1024**3
        if free_bytes < required_bytes:
            raise RuntimeError(
                f"Insufficient free GPU memory: {free_bytes / 1024**3:.2f} GiB available; "
                f"need at least {required_bytes / 1024**3:.2f} GiB "
                f"({depth_bytes / 1024**2:.0f} MiB for all view depths + 2 GiB reserve)"
            )
    views = move_views_to_device(views, device, View)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    started = time.perf_counter()
    tsdf, weight = fuse_tsdf(views, transform, box, trunc, device, tile=24)
    vertices, faces, normals = extract_surface(tsdf, weight, box)
    colours = vertex_colours(vertices, transform, views, voxel * 2, device, chunk=100_000)
    mesh = trimesh.Trimesh(vertices, faces, vertex_normals=normals,
                           vertex_colors=colours, process=False)
    mesh.export(output / "mesh.ply")
    (output / "mesh.glb").write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(mesh), include_normals=True))
    # Keep the full field: unobserved voxels have weight 0 and TSDF=+trunc.
    np.savez_compressed(output / "tsdf.npz", tsdf=tsdf, weight=weight,
                        low=box.low, voxel=np.float32(voxel), trunc=np.float32(trunc))
    report = {
        "source": str(SOURCE_RUN), "site_nav_bundle": str(SITE_NAV_BUNDLE),
        "depth_method": "WP2 splat_depth_prior: raw MVSA, aligned DA2 holes",
        "coordinate_frame": "site nav_bundle world_to_floor frame; metres; z-up; no floor clamp",
        "world_to_floor": {"rotation": transform.rotation.tolist(), "origin": transform.origin.tolist(),
                           "metres_per_unit": transform.mpu, "source": transform_data},
        "scale_note": "world-unit depth is converted using the exact site nav_bundle metres_per_unit",
        "views": metadata, "camera_count": len(views), "volume_shape": list(box.shape),
        "depth_tensors_bytes": depth_bytes, "depth_tensors_device": str(device),
        "voxel_m": voxel, "trunc_m": trunc, "observed_voxel_share": float((weight > 0).mean()),
        "mesh_vertices": len(vertices), "mesh_faces": len(faces),
        "mesh_bounds_m": mesh.bounds.tolist() if len(vertices) else [],
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--voxel", type=float, default=0.05)
    parser.add_argument("--trunc", type=float, default=0.15)
    parser.add_argument("--max-range-m", type=float, default=6.0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.voxel <= 0 or args.trunc <= 0 or args.max_range_m <= 0:
        parser.error("voxel, truncation, and max range must be positive")
    print(json.dumps(build(args.output, args.voxel, args.trunc, args.max_range_m, args.device), indent=2))


if __name__ == "__main__":
    main()
