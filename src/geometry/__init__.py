"""Fuse selected RGB-D observations into an independent TSDF mesh."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm


def selected_depth(depth_root: Path, image_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Read camera-Z depth and confidence from the explicitly selected prior provider."""
    path = Path(depth_root) / "selected" / f"{Path(image_path).stem}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        if "depth" not in data:
            raise ValueError(f"selected depth file has no depth array: {path}")
        depth = np.asarray(data["depth"], dtype=np.float32)
        confidence = (
            np.asarray(data["confidence"], dtype=np.float32)
            if "confidence" in data
            else np.isfinite(depth).astype(np.float32)
        )
    if depth.ndim != 2 or confidence.shape != depth.shape:
        raise ValueError(f"selected depth and confidence must be matching 2D arrays: {path}")
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence) & (confidence > 0)
    return np.where(valid, depth, 0), np.where(valid, confidence.clip(0, 1), 0)


def _write_mesh(mesh, output: Path) -> None:
    import open3d as o3d

    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise RuntimeError(
            "RGB-D fusion produced no mesh; check selected depth coverage and voxel_size"
        )
    mesh.compute_vertex_normals()
    if not o3d.io.write_triangle_mesh(str(output / "mesh.ply"), mesh, write_ascii=False):
        raise OSError("Open3D failed to write mesh.ply")
    if not o3d.io.write_triangle_mesh(str(output / "mesh.glb"), mesh, write_ascii=False):
        raise OSError("Open3D failed to write mesh.glb")


def run(ctx) -> None:
    """Integrate original RGB and chosen camera-Z depths; never reads the trained splat."""
    scene = Path(ctx.output_root)
    output = ctx.stage_dir("geometry")
    config = ctx.config.get("geometry", {})
    solution = ctx.load_solution()
    depth_root = scene / "depth"
    fuse_rgbd(solution.cameras, solution.image_paths, depth_root, output, config, ctx.logger.info)


def fuse_rgbd(cameras, image_paths, depth_root, output, config, logger=print):
    """Fuse camera-Z observations in unchanged SfM units, independently of any splat."""
    import open3d as o3d

    if not cameras or len(cameras) != len(image_paths):
        raise ValueError("RGB-D fusion needs matching nonempty cameras and image paths")
    output.mkdir(parents=True, exist_ok=True)
    if not (depth_root / "selected").is_dir():
        raise FileNotFoundError(
            f"selected depth provider directory is missing: {depth_root / 'selected'}"
        )
    voxel_size = float(config.get("voxel_size", 0.02))
    truncation = float(config.get("truncation", 4 * voxel_size))
    max_depth = float(config.get("max_depth", 20.0))
    stride = max(1, int(config.get("frame_stride", 1)))
    if voxel_size <= 0 or truncation <= 0 or max_depth <= 0:
        raise ValueError("geometry voxel_size, truncation and max_depth must be positive")
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=truncation,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    integrated = 0
    missing = 0
    empty = 0
    for index in tqdm(range(0, len(cameras), stride), desc="RGB-D TSDF fusion", unit="view"):
        camera = cameras[index]
        image_path = Path(image_paths[index])
        prior = selected_depth(depth_root, image_path)
        if prior is None:
            missing += 1
            continue
        depth, confidence = prior
        min_confidence = float(config.get("min_confidence", 0.05))
        valid = (depth > 0) & (depth < max_depth) & (confidence >= min_confidence)
        depth = np.where(valid, depth, 0).astype(np.float32)
        if not valid.any():
            empty += 1
            continue
        from PIL import Image

        with Image.open(image_path) as source:
            rgb = np.asarray(
                source.convert("RGB").resize(
                    (depth.shape[1], depth.shape[0]), Image.Resampling.BILINEAR
                )
            )
        k = camera.resized(depth.shape[1], depth.shape[0]).intrinsics
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            depth.shape[1], depth.shape[0], k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        )
        color_image = o3d.geometry.Image(np.ascontiguousarray(rgb))
        depth_image = o3d.geometry.Image(depth)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_image,
            depth_image,
            depth_scale=1.0,
            depth_trunc=max_depth,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, np.asarray(camera.world_to_camera, dtype=np.float64))
        integrated += 1
    if not integrated:
        raise RuntimeError("no valid selected RGB-D views were available for geometry fusion")
    mesh = volume.extract_triangle_mesh()
    raw_triangles = len(mesh.triangles)
    max_triangles = int(config.get("max_triangles", 1_000_000))
    if max_triangles < 4:
        raise ValueError("geometry.max_triangles must be an integer >= 4")
    decimation_method = "none"
    if raw_triangles > max_triangles:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_triangles)
        decimation_method = "open3d_quadric_decimation"
    _write_mesh(mesh, output)
    report = {
        "integrated_views": integrated,
        "missing_views": missing,
        "empty_views": empty,
        "input": "original RGB + depth/selected/*.npz",
        "depth_units": "SfM camera-Z units",
        "voxel_size": voxel_size,
        "truncation": truncation,
        "max_depth": max_depth,
        "raw_triangles": raw_triangles,
        "decimation_method": decimation_method,
        "triangle_budget": max_triangles,
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles),
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    logger(
        f"fused {integrated} RGB-D views (missing {missing}, empty {empty}): "
        f"{raw_triangles} input triangles, "
        f"{len(mesh.triangles)} exported triangles ({decimation_method}, budget {max_triangles})"
    )
