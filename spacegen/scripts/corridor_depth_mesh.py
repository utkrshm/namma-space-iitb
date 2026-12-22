"""Conservative post-depth assets from one completed SpaceGen run.

Examples (run from ``spacegen/``)::

    uv run --no-sync python scripts/corridor_depth_mesh.py report RUN
    uv run --no-sync python scripts/corridor_depth_mesh.py measure RUN
    uv run --no-sync python scripts/corridor_depth_mesh.py export RUN
    uv run --no-sync python scripts/corridor_depth_mesh.py mesh RUN --voxel-size 0.03

Every command reloads the undistorted SfM solution from RUN and uses its image names,
poses and PINHOLE intrinsics. Depth values are camera-space z in SfM world units unless
the report says otherwise; SfM units are arbitrary unless independently metric-scaled.
``measure`` runs SpaceGen's plane-sweep MVS and its geometric consistency check;
``export`` only packages those saved measurements. Open3D TSDF integration in ``mesh``
is the multi-view surface fusion step. No command promotes aligned monocular predictions
to measured geometry. TSDF memory grows
with the volume bounding box at roughly O(volume / voxel_size^3); use a conservative
voxel size, inspect output, and avoid long captures on limited-memory machines.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

LOGGER = logging.getLogger("corridor_depth_mesh")


def load_run(run: Path):
    """Load same-run undistorted cameras and require saved depth alignment outputs."""
    from spacegen.sfm import load_solution

    run = run.resolve()
    sfm, frames, depth = run / "sfm", run / "frames", run / "depth"
    for path in (sfm / "undistorted" / "sparse", frames / "frames.json", depth / "alignment.json"):
        if not path.exists():
            raise FileNotFoundError(f"Required same-run input missing: {path}")
    solution = load_solution(sfm, frames)
    if not solution.cameras:
        raise ValueError("The current SfM solution has no usable cameras")
    return run, solution, depth


def load_mvs(solution, depth_dir: Path):
    """Yield each low-resolution MVS depth and a camera resized to its pixel grid."""
    manifest_path = depth_dir / "mvs" / "mvs.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Geometrically checked MVS manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    for camera, image_path in zip(solution.cameras, solution.image_paths, strict=True):
        path = depth_dir / "mvs" / f"{image_path.stem}.npy"
        if not path.exists():
            LOGGER.warning("No MVS depth for %s", image_path.name)
            continue
        depth = np.load(path).astype(np.float32)
        if depth.ndim != 2 or not depth.size:
            raise ValueError(f"Invalid depth array for {image_path.name}: {depth.shape}")
        height, width = depth.shape
        depth[~np.isfinite(depth) | (depth <= 0)] = 0
        yield (
            camera.resized(width, height),
            image_path,
            depth,
            manifest.get("images", {}).get(image_path.stem, {}),
        )


def coverage_report(run: Path, solution, depth_dir: Path) -> dict:
    frames_path = run / "frames" / "frames.json"
    records = json.loads(frames_path.read_text()).get("frames", [])
    sfm_report_path = run / "sfm" / "report.json"
    sfm_report = json.loads(sfm_report_path.read_text()) if sfm_report_path.exists() else {}
    shares = []
    error_values = []
    image_count = 0
    for _, _, depth, record in load_mvs(solution, depth_dir):
        image_count += 1
        shares.append(float(np.mean(depth > 0)))
        if record.get("mono_error") is not None:
            error_values.append(float(record["mono_error"]))
    largest_model = sfm_report.get("largest_model", {})
    reprojection = largest_model.get("mean_reprojection_px")
    centers = np.array([camera.centre for camera in solution.cameras])
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1) if len(centers) > 1 else np.array([])
    span = float(np.linalg.norm(np.ptp(centers, axis=0))) if len(centers) else 0.0
    registered_fraction = len(solution.cameras) / len(records) if records else None
    flags = {
        "low_frame_coverage": registered_fraction is not None and registered_fraction < 0.7,
        "high_or_unknown_reprojection_error": reprojection is None or reprojection > 2.0,
        "degenerate_camera_path": len(centers) < 3
        or span < 1e-6
        or (len(steps) and np.median(steps) < 1e-8),
        "sparse_mvs_coverage": not shares or float(np.median(shares)) < 0.05,
    }
    return {
        "run": str(run),
        "geometry_units": "SfM world units (arbitrary unless independently metric-scaled)",
        "depth_source": "geometrically checked multi-view stereo (mvs/)",
        "source_frames": len(records) or None,
        "registered_cameras": len(solution.cameras),
        "registered_fraction": registered_fraction,
        "sparse_points": len(solution.points),
        "mean_reprojection_error_px": reprojection,
        "mvs_images": image_count,
        "mvs_coverage_median": float(np.median(shares)) if shares else 0.0,
        "mvs_coverage_min": float(np.min(shares)) if shares else 0.0,
        "camera_path_span_world_units": span,
        "median_camera_step_world_units": float(np.median(steps)) if len(steps) else None,
        "mvs_mono_relative_error_median": float(np.median(error_values)) if error_values else None,
        "degeneracy_flags": flags,
        "visual_review_required": True,
    }


def command_measure(run: Path, device: str) -> None:
    """Run actual measured MVS depth and its multi-view geometric consistency check."""
    import time

    from spacegen.config import MvsConfig
    from spacegen.mvs import compute_mvs

    run, solution, depth_dir = load_run(run)
    started = time.perf_counter()
    summary = compute_mvs(solution, depth_dir, MvsConfig(), device=device, log=LOGGER.info)
    LOGGER.info("Measured MVS completed in %.1f s: %s", time.perf_counter() - started, summary)


def command_export(run: Path, output: Path) -> None:
    """Package already computed MVS arrays without implying a fusion operation."""
    run, solution, depth_dir = load_run(run)
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    for _, image_path, depth, record in load_mvs(solution, depth_dir):
        target = output / f"{image_path.stem}.npy"
        np.save(target, depth.astype(np.float32))
        entries.append(
            {
                "image": image_path.name,
                "depth": target.name,
                "measured_fraction": float((depth > 0).mean()),
                "mvs": record,
            }
        )
        LOGGER.info("Saved measured MVS depth %s", target)
    if not entries:
        raise ValueError("No MVS depth maps were available; no geometry exported")
    (output / "depth_bundle.json").write_text(
        json.dumps(
            {"source": "geometrically checked MVS", "units": "SfM world units", "images": entries},
            indent=2,
        )
        + "\n"
    )


def command_mesh(
    run: Path, output: Path, voxel_size: float, depth_trunc: float, depth_scale: float
) -> None:
    """Integrate aligned, undistorted RGB/depth views in an Open3D scalable TSDF."""
    if voxel_size <= 0 or depth_trunc <= 0 or depth_scale <= 0:
        raise ValueError("voxel size, depth truncation and depth scale must be positive")
    import open3d as o3d

    run, solution, depth_dir = load_run(run)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=4 * voxel_size,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    integrated = 0
    for camera, image_path, depth, _ in load_mvs(solution, depth_dir):
        rgb_bgr = cv2.imread(str(image_path))
        if rgb_bgr is None:
            raise FileNotFoundError(f"Undistorted RGB image missing: {image_path}")
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != depth.shape:
            rgb = cv2.resize(rgb, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_AREA)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),
            o3d.geometry.Image(depth),
            depth_scale=depth_scale,
            depth_trunc=depth_trunc,
            convert_rgb_to_intensity=False,
        )
        intrinsics = o3d.camera.PinholeCameraIntrinsic(
            camera.width,
            camera.height,
            camera.intrinsics[0, 0],
            camera.intrinsics[1, 1],
            camera.intrinsics[0, 2],
            camera.intrinsics[1, 2],
        )
        volume.integrate(rgbd, intrinsics, camera.world_to_camera)
        integrated += 1
        LOGGER.info("Integrated %d: %s", integrated, image_path.name)
    if not integrated:
        raise ValueError("No checked MVS maps available for TSDF integration")
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    if len(mesh.vertices) < 3 or len(mesh.triangles) == 0:
        raise ValueError(
            "TSDF produced a degenerate/empty mesh; inspect depth and camera alignment"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(output), mesh):
        raise OSError(f"Open3D failed to write mesh: {output}")
    LOGGER.info(
        "Wrote %d vertices, %d triangles to %s", len(mesh.vertices), len(mesh.triangles), output
    )


def command_report(run: Path, output_dir: Path) -> None:
    run, solution, depth_dir = load_run(run)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = coverage_report(run, solution, depth_dir)
    (output_dir / "corridor_depth_report.json").write_text(json.dumps(report, indent=2) + "\n")
    available = []
    for _, image_path, depth, _ in load_mvs(solution, depth_dir):
        del depth
        available.append(image_path)
    if not available:
        raise ValueError("No MVS images available for contact sheet")
    selected = [
        available[index]
        for index in np.linspace(0, len(available) - 1, min(24, len(available)), dtype=int)
    ]
    ranges = []
    for image_path in selected:
        depth = np.load(depth_dir / "mvs" / f"{image_path.stem}.npy").astype(np.float32)
        valid = np.isfinite(depth) & (depth > 0)
        if valid.any():
            ranges.extend(np.percentile(depth[valid], [2, 98]).tolist())
    low, high = np.percentile(ranges, [2, 98]) if ranges else (0.0, 1.0)
    tiles = []
    for image_path in selected:
        depth = np.load(depth_dir / "mvs" / f"{image_path.stem}.npy").astype(np.float32)
        valid = depth > 0
        scaled = np.clip((depth - low) / max(float(high - low), 1e-8), 0, 1)
        visual = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        visual[~valid] = (0, 0, 0)
        rgb = cv2.imread(str(image_path))
        if rgb is not None:
            height, width = depth.shape
            tile_width = 220
            tile_height = max(1, round(tile_width * height / width))
            rgb = cv2.resize(rgb, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
            visual = cv2.resize(visual, (tile_width, tile_height), interpolation=cv2.INTER_NEAREST)
            tile = np.hstack((rgb, visual))
            cv2.putText(
                tile,
                f"{image_path.name} {valid.mean():.0%} | z world units",
                (4, 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
            )
            tiles.append(tile)
    if not tiles:
        raise ValueError("No MVS images available for contact sheet")
    columns = 3
    rows = [tiles[index : index + columns] for index in range(0, len(tiles), columns)]
    blank = np.zeros_like(tiles[0])
    sheet = np.vstack([np.hstack(row + [blank] * (columns - len(row))) for row in rows])
    sheet_path = output_dir / "corridor_depth_contact_sheet.jpg"
    if not cv2.imwrite(str(sheet_path), sheet):
        raise OSError(f"Could not write contact sheet: {sheet_path}")
    LOGGER.info(
        "Wrote report %s and contact sheet %s",
        output_dir / "corridor_depth_report.json",
        sheet_path,
    )
    LOGGER.warning(
        "Inspect the contact sheet and mesh visually; a report does not imply acceptance"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verbose", action="store_true", help="log each processed image")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("measure", "export", "report", "mesh"):
        sub = commands.add_parser(name)
        sub.add_argument("run", type=Path)
        if name == "measure":
            sub.add_argument(
                "--device", default="cuda:0", help="PyTorch MVS device, e.g. cuda:0 or cpu"
            )
        elif name == "export":
            sub.add_argument("--output", type=Path)
        elif name == "report":
            sub.add_argument("--output-dir", type=Path)
        else:
            sub.add_argument("--output", type=Path)
            sub.add_argument("--voxel-size", type=float, default=0.03)
            sub.add_argument("--depth-trunc", type=float, default=8.0)
            sub.add_argument(
                "--depth-scale",
                type=float,
                default=1.0,
                help="divide stored z-depth by this value; default preserves SfM units",
            )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.command == "measure":
        command_measure(args.run, args.device)
    elif args.command == "export":
        command_export(args.run, args.output or args.run / "depth" / "measured_mvs")
    elif args.command == "report":
        command_report(args.run, args.output_dir or args.run / "depth" / "review")
    else:
        command_mesh(
            args.run,
            args.output or args.run / "depth" / "corridor_tsdf.ply",
            args.voxel_size,
            args.depth_trunc,
            args.depth_scale,
        )


if __name__ == "__main__":
    main()
