"""Run an independent-SfM versus supplied-pose Coffee Room floor comparison."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pycolmap

matplotlib.use("Agg")


DEFAULT_CAPTURE = Path("/home/utkarsh/data/room_datasets/coffee_room/iphone/long_capture")
DEFAULT_PIPELINE = Path(__file__).resolve().with_name("pipeline_sfm.py")
PYTHON = Path("/home/utkarsh/r2-wt/depth/spacegen/.venv/bin/python")
SPACEGEN_SRC = "/home/utkarsh/r2-wt/planes/spacegen/src"
OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=DEFAULT_CAPTURE)
    parser.add_argument("--output", type=Path, required=True, help="New, non-existing run directory")
    parser.add_argument("--sfm-model", type=Path, help="Existing independent COLMAP sparse model; otherwise run fresh image-only SfM")
    parser.add_argument("--pipeline", type=Path, default=DEFAULT_PIPELINE)
    parser.add_argument("--wp2-mvsa-dir", type=Path, help="Optional WP2 MVSAnywhere z-depth .npy directory")
    parser.add_argument("--wp2-mvsa-units", choices=("sfm", "meters"), default="sfm",
                        help="WP2 MVSA array units; SfM-unit arrays are converted by the fitted Sim3 scale")
    parser.add_argument("--max-frames", type=int, default=8, help="Maximum reference-depth frames used for clouds and figures")
    parser.add_argument("--max-points-per-frame", type=int, default=12000)
    parser.add_argument("--anchor-threshold", type=float, default=0.08, help="Sim3 camera-center consensus threshold, in supplied world units")
    parser.add_argument("--cell-size", type=float, default=0.10, help="Occupied footprint grid cell size in metres")
    parser.add_argument("--floor-band", type=float, default=0.08, help="Maximum plane distance defining floor support/scoring, in metres")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def validate_pose(pose, label):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"{label} must be a finite 4x4 homogeneous pose")
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError(f"{label} has an invalid homogeneous last row")
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3) or not np.isclose(np.linalg.det(rotation), 1, atol=2e-3):
        raise ValueError(f"{label} rotation must be orthonormal with determinant +1")
    return pose


def homogeneous_pose(pose, label):
    pose = np.asarray(pose, dtype=float)
    if pose.shape == (3, 4):
        promoted = np.eye(4)
        promoted[:3, :] = pose
        pose = promoted
    return validate_pose(pose, label)


def opengl_pose_to_opencv(pose, label="supplied transform"):
    return validate_pose(pose, label) @ OPENGL_TO_OPENCV


def supplied_metadata(capture):
    metadata = json.loads((capture / "transformations_colmap.json").read_text())
    required = ("w", "h", "fl_x", "fl_y", "cx", "cy")
    if any(key not in metadata for key in required):
        raise ValueError(f"Supplied metadata must include pinhole fields {required}")
    if metadata["w"] <= 0 or metadata["h"] <= 0 or metadata["fl_x"] <= 0 or metadata["fl_y"] <= 0:
        raise ValueError("Pinhole image dimensions and focal lengths must be positive")
    if not np.isfinite([metadata[key] for key in ("fl_x", "fl_y", "cx", "cy")]).all():
        raise ValueError("Pinhole intrinsics must be finite")
    frames = {}
    for record in metadata["frames"]:
        frame_id = Path(record["file_path"]).stem
        # transformations_colmap uses OpenGL camera axes; pycolmap and the
        # depth unprojection below use OpenCV (+x right, +y down, +z forward).
        frames[frame_id] = opengl_pose_to_opencv(record["transform_matrix"], f"{frame_id} transform")
    return metadata, frames


def read_model(model_path):
    model = pycolmap.Reconstruction()
    model.read(str(model_path))
    return model


def camera_records(model):
    records = {}
    for image in model.images.values():
        if not image.has_pose:
            continue
        camera_to_world = homogeneous_pose(
            image.cam_from_world().inverse().matrix(), f"SfM pose for {image.name}")
        camera = model.cameras[image.camera_id]
        if camera.model_name != "PINHOLE":
            raise ValueError(f"Independent model camera {camera.camera_id} is {camera.model_name}, not PINHOLE")
        params = np.asarray(camera.params, dtype=float)
        if params.shape != (4,) or not np.isfinite(params).all() or params[0] <= 0 or params[1] <= 0:
            raise ValueError(f"Camera {camera.camera_id} has invalid PINHOLE parameters")
        records[Path(image.name).stem] = {
            "camera_to_world": camera_to_world,
            "fx": float(params[0]), "fy": float(params[1]),
            "cx": float(params[2]), "cy": float(params[3]),
            "width": int(camera.width), "height": int(camera.height),
            "image_name": image.name, "camera_model": camera.model_name,
        }
    return records


def prepare_pose_admission(model, frames, min_points, image_evidence, continuity, pose_admission):
    """Prepare evidence and anchor context exactly as the production loader does."""
    video = bool(frames) and all(frame.get("timestamp_s") is not None for frame in frames)
    isolated = set(continuity(model, frames)["isolated"]) if video else set()
    evidence_by_id = {
        image.image_id: image_evidence(model, image)
        for image in model.images.values()
        if image.has_pose
    }
    strong_anchor_ids = set()
    for image in model.images.values():
        evidence = evidence_by_id.get(image.image_id)
        if evidence is None or image.name in isolated:
            continue
        if (
            evidence["invalid_observations"] == 0
            and evidence["inliers"] >= min_points
            and evidence["inlier_cells"] >= 4
            and evidence["median_residual_px"] is not None
            and np.isfinite(evidence["median_residual_px"])
            and evidence["median_residual_px"] <= 2.0
            and np.all(np.isfinite(image.projection_center()))
        ):
            strong_anchor_ids.add(image.image_id)
    decisions = {}
    for image in model.images.values():
        outcome = pose_admission(
            model, image, frames, min_points, evidence_by_id,
            strong_anchor_ids, isolated,
        )
        # Production load_solution applies this same continuity exclusion after
        # pose_admission; carry it into the per-frame result as an explicit reason.
        if image.name in isolated:
            outcome = {**outcome, "status": "reject", "accepted": False,
                       "reason": "isolated_by_production_continuity"}
        decisions[image.name] = outcome
    return decisions, strong_anchor_ids, isolated, video


def load_depth_map(path, source, image_shape, sfm_scale=1.0, mvsa_units="sfm"):
    path = Path(path)
    if source == "reference_depth":
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
            raise ValueError(f"Reference depth must be uint16 camera-z millimetres: {path}")
        depth = depth.astype(np.float32) / 1000.0
    elif source == "wp2_mvsa":
        depth = np.load(path, allow_pickle=False)
        if depth.ndim != 2 or not np.issubdtype(depth.dtype, np.number):
            raise ValueError(f"WP2 MVSA depth must be a numeric 2D z-depth array: {path}")
        depth = depth.astype(np.float32)
        if mvsa_units == "sfm":
            depth *= sfm_scale
        elif mvsa_units != "meters":
            raise ValueError(f"Unsupported WP2 MVSA depth units: {mvsa_units}")
    else:
        raise ValueError(f"Unsupported depth evidence source: {source}")

    if depth.shape != tuple(image_shape):
        depth = cv2.resize(depth, (int(image_shape[1]), int(image_shape[0])), interpolation=cv2.INTER_NEAREST)
    return depth


def depth_cloud(depth_meters, rgb_path, camera_to_world, fx, fy, cx, cy,
                limit=18000, rng=None, sample_indices=None):
    depth_meters = np.asarray(depth_meters, dtype=np.float32)
    if depth_meters.ndim != 2:
        raise ValueError("Depth map must be a 2D z-depth array")
    valid = np.isfinite(depth_meters) & (depth_meters > 0)
    v, u = np.nonzero(valid)
    if sample_indices is not None:
        u, v = u[sample_indices], v[sample_indices]
    elif len(u) > limit:
        selected = (rng or np.random.default_rng(0)).choice(len(u), limit, replace=False)
        u, v = u[selected], v[selected]
    z = depth_meters[v, u].astype(np.float64)
    camera_points = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
    world = camera_points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb is None:
        raise ValueError(f"Could not read RGB frame: {rgb_path}")
    h, w = depth_meters.shape
    if rgb.shape[:2] != (h, w):
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    return world, depth_meters, valid, rgb[:, :, ::-1]


def floor_basis(normal):
    normal = np.asarray(normal, float)
    normal = normal / np.linalg.norm(normal)
    reference = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    axis_x = np.cross(normal, reference)
    axis_x /= np.linalg.norm(axis_x)
    axis_y = np.cross(normal, axis_x)
    return normal, axis_x, axis_y


def footprint_cells(estimate, points, cell_size, shared_origin, shared_x, shared_y, support_band):
    residual = points @ estimate.normal - estimate.offset
    near_floor = np.abs(residual) <= support_band
    projected = points[near_floor] - residual[near_floor, None] * estimate.normal
    coordinates = np.stack(((projected - shared_origin) @ shared_x,
                            (projected - shared_origin) @ shared_y), axis=-1)
    cells = np.unique(np.floor(coordinates / cell_size).astype(int), axis=0) if len(coordinates) else np.empty((0, 2), int)
    return cells, near_floor, residual


def plane_metrics(estimate, points, cells, near_floor, residual, cell_size):
    normal = np.asarray(estimate.normal, float)
    return {
        "found": bool(estimate.found), "confidence": float(estimate.confidence),
        "normal": normal.tolist(), "offset": float(estimate.offset),
        "camera_height": float(estimate.camera_height), "source_point_count": len(points),
        "median_abs_source_residual_m": float(np.median(np.abs(residual))),
        "floor_band_median_abs_source_residual_m": float(np.median(np.abs(residual[near_floor]))) if near_floor.any() else None,
        "source_residual_p90_m": float(np.percentile(np.abs(residual), 90)),
        "floor_band_point_count": int(near_floor.sum()), "occupied_cell_count": len(cells), "cell_size_m": float(cell_size),
        "footprint_bounds_cells": [[int(cells[:, i].min()), int(cells[:, i].max())] for i in range(2)] if len(cells) else [],
        "occupied_cells_shared_basis": cells.tolist(),
        "evidence": estimate.evidence,
    }


def cell_membership(points, shared_origin, shared_x, shared_y, cell_size, supported_cells):
    coordinates = np.stack(((points - shared_origin) @ shared_x,
                            (points - shared_origin) @ shared_y), axis=-1)
    cells = np.floor(coordinates / cell_size).astype(np.int64)
    pair_dtype = np.dtype([("x", np.int64), ("y", np.int64)])
    return np.isin(cells.view(pair_dtype).reshape(-1),
                   np.asarray(supported_cells, dtype=np.int64).reshape(-1).view(pair_dtype)).reshape(cells.shape[:2])


def plane_depth_image(normal, offset, camera_to_world, fx, fy, cx, cy, shape,
                      cell_size, supported_cells, shared_origin, shared_x, shared_y,
                      ref_depth, ref_mask):
    h, w = shape
    yy, xx = np.indices((h, w), dtype=float)
    rays_camera = np.stack(((xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)), axis=-1)
    rays_world = rays_camera @ camera_to_world[:3, :3].T
    origin = camera_to_world[:3, 3]
    denominator = rays_world @ normal
    numerator = offset - origin @ normal
    depth = np.divide(numerator, denominator, out=np.full((h, w), np.nan), where=np.abs(denominator) > 1e-9)
    candidate = (depth > 0) & np.isfinite(depth)
    world = origin + rays_world * np.nan_to_num(depth, nan=0)[..., None]
    supported = cell_membership(world, shared_origin, shared_x, shared_y, cell_size, supported_cells) & candidate
    occluded = supported & ref_mask & (ref_depth + 0.03 < depth)
    visible = supported & ~occluded
    depth[~visible] = np.nan
    return depth, visible, occluded, supported


def plot_frame(path, frame_id, rgb, ref_depth, ref_mask, records, metadata,
               supplied_poses, estimates, support_cells, cell_size,
               shared_origin, shared_x, shared_y, figure_dir):
    h, w = ref_depth.shape
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), constrained_layout=True)
    axes[0, 0].imshow(rgb); axes[0, 0].set_title(f"{frame_id} RGB")
    axes[0, 1].imshow(np.ma.masked_where(~ref_mask, ref_depth), cmap="viridis", vmin=0.2, vmax=8)
    axes[0, 1].set_title("Reference depth (m); zero masked")
    pose_matrix = supplied_poses[frame_id]
    reference_camera = {"fx": metadata["fl_x"], "fy": metadata["fl_y"], "cx": metadata["cx"], "cy": metadata["cy"]}
    proposed_camera = records[frame_id]
    for idx, (label, camera_to_world, camera_params, estimate, cells) in enumerate((
        ("Supplied-pose plane", pose_matrix, reference_camera, estimates["supplied"], support_cells["supplied"]),
        ("Independent-SfM plane", proposed_camera["camera_to_world_aligned"], proposed_camera, estimates["independent"], support_cells["independent"]),
    )):
        plane_depth, visible, occluded, supported = plane_depth_image(
            estimate.normal, estimate.offset, camera_to_world,
            camera_params["fx"], camera_params["fy"], camera_params["cx"], camera_params["cy"],
            (h, w), cell_size, cells, shared_origin, shared_x, shared_y, ref_depth, ref_mask)
        overlay = rgb.copy()
        overlay[visible] = (0.55 * overlay[visible] + 0.45 * np.array([255, 55, 20])).astype(np.uint8)
        axes[1, idx + 2].imshow(overlay)
        axes[1, idx + 2].set_title(f"{label}: supported, unoccluded (red)")
        axes[0, idx + 2].imshow(np.ma.masked_invalid(plane_depth), cmap="viridis", vmin=0.2, vmax=8)
        axes[0, idx + 2].set_title(f"{label} supported depth (m)")
        cv2.imwrite(str(figure_dir / f"{frame_id}_{'supplied' if idx == 0 else 'sfm'}_supported_mask.png"), visible.astype(np.uint8) * 255)
        cv2.imwrite(str(figure_dir / f"{frame_id}_{'supplied' if idx == 0 else 'sfm'}_occluded_mask.png"), occluded.astype(np.uint8) * 255)
        cv2.imwrite(str(figure_dir / f"{frame_id}_{'supplied' if idx == 0 else 'sfm'}_unsupported_mask.png"), (~supported).astype(np.uint8) * 255)
    for ax in axes.flat:
        ax.set_axis_off()
    fig.colorbar(axes[0, 1].images[0], ax=[axes[0, 1], axes[0, 2], axes[0, 3]], label="Camera z depth (m)", shrink=0.7)
    fig.suptitle("Depth uses shared 0.2–8 m limits; overlays are footprint-supported and hidden behind measured foreground")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    from alignment import robust_sim3

    args = parse_args()
    if not PYTHON.is_file():
        raise FileNotFoundError(f"Required pycolmap Python is missing: {PYTHON}")
    if args.max_frames < 1 or args.max_points_per_frame < 1 or args.cell_size <= 0 or args.floor_band <= 0:
        raise ValueError("--max-frames, --max-points-per-frame, --cell-size and --floor-band must be positive")
    args.capture = args.capture.resolve()
    args.output = args.output.resolve()
    if args.wp2_mvsa_dir is not None:
        args.wp2_mvsa_dir = args.wp2_mvsa_dir.resolve()
        if not args.wp2_mvsa_dir.is_dir():
            raise FileNotFoundError(f"WP2 MVSA directory does not exist: {args.wp2_mvsa_dir}")
    if args.output.is_relative_to(args.capture) or args.capture.is_relative_to(args.output):
        raise ValueError(f"Run output and source capture must be separate: {args.output}, {args.capture}")
    if not args.capture.is_dir():
        raise FileNotFoundError(f"Capture directory does not exist: {args.capture}")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite run output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.mkdir()
    (args.output / "figures").mkdir()

    if args.sfm_model:
        sfm_dir = args.sfm_model.resolve()
    else:
        if not args.pipeline.is_file():
            raise FileNotFoundError(f"Independent SfM pipeline is missing: {args.pipeline}")
        sfm_work = args.output / "sfm-work"
        environment = os.environ.copy()
        environment["EVAL_DATA"] = str(args.capture)
        environment["EVAL_OUT"] = str(sfm_work)
        subprocess.run([str(PYTHON), str(args.pipeline.resolve())], env=environment, check=True)
        sfm_dir = sfm_work / "sfm" / "sparse" / "0"
        if not sfm_dir.exists():
            candidates = sorted((sfm_work / "sfm" / "sparse").glob("*"))
            if candidates:
                sfm_dir = candidates[0]
    model = read_model(sfm_dir)
    independent_records = camera_records(model)
    metadata, supplied_poses = supplied_metadata(args.capture)
    mismatched_camera_sizes = {
        frame: [record["width"], record["height"]]
        for frame, record in independent_records.items()
        if record["width"] != metadata["w"] or record["height"] != metadata["h"]
    }
    if mismatched_camera_sizes:
        raise ValueError(f"SfM PINHOLE camera dimensions disagree with input images: {mismatched_camera_sizes}")
    sys.path.insert(0, SPACEGEN_SRC)
    from spacegen.floor import estimate_floor
    from spacegen.sfm.solve import _image_evidence, continuity, pose_admission

    frame_records = [{"name": Path(item["file_path"]).name, "position": index,
                      "timestamp_s": item.get("timestamp_s", item.get("timestamp"))}
                     for index, item in enumerate(metadata["frames"])]
    admission_by_name, strong_anchor_ids, isolated_names, has_timestamps = prepare_pose_admission(
        model, frame_records, 30, _image_evidence, continuity, pose_admission)
    admission = {}
    legacy_frames = set()
    for image in model.images.values():
        frame = Path(image.name).stem
        admission[frame] = admission_by_name[image.name]
        if image.has_pose and image.num_points3D >= 30:
            legacy_frames.add(frame)
    evidence_frames = {frame for frame, outcome in admission.items() if outcome.get("accepted")}
    registered = set(independent_records)
    reference_paths = {path.stem: path for path in (args.capture / "reference_depth").glob("frame_*.png")}
    wp2_paths = ({path.stem: path for path in args.wp2_mvsa_dir.glob("frame_*.npy")}
                 if args.wp2_mvsa_dir else {})
    depth_sources = {}
    for frame in supplied_poses:
        if frame in reference_paths:
            depth_sources[frame] = (reference_paths[frame], "reference_depth")
        elif frame in wp2_paths:
            depth_sources[frame] = (wp2_paths[frame], "wp2_mvsa")
    reference_ids = sorted(reference_paths)
    invalid_depth_sources = {}
    valid_depth_sources = {}
    for frame, (path, source) in depth_sources.items():
        try:
            candidate_depth = load_depth_map(
                path, source, (int(metadata["h"]), int(metadata["w"])),
                sfm_scale=1.0, mvsa_units=args.wp2_mvsa_units)
        except (OSError, ValueError) as error:
            invalid_depth_sources[frame] = str(error)
            continue
        if np.any(np.isfinite(candidate_depth) & (candidate_depth > 0)):
            valid_depth_sources[frame] = (path, source)
        else:
            invalid_depth_sources[frame] = "depth map has no finite positive z values"
    depth_sources = valid_depth_sources
    unsupported_depth_frames = sorted(set(supplied_poses) - set(depth_sources))
    # Only the WP3a evidence decision determines SfM evaluation-frame admission.
    # Supplied-pose alignment residuals are never used to keep/drop an SfM frame.
    selected_candidates = sorted(set(depth_sources) & registered & evidence_frames)
    if len(selected_candidates) < 3:
        raise RuntimeError(f"WP3a evidence admission leaves fewer than three reference-depth frames: {len(selected_candidates)}")

    anchor_frames = sorted(set(supplied_poses) & registered & evidence_frames)
    if len(anchor_frames) < 3:
        raise RuntimeError(f"WP3a evidence admission leaves fewer than three alignment anchors: {len(anchor_frames)}")
    source_centres = np.array([independent_records[f]["camera_to_world"][:3, 3] for f in anchor_frames])
    target_centres = np.array([supplied_poses[f][:3, 3] for f in anchor_frames])
    scale, rotation, translation, anchor_inliers, anchor_residuals = robust_sim3(
        source_centres, target_centres, args.anchor_threshold, seed=args.seed)
    aligned_records = {}
    for frame, record in independent_records.items():
        pose = record["camera_to_world"].copy()
        pose[:3, :3] = rotation @ pose[:3, :3]
        pose[:3, 3] = scale * (rotation @ pose[:3, 3]) + translation
        aligned_records[frame] = {**record, "camera_to_world_aligned": pose}

    selected_ids = [selected_candidates[index] for index in
                    np.unique(np.linspace(0, len(selected_candidates) - 1,
                                          min(args.max_frames, len(selected_candidates))).round().astype(int))]
    rng = np.random.default_rng(args.seed)
    supplied_cameras, estimated_cameras = [], []
    supplied_clouds, estimated_clouds = [], []
    frame_visuals = {}
    selected_depth_sources = {}
    for frame in selected_ids:
        depth_path, depth_source = depth_sources[frame]
        image_path = args.capture / "images" / f"{frame}.jpg"
        depth_meters = load_depth_map(
            depth_path, depth_source, (int(metadata["h"]), int(metadata["w"])),
            sfm_scale=scale, mvsa_units=args.wp2_mvsa_units)
        _, valid_x = np.nonzero(np.isfinite(depth_meters) & (depth_meters > 0))
        count = min(len(valid_x), args.max_points_per_frame)
        sample_indices = rng.choice(len(valid_x), count, replace=False) if count else np.empty(0, dtype=int)
        intrinsics = {"fx": metadata["fl_x"], "fy": metadata["fl_y"], "cx": metadata["cx"], "cy": metadata["cy"]}
        reference_cloud, depth, valid_mask, rgb = depth_cloud(
            depth_meters, image_path, supplied_poses[frame], **intrinsics, sample_indices=sample_indices)
        estimate_record = aligned_records[frame]
        estimate_cloud, _, _, _ = depth_cloud(
            depth_meters, image_path, estimate_record["camera_to_world_aligned"],
            estimate_record["fx"], estimate_record["fy"], estimate_record["cx"], estimate_record["cy"],
            sample_indices=sample_indices)
        if depth.shape != (int(metadata["h"]), int(metadata["w"])):
            raise ValueError(f"Depth dimensions {depth.shape} disagree with supplied pinhole metadata")
        supplied_clouds.append(reference_cloud)
        estimated_clouds.append(estimate_cloud)
        supplied_cameras.append(supplied_poses[frame])
        estimated_cameras.append(estimate_record["camera_to_world_aligned"])
        frame_visuals[frame] = (rgb, depth, valid_mask)
        selected_depth_sources[frame] = depth_source
        cv2.imwrite(str(args.output / "figures" / f"{frame}_depth_valid_mask.png"), valid_mask.astype(np.uint8) * 255)
    supplied_points = np.vstack(supplied_clouds)
    estimated_points = np.vstack(estimated_clouds)

    supplied_estimate = estimate_floor(np.asarray(supplied_cameras), supplied_points, seed=args.seed)
    recovered_estimate = estimate_floor(np.asarray(estimated_cameras), estimated_points, seed=args.seed)
    shared_normal, shared_x, shared_y = floor_basis(supplied_estimate.normal)
    shared_origin = shared_normal * supplied_estimate.offset
    supplied_cells, supplied_near, supplied_residual = footprint_cells(
        supplied_estimate, supplied_points, args.cell_size, shared_origin, shared_x, shared_y, args.floor_band)
    recovered_cells, recovered_near, recovered_residual = footprint_cells(
        recovered_estimate, estimated_points, args.cell_size, shared_origin, shared_x, shared_y, args.floor_band)
    supplied_metrics = plane_metrics(supplied_estimate, supplied_points, supplied_cells,
                                     supplied_near, supplied_residual, args.cell_size)
    recovered_metrics = plane_metrics(recovered_estimate, estimated_points, recovered_cells,
                                      recovered_near, recovered_residual, args.cell_size)

    # A fixed floor-only reference subset is selected solely from supplied-pose
    # depth points near the supplied-pose reference plane, then reused unchanged
    # to score both planes. No estimated camera is admitted/rejected by this score.
    floor_reference_mask = np.abs(supplied_points @ supplied_estimate.normal - supplied_estimate.offset) <= args.floor_band
    if floor_reference_mask.sum() < 10:
        raise RuntimeError(f"Too few points in fixed supplied-pose floor reference subset: {floor_reference_mask.sum()}")
    fixed_floor_points = supplied_points[floor_reference_mask]
    baseline_floor_residual = fixed_floor_points @ supplied_estimate.normal - supplied_estimate.offset
    recovered_floor_residual = fixed_floor_points @ recovered_estimate.normal - recovered_estimate.offset
    recovered_metrics["fixed_floor_reference_score"] = {
        "reference_point_count": len(fixed_floor_points),
        "floor_band_m": args.floor_band,
        "baseline_median_abs_plane_distance_m": float(np.median(np.abs(baseline_floor_residual))),
        "recovered_median_abs_plane_distance_m": float(np.median(np.abs(recovered_floor_residual))),
        "recovered_p90_abs_plane_distance_m": float(np.percentile(np.abs(recovered_floor_residual), 90)),
    }
    supplied_metrics["fixed_floor_reference_score"] = {
        "reference_point_count": len(fixed_floor_points),
        "floor_band_m": args.floor_band,
        "baseline_median_abs_plane_distance_m": float(np.median(np.abs(baseline_floor_residual))),
    }

    support_cells = {"supplied": supplied_cells, "independent": recovered_cells}
    estimates = {"supplied": supplied_estimate, "independent": recovered_estimate}
    for frame in selected_ids:
        plot_frame(args.output / "figures" / f"{frame}_floor_overlay.png", frame,
                   *frame_visuals[frame], aligned_records, metadata, supplied_poses,
                   estimates, support_cells, args.cell_size, shared_origin,
                   shared_x, shared_y, args.output / "figures")
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(supplied_cells[:, 0], supplied_cells[:, 1], s=7, label="Supplied-pose floor-band cells", alpha=0.65)
    ax.scatter(recovered_cells[:, 0], recovered_cells[:, 1], s=7, label="SfM floor-band cells", alpha=0.65)
    ax.set_aspect("equal"); ax.set_xlabel("Shared floor basis cell X"); ax.set_ylabel("Shared floor basis cell Y")
    ax.set_title(f"Observed points within ±{args.floor_band:g} m; shared {args.cell_size:g} m grid")
    ax.legend()
    fig.savefig(args.output / "figures" / "top_down_footprint.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    orientation_errors_deg = []
    comparison_frames = sorted(set(selected_candidates) & set(aligned_records))
    center_errors = []
    for frame in comparison_frames:
        estimated_pose = aligned_records[frame]["camera_to_world_aligned"]
        supplied_pose = supplied_poses[frame]
        center_errors.append(float(np.linalg.norm(estimated_pose[:3, 3] - supplied_pose[:3, 3])))
        cosine = np.clip((np.trace(supplied_pose[:3, :3].T @ estimated_pose[:3, :3]) - 1) / 2, -1, 1)
        orientation_errors_deg.append(float(np.degrees(np.arccos(cosine))))
    orientation_errors_deg = np.asarray(orientation_errors_deg)
    anchor_error_values = anchor_residuals
    plane_angle_deg = float(np.degrees(np.arccos(np.clip(
        np.dot(supplied_estimate.normal, recovered_estimate.normal), -1, 1))))
    evidence_counts = {}
    for outcome in admission.values():
        status = outcome.get("status", "unknown")
        evidence_counts[status] = evidence_counts.get(status, 0) + 1
    admission_summary = {
        frame: {key: outcome.get(key) for key in
                ("status", "accepted", "reason", "inliers", "inlier_cells", "median_residual_px")}
        for frame, outcome in admission.items()
    }
    report = {
        "created_utc": datetime.now(UTC).isoformat(), "capture": str(args.capture), "independent_model": str(sfm_dir),
        "method": "Independent RGB-only COLMAP model; WP3a per-image pose_admission; supplied transformations used for Sim3 alignment and the explicitly labeled reference comparison.",
        "pinhole_validation": {"sfm_camera_models": sorted({record["camera_model"] for record in independent_records.values()}),
                              "supplied_camera_model_label": metadata.get("camera_model"),
                              "supplied_intrinsics_used": [metadata["fl_x"], metadata["fl_y"], metadata["cx"], metadata["cy"]],
                              "distortion_coefficients_present": any(key in metadata for key in ("k1", "k2", "p1", "p2", "distortion_params"))},
         "admission": {"policy": "spacegen.sfm.solve.pose_admission with production-loader evidence/anchor/continuity preparation",
                       "strong_anchor_count": len(strong_anchor_ids), "isolated_by_production_continuity": sorted(isolated_names),
                       "real_frame_timestamps_available": has_timestamps,
                      "baseline_legacy_rule": "has_pose and num_points3D >= 30",
                      "baseline_legacy_count": len(legacy_frames), "recovered_evidence_admitted_count": len(evidence_frames),
                      "recovered_evidence_status_counts": evidence_counts, "per_frame": admission_summary,
                      "alignment_anchor_policy": "evidence-admitted camera-center pairs only; consensus mask estimates the Sim3 and is not used to filter comparison frames",
                      "alignment_anchor_candidates": len(anchor_frames), "alignment_anchor_inliers": int(anchor_inliers.sum()),
                      "alignment_anchor_inlier_frames": [f for f, ok in zip(anchor_frames, anchor_inliers) if ok],
                      "alignment_anchor_outliers": [f for f, ok in zip(anchor_frames, anchor_inliers) if not ok]},
        "alignment": {"scale": float(scale), "rotation": rotation.tolist(), "translation": translation.tolist(),
                      "final_inlier_median_center_error": float(np.median(anchor_error_values[anchor_inliers])),
                      "final_inlier_p90_center_error": float(np.percentile(anchor_error_values[anchor_inliers], 90)),
                      "all_evidence_anchor_median_center_error": float(np.median(anchor_error_values)),
                      "pose_relative_errors_after_alignment": {
                          "camera_center_median_supplied_units": float(np.median(center_errors)),
                          "camera_center_p90_supplied_units": float(np.percentile(center_errors, 90)),
                          "orientation_median_deg": float(np.median(orientation_errors_deg)),
                          "orientation_p90_deg": float(np.percentile(orientation_errors_deg, 90)),
                       }},
        "frames": {"available_reference_depth": len(reference_ids), "available_wp2_mvsa_depth": len(wp2_paths),
                   "wp2_mvsa_directory": str(args.wp2_mvsa_dir) if args.wp2_mvsa_dir else None,
                   "wp2_mvsa_units": args.wp2_mvsa_units if args.wp2_mvsa_dir else None,
                   "depth_source_selection": "reference_depth first; optional WP2 MVSA only as fallback for frames with no reference map; one map source shared by both pose arms",
                   "depth_source_by_frame": selected_depth_sources,
                   "dropped_for_missing_depth_map": len(unsupported_depth_frames),
                   "dropped_invalid_depth_maps": invalid_depth_sources,
                   "registered_cameras": len(registered),
                    "wp3a_evidence_admitted_with_depth_evidence": len(selected_candidates),
                   "used_for_both_floor_estimates_and_scores": selected_ids,
                   "same_frames_for_both_candidates": True,
                    "depth_encoding": "reference_depth: uint16 z millimetres; WP2 MVSA: positive z-depth .npy in declared units; zero/nonfinite invalid",
                   "same_depth_pixel_samples_for_both_pose_tracks": True},
        "floor_estimates": {"baseline_supplied_pose": supplied_metrics, "recovered_independent_sfm_pose": recovered_metrics,
                            "normal_agreement_degrees": plane_angle_deg,
                            "baseline_vs_recovered_floor_score": {"floor_normal_angle_deg": plane_angle_deg,
                                "baseline_median_floor_evidence_distance_m": supplied_metrics["fixed_floor_reference_score"]["baseline_median_abs_plane_distance_m"],
                                "recovered_median_floor_evidence_distance_m": recovered_metrics["fixed_floor_reference_score"]["recovered_median_abs_plane_distance_m"],
                                "floor_evidence_points": int(floor_reference_mask.sum())}},
        "provenance_and_limitations": [
            "Reference depth is mesh-rendered input evidence, not independent metric ground truth. Any optional WP2 MVSA fallback is input evidence too; each frame's same map is used by both pose arms.",
            "The scored fixed subset comprises supplied-pose depth-evidence points within the configured floor band around the supplied-pose baseline plane. This source-derived selection is not an independent truth set or holdout.",
            "The SfM poses are independently reconstructed from RGB only; WP3a pose admission uses SfM reprojection and track evidence, not supplied-pose errors. Sim3 is fitted only on evidence-admitted centers.",
            "Reference-depth metres are not multiplied by SfM gauge scale. Optional MVSA arrays declared in SfM units are multiplied by the fitted Sim3 scale once, identically for both arms.",
            "Footprints include only points within the configured distance of each estimated floor and use one shared basis and origin; they do not assert continuous floor coverage.",
            "Plane overlays are restricted to each candidate's occupied supported cells and hidden where valid measured depth is in front of the plane by >3 cm.",
            "Supplied metadata labels the lens model as OPENCV, but the available file supplies only fx/fy/cx/cy; no distortion correction is possible, so pinhole projection is an approximation.",
            (f"WP2 MVSA maps found: {len(wp2_paths)}; selected fallback frames: {sum(v == 'wp2_mvsa' for v in selected_depth_sources.values())}. "
             + ("No MVSA directory was supplied; frames without reference maps and WP2 maps were dropped. DA2 relative-depth maps are not admitted without metric calibration."
                if args.wp2_mvsa_dir is None else
                f"MVSA unit assumption: {args.wp2_mvsa_units}; SfM-unit maps are multiplied by the fitted Sim3 scale for both arms. DA2 maps are not admitted without metric calibration.")),
            "No image holdout or independent surveyed plane truth was available; this experiment is agreement evidence only.",
        ],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, default=json_default) + "\n")
    markdown = ["# Coffee Room floor-completion benchmark", "",
                f"- Capture: `{args.capture}`", f"- Independent model: `{sfm_dir}`",
                f"- WP3a evidence-admitted depth frames: {len(selected_candidates)}; used for both: {', '.join(selected_ids)}",
                f"- Depth sources used: {json.dumps(selected_depth_sources, sort_keys=True)}; dropped for missing depth: {len(unsupported_depth_frames)}",
                f"- WP3a accepted poses: {len(evidence_frames)}; legacy baseline poses (≥30 points): {len(legacy_frames)}",
                f"- Sim3 evidence-admitted alignment anchors: {int(anchor_inliers.sum())}/{len(anchor_frames)}; inlier median center error: {report['alignment']['final_inlier_median_center_error']:.4f} supplied units",
                "", "## Floor estimates", "",
                "| Candidate | Found | Confidence | Normal | Offset | Height | Observed cells | Median source residual |",
                "|---|---:|---:|---|---:|---:|---:|---:|"]
    for label, metrics in (("Baseline supplied poses", supplied_metrics), ("Recovered independent SfM", recovered_metrics)):
        markdown.append(f"| {label} | {metrics['found']} | {metrics['confidence']:.3f} | {np.round(metrics['normal'], 4).tolist()} | {metrics['offset']:.4f} | {metrics['camera_height']:.4f} | {metrics['occupied_cell_count']} | {metrics['median_abs_source_residual_m']:.4f} m |")
    markdown.extend(["", f"Fixed floor-only reference subset: {floor_reference_mask.sum()} points within ±{args.floor_band:g} m of baseline floor.",
                     f"Baseline median plane residual: {supplied_metrics['fixed_floor_reference_score']['baseline_median_abs_plane_distance_m']:.4f} m; recovered: {recovered_metrics['fixed_floor_reference_score']['recovered_median_abs_plane_distance_m']:.4f} m; plane angle: {plane_angle_deg:.3f}°."])
    markdown.extend(["", "## Limitations", ""] + [f"- {limitation}" for limitation in report["provenance_and_limitations"]] + ["", "## Figures", "", "Each selected frame has RGB/reference-depth/plane-depth and projected-plane overlays with fixed 0.2–8 m depth limits. `top_down_footprint.png` displays observed cells only.", ""])
    (args.output / "report.md").write_text("\n".join(markdown))
    (args.output / "COMPLETE").write_text("Benchmark stage completed; see report.json and report.md.\n")
    print(f"Wrote benchmark reports and {len(list((args.output / 'figures').glob('*.png')))} figures to {args.output}")


if __name__ == "__main__":
    main()
