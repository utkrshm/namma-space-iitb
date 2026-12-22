"""Vendored COLMAP database, focal estimation, mapping and undistortion."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from ..camera_contracts import write_text_atomic


def camera_params(width, height, model):
    focal = 1.2 * max(width, height)
    if model == "SIMPLE_RADIAL":
        return f"{focal},{width / 2},{height / 2},0"
    if model in ("OPENCV", "OPENCV_FISHEYE"):
        return f"{focal},{focal},{width / 2},{height / 2},0,0,0,0"
    if model == "PINHOLE":
        return f"{focal},{focal},{width / 2},{height / 2}"
    raise ValueError(f"Unsupported camera model {model}")


def estimate_focal(fundamentals, width, height):
    if len(fundamentals) < 20:
        return None
    stack = np.stack(fundamentals)
    stack = stack / np.linalg.norm(stack, axis=(1, 2), keepdims=True)

    def cost(focal):
        k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
        values = np.linalg.svd(k.T @ stack @ k, compute_uv=False)
        return float(np.median((values[:, 0] - values[:, 1]) / (values[:, 0] + values[:, 1])))

    coarse = max(width, height) * np.geomspace(0.25, 4, 161)
    best = coarse[np.argmin([cost(f) for f in coarse])]
    fine = np.geomspace(best / 1.02, best * 1.02, 41)
    return float(fine[np.argmin([cost(f) for f in fine])])


def _calibrate_focal(database_path, min_inliers=100):
    import pycolmap

    usable = {
        pycolmap.TwoViewGeometryConfiguration.CALIBRATED,
        pycolmap.TwoViewGeometryConfiguration.UNCALIBRATED,
    }
    with pycolmap.Database.open(database_path) as database:
        cameras = {c.camera_id: c for c in database.read_all_cameras()}
        camera_of = {im.image_id: im.camera_id for im in database.read_all_images()}
        pair_ids, geometries = database.read_two_view_geometries()
        fundamentals = {camera_id: [] for camera_id in cameras}
        for pair_id, geometry in zip(pair_ids, geometries, strict=True):
            first, second = pycolmap.pair_id_to_image_pair(pair_id)
            if (
                camera_of[first] == camera_of[second]
                and geometry.config in usable
                and len(geometry.inlier_matches) >= min_inliers
            ):
                fundamentals[camera_of[first]].append(geometry.F)
        result = {}
        for camera_id, camera in cameras.items():
            guess = float(camera.params[0])
            estimate = estimate_focal(fundamentals[camera_id], camera.width, camera.height)
            replaced = estimate is not None and not 0.87 < estimate / guess < 1.15
            if replaced:
                params = np.array(camera.params, dtype=np.float64)
                params[
                    : 2 if camera.model.name in ("OPENCV", "OPENCV_FISHEYE", "PINHOLE") else 1
                ] = estimate
                camera.params = params
                database.update_camera(camera)
            result[str(camera_id)] = {"guess": guess, "estimate": estimate, "replaced": replaced}
    return result


def supplied_intrinsics(frame):
    """Integer-centred, already resized/rotated PINHOLE intrinsics from ingest."""
    intrinsics = frame.get("intrinsics")
    if not isinstance(intrinsics, dict):
        raise ValueError(f"missing calibrated intrinsics for {frame['name']}")
    try:
        fx, fy, cx, cy = (float(intrinsics[k]) for k in ("fx", "fy", "cx", "cy"))
        pockettrack = frame.get("pockettrack")
        zoom_value = frame.get("zoom")
        if zoom_value is None and isinstance(pockettrack, dict):
            zoom_value = pockettrack.get("zoom")
        zoom = float(zoom_value)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid intrinsics or zoom for {frame['name']}") from exc
    if not np.isfinite([fx, fy, cx, cy, zoom]).all() or min(fx, fy) <= 0:
        raise ValueError(f"invalid intrinsics or zoom for {frame['name']}")
    if abs(zoom - 1) > 1e-4:
        raise ValueError(f"unsupported PocketTrack zoom {zoom} for {frame['name']}; calibrate zoom")
    for key in ("distortion", "distortion_coefficients", "k1", "k2", "p1", "p2"):
        if key in intrinsics and np.any(np.asarray(intrinsics[key]) != 0):
            raise ValueError(f"unsupported distortion metadata {key} for {frame['name']}")
    if not (0 <= cx < frame["width"] and 0 <= cy < frame["height"]):
        raise ValueError(f"principal point outside image for {frame['name']}")
    return fx, fy, cx + 0.5, cy + 0.5


def build_database(folder: Path, images, frames, features, matches, config, calibrated=False):
    import pycolmap

    folder.mkdir(parents=True, exist_ok=True)
    database_path, stamp_path = folder / "database.db", folder / "database.json"
    stamp = {
        "camera_model": config.camera_model,
        "pairs": sorted(f"{i}-{j}:{len(m)}" for (i, j), m in matches.items()),
        "min_inliers": config.min_inliers,
        "ransac_px": config.ransac_px,
        "estimate_focal": config.estimate_focal,
        "calibration": [list(supplied_intrinsics(f)) for f in frames] if calibrated else None,
    }
    if database_path.exists() and stamp_path.exists():
        if json.loads(stamp_path.read_text()).get("inputs") == stamp:
            return database_path
    stamp_path.unlink(missing_ok=True)
    database_path.unlink(missing_ok=True)
    names = [f["name"] for f in frames]
    groups = {}
    for frame in frames:
        params = supplied_intrinsics(frame) if calibrated else None
        groups.setdefault((frame["width"], frame["height"], params), []).append(frame["name"])
    pycolmap.Database.open(database_path).close()
    for (width, height, params), subset in groups.items():
        options = pycolmap.ImageReaderOptions(
            camera_model="PINHOLE" if calibrated else config.camera_model,
            camera_params=",".join(map(str, params))
            if calibrated
            else camera_params(width, height, config.camera_model),
        )
        pycolmap.import_images(database_path, images, pycolmap.CameraMode.SINGLE, subset, options)
    with pycolmap.Database.open(database_path) as database:
        ids = {im.name: im.image_id for im in database.read_all_images()}
        for name, feature in zip(names, features, strict=True):
            database.write_keypoints(ids[name], feature["keypoints"] + 0.5)
        for (i, j), pair_matches in matches.items():
            database.write_matches(ids[names[i]], ids[names[j]], pair_matches)
    pairs_path = folder / "pairs.txt"
    pairs_path.write_text("".join(f"{names[i]} {names[j]}\n" for i, j in matches))
    verification = pycolmap.TwoViewGeometryOptions()
    verification.min_num_inliers = config.min_inliers
    verification.ransac.max_error = 2 * config.ransac_px
    pycolmap.verify_matches(database_path, pairs_path, verification)
    focal = {}
    if config.estimate_focal and not calibrated:
        focal = _calibrate_focal(database_path)
        if any(entry["replaced"] for entry in focal.values()):
            with pycolmap.Database.open(database_path) as database:
                database.clear_two_view_geometries()
            pycolmap.verify_matches(database_path, pairs_path, verification)
    write_text_atomic(stamp_path, json.dumps({"inputs": stamp, "focal": focal}))
    return database_path


def run_mapper(folder, database_path, images, mapper, calibrated=False):
    import pycolmap

    sparse = folder / "sparse"
    if sparse.exists():
        shutil.rmtree(sparse)
    sparse.mkdir(parents=True)
    if mapper == "global":
        options = pycolmap.GlobalPipelineOptions()
        if calibrated:
            options.mapper.bundle_adjustment.refine_focal_length = False
            options.mapper.bundle_adjustment.refine_principal_point = False
            options.mapper.bundle_adjustment.refine_extra_params = False
            options.mapper.bundle_adjustment.ceres.use_gpu = False
            options.mapper.global_positioning.use_gpu = False
        models = pycolmap.global_mapping(database_path, images, sparse, options=options)
    elif mapper == "incremental":
        options = pycolmap.IncrementalPipelineOptions()
        options.ba_global_function_tolerance = 1e-6
        if calibrated:
            options.ba_refine_focal_length = False
            options.ba_refine_principal_point = False
            options.ba_refine_extra_params = False
            options.mapper.abs_pose_refine_focal_length = False
            options.mapper.abs_pose_refine_extra_params = False
        models = pycolmap.incremental_mapping(database_path, images, sparse, options)
    else:
        raise ValueError(f"Unknown mapper {mapper}")
    ordered = sorted(models.values(), key=lambda m: m.num_reg_images(), reverse=True)
    for leftover in sparse.iterdir():
        shutil.rmtree(leftover) if leftover.is_dir() else leftover.unlink()
    for index, model in enumerate(ordered):
        target = sparse / str(index)
        target.mkdir()
        model.write(target)
    return ordered


def undistort(folder, model_dir, images):
    import pycolmap

    target = folder / "undistorted"
    if target.exists():
        shutil.rmtree(target)
    pycolmap.undistort_images(target, model_dir, images, jpeg_quality=95)
    return target
