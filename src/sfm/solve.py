"""Spacegen camera solve: ALIKED/LightGlue, retrieval loops, COLMAP, undistortion.

Only the camera engine is vendored: no scene-plane priors or admission evidence
policy. The default handoff keeps finite registered poses, except isolated video
poses diagnosed by the donor's trajectory continuity check.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from ..camera_config import SfmConfig
from ..camera_contracts import Camera, write_text_atomic
from .features import build_pairs, extract_features, global_descriptors, load_features, match_pairs
from .loops import check_loops
from .mapping import build_database, run_mapper, supplied_intrinsics, undistort


def _solve(folder, images, frames, features, matches, config, mapper, calibrated=False):
    database = build_database(folder, images, frames, features, matches, config, calibrated)
    return run_mapper(folder, database, images, mapper, calibrated)


def continuity(model, frames):
    order = {f["name"]: f["position"] for f in frames}
    images = sorted(
        (im for im in model.images.values() if im.has_pose and im.name in order),
        key=lambda im: order[im.name],
    )
    if len(images) < 8:
        return {"median_step": None, "jumps": [], "isolated": []}
    centres = np.stack([im.projection_center() for im in images])
    positions = np.array([order[im.name] for im in images])
    steps = np.linalg.norm(np.diff(centres, axis=0), axis=1) / np.maximum(np.diff(positions), 1)
    median = float(np.median(steps)) + 1e-12
    isolated = set()
    for k in range(len(images)):
        neighbours = [j for j in range(max(0, k - 3), min(len(images), k + 4)) if j != k]
        distance = np.median(np.linalg.norm(centres[neighbours] - centres[k], axis=1))
        if distance > 20 * median:
            isolated.add(k)
    jumps = [
        images[k + 1].name
        for k in range(len(steps))
        if steps[k] > 12 * median and k not in isolated and k + 1 not in isolated
    ]
    return {
        "median_step": median,
        "jumps": jumps,
        "isolated": [images[k].name for k in sorted(isolated)],
    }


def _quality(models, frames, video):
    if not models:
        return (0.0, 0.0)
    errors = [p.error for p in models[0].points3D.values()]
    error = float(np.mean(errors)) if errors else 0.0
    share = models[0].num_reg_images() / len(frames)
    if video:
        check = continuity(models[0], frames)
        share -= 0.02 * len(check["jumps"]) + len(check["isolated"]) / len(frames)
    return (round(share, 2), -error)


def _map_with_fallbacks(output, images, frames, features, matches, config, calibrated=False):
    other = "incremental" if config.mapper == "global" else "global"
    attempts = [(config.camera_model, config.mapper), (config.camera_model, other)]
    if not calibrated and config.fisheye_fallback and config.camera_model != "OPENCV_FISHEYE":
        attempts.append(("OPENCV_FISHEYE", config.mapper))
    video = all(f.get("timestamp_s") is not None for f in frames)
    best, best_key, best_folder, tried = [], None, output, {}
    for number, (lens, mapper) in enumerate(attempts):
        folder = output if number == 0 else output / f"retry_{lens.lower()}_{mapper}"
        models = _solve(
            folder,
            images,
            frames,
            features,
            matches,
            replace(config, camera_model=lens),
            mapper,
            calibrated,
        )
        key = _quality(models, frames, video)
        check = continuity(models[0], frames) if models and video else {}
        tried[f"{lens}/{mapper}"] = {
            "models": [m.num_reg_images() for m in models],
            "mean_reprojection_px": -key[1],
            "jumps": len(check.get("jumps", [])),
            "isolated": len(check.get("isolated", [])),
        }
        if best_key is None or key > best_key:
            best, best_key, best_folder = models, key, folder
        if (
            key[0] >= config.min_registered_fraction
            and -key[1] <= config.max_reprojection_px
            and not check.get("jumps")
        ):
            break
    if best and best_folder != output:
        sparse = output / "sparse"
        if sparse.exists():
            shutil.rmtree(sparse)
        sparse.mkdir(parents=True)
        for index, model in enumerate(best):
            target = sparse / str(index)
            target.mkdir()
            model.write(target)
    return best, tried


def _model_summary(model, total):
    errors = [p.error for p in model.points3D.values()]
    return {
        "registered": model.num_reg_images(),
        "registered_fraction": model.num_reg_images() / total,
        "points": model.num_points3D(),
        "mean_reprojection_px": float(np.mean(errors)) if errors else None,
        "mean_track_length": float(model.compute_mean_track_length()),
        "cameras": [
            {"model": c.model.name, "params": [float(v) for v in c.params]}
            for c in model.cameras.values()
        ],
    }


def solve_cameras(frames_dir, output_dir, config=None, device="cuda:0"):
    config = config or SfmConfig()
    logger = logging.getLogger(__name__)
    frames_dir, output = Path(frames_dir).resolve(), Path(output_dir).resolve()
    # A direct visual solve does not verify PocketTrack, even when reusing a scene directory.
    (output / "pockettrack_report.json").unlink(missing_ok=True)
    listing_path = frames_dir / "frames.json"
    listing = json.loads(listing_path.read_text())
    frames, images = listing["frames"], frames_dir / "images"
    if len(frames) < 3:
        raise ValueError("SfM requires at least three ingested frames")
    calibrated = listing.get("kind") == "pockettrack" or any("pockettrack" in f for f in frames)
    feature_paths = {}
    if calibrated:
        from PIL import Image

        for frame in frames:
            supplied_intrinsics(frame)
            original = images / frame["name"]
            enhanced = frames_dir / "features_images" / frame["name"]
            feature_paths[frame["name"]] = enhanced if enhanced.is_file() else original
            for path in {original, feature_paths[frame["name"]]}:
                with Image.open(path) as image:
                    if image.size != (frame["width"], frame["height"]):
                        raise ValueError(f"image dimensions do not match calibration: {path}")
    # Invalidate feature/database caches when either frames or configuration changes.
    digest = hashlib.sha256(listing_path.read_bytes())
    for frame in frames:
        stat = (images / frame["name"]).stat()
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
        if calibrated:
            path = feature_paths[frame["name"]]
            stat = path.stat()
            digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    inputs = {
        "frames_hash": digest.hexdigest(),
        "config": asdict(config),
        "calibrated_pockettrack": calibrated,
        "schema": 2,
    }
    report_path, inputs_path = output / "report.json", output / "inputs.json"
    same_inputs = inputs_path.exists() and json.loads(inputs_path.read_text()) == inputs
    if same_inputs and report_path.exists() and (output / "undistorted" / "sparse").exists():
        return json.loads(report_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    if not same_inputs:
        for path in output.iterdir():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    write_text_atomic(inputs_path, json.dumps(inputs, sort_keys=True))
    names, timings = [f["name"] for f in frames], {}
    logger.info("Extracting ALIKED features for %d frames on %s", len(names), device)
    start = time.perf_counter()
    cache = output / "features"
    extract_features(images, names, cache, config, device, feature_paths if calibrated else None)
    features = load_features(cache, names)
    if config.retrieval_top_k:
        logger.info("Computing DINOv2 retrieval descriptors")
        descriptors = global_descriptors(
            images, names, cache, config, device, feature_paths if calibrated else None
        )
        pairs = build_pairs(descriptors, config)
    else:
        pairs = [
            (i, j, "sequential")
            for i in range(len(names))
            for j in range(i + 1, min(len(names), i + 1 + config.sequential_window))
        ]
    logger.info("Matching %d sequential/retrieval pairs with LightGlue", len(pairs))
    matches, pair_records = match_pairs(cache, features, pairs, config, device)
    timings["matching_s"] = time.perf_counter() - start

    start, loop_summary = time.perf_counter(), None
    kinds = {(p["i"], p["j"]): p["kind"] for p in pair_records}
    if config.loop_check and listing["kind"] == "video":
        logger.info("Checking retrieval loops against sequential-only reference")
        sequential = {k: v for k, v in matches.items() if kinds[k] == "sequential"}
        reference = _solve(
            output / "reference", images, frames, features, sequential, config, "global", calibrated
        )
        matches, loop_summary = check_loops(
            matches,
            pair_records,
            features,
            names,
            reference,
            config.loop_max_rotation_deg,
            config.ransac_px,
            config.retrieval_min_inliers,
        )
        loop_summary["reference_models"] = [m.num_reg_images() for m in reference]
    timings["loop_check_s"] = time.perf_counter() - start
    start = time.perf_counter()
    logger.info("Mapping camera trajectory with %s and calibrated fallbacks", config.mapper)
    models, tried = _map_with_fallbacks(
        output, images, frames, features, matches, config, calibrated
    )
    if not models:
        raise RuntimeError("SfM registered no images; the video may lack texture or overlap")
    timings["mapping_s"] = time.perf_counter() - start
    start = time.perf_counter()
    logger.info("Undistorting %d registered cameras", models[0].num_reg_images())
    undistort(output, output / "sparse" / "0", images)
    timings["undistortion_s"] = time.perf_counter() - start
    report = {
        "config": asdict(config),
        "frames": len(frames),
        "feature_images": {
            "enhanced_paths": sum(path != images / name for name, path in feature_paths.items()),
            "original_paths": (len(frames) - len(feature_paths))
            + sum(path == images / name for name, path in feature_paths.items()),
        },
        "fixed_supplied_intrinsics": calibrated,
        "pairs": {
            "sequential": sum(p["kind"] == "sequential" for p in pair_records),
            "retrieval_candidates": sum(p["kind"] == "retrieval" for p in pair_records),
            "retrieval_passed_gate": sum(
                p["kind"] == "retrieval" and p["accepted"] for p in pair_records
            ),
            "used": len(matches),
        },
        "loop_check": loop_summary,
        "mappers_tried": tried,
        "models": [m.num_reg_images() for m in models],
        "largest_model": _model_summary(models[0], len(frames)),
        "timings": timings,
    }
    write_text_atomic(report_path, json.dumps(report, indent=2) + "\n")
    return report


def build_matching_database(frames_dir, output_dir, config=None, device="cuda:0"):
    """Build calibrated ALIKED/LightGlue matches without running a camera mapper."""
    import shutil

    from .features import build_pairs, extract_features, load_features, match_pairs

    config = config or SfmConfig()
    frames_dir, output = Path(frames_dir).resolve(), Path(output_dir).resolve()
    listing_path = frames_dir / "frames.json"
    listing = json.loads(listing_path.read_text())
    frames = listing["frames"]
    if len(frames) < 2:
        raise ValueError("fixed-pose reconstruction requires at least two frames")

    from PIL import Image

    images = frames_dir / "images"
    feature_paths = {}
    for frame in frames:
        supplied_intrinsics(frame)
        original = images / frame["name"]
        enhanced = frames_dir / "features_images" / frame["name"]
        feature_paths[frame["name"]] = enhanced if enhanced.is_file() else original
        for path in {original, feature_paths[frame["name"]]}:
            with Image.open(path) as image:
                if image.size != (frame["width"], frame["height"]):
                    raise ValueError(f"image dimensions do not match calibration: {path}")

    cache = output / "features"
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(listing_path.read_bytes())
    for frame in frames:
        image_path = feature_paths[frame["name"]]
        digest.update(frame["name"].encode())
        digest.update(image_path.read_bytes())
    digest.update(json.dumps(asdict(config), sort_keys=True).encode())
    fingerprint = digest.hexdigest()
    stamp = output / "inputs.json"
    if not stamp.exists() or json.loads(stamp.read_text()).get("fingerprint") != fingerprint:
        shutil.rmtree(cache, ignore_errors=True)
        shutil.rmtree(output / "database", ignore_errors=True)
    extract_features(
        images,
        [frame["name"] for frame in frames],
        cache,
        config,
        device,
        feature_paths,
    )
    features = load_features(cache, [frame["name"] for frame in frames])
    if config.retrieval_top_k:
        from .features import global_descriptors

        descriptors = global_descriptors(
            images, [frame["name"] for frame in frames], cache, config, device, feature_paths
        )
        pairs = build_pairs(descriptors, config)
    else:
        pairs = [
            (i, j, "sequential")
            for i in range(len(frames))
            for j in range(i + 1, min(len(frames), i + 1 + config.sequential_window))
        ]
    matches, pair_records = match_pairs(cache, features, pairs, config, device)
    if len(matches) == 0:
        raise RuntimeError("ALIKED/LightGlue found no verified frame pairs")
    database = build_database(output / "database", images, frames, features, matches, config, True)
    stamp.write_text(json.dumps({"fingerprint": fingerprint}, indent=2) + "\n")
    return database, {
        "pairs_considered": len(pair_records),
        "pairs_verified": len(matches),
        "raw_matches": sum(record["raw_matches"] for record in pair_records),
    }


@dataclass
class Solution:
    cameras: list[Camera]
    image_paths: list[Path]
    points: np.ndarray
    colors: np.ndarray
    point_views: list[np.ndarray]
    frames: list[dict]


def load_solution(
    sfm_dir, frames_dir, min_points: int = 0, admission_policy: str = "all_registered"
):
    """Load finite registered cameras; remove video trajectory-isolated poses.

    Legacy minimum-track filtering is opt-in. No invented poses or plane policies.
    COLMAP pixel centres shift by -0.5 for integer-centre downstream cameras.
    """
    import pycolmap

    if admission_policy not in {"all_registered", "legacy"}:
        raise ValueError("admission_policy must be 'all_registered' or 'legacy'")
    sfm_dir, frames_dir = Path(sfm_dir).resolve(), Path(frames_dir).resolve()
    records = {f["name"]: f for f in json.loads((frames_dir / "frames.json").read_text())["frames"]}
    model = pycolmap.Reconstruction(sfm_dir / "undistorted" / "sparse")
    frames = list(records.values())
    video = bool(frames) and all(f.get("timestamp_s") is not None for f in frames)
    check = continuity(model, frames) if video else {"isolated": [], "jumps": []}
    isolated, entries, invalid = set(check["isolated"]), [], []
    for image in model.images.values():
        if not image.has_pose or image.name not in records or image.name in isolated:
            continue
        if admission_policy == "legacy" and image.num_points3D < min_points:
            continue
        colmap_camera = model.cameras[image.camera_id]
        k = np.array(colmap_camera.calibration_matrix(), dtype=float)
        k[:2, 2] -= 0.5
        transform = np.eye(4)
        transform[:3] = image.cam_from_world().matrix()
        try:
            camera = Camera(image.name, colmap_camera.width, colmap_camera.height, k, transform)
        except ValueError:
            invalid.append(image.name)
            continue
        entries.append((records[image.name]["index"], image.image_id, camera))
    entries.sort(key=lambda e: e[0])
    logging.getLogger(__name__).info(
        "SfM cameras retained=%d invalid=%s continuity=%s", len(entries), invalid, check
    )
    position = {image_id: k for k, (_, image_id, _) in enumerate(entries)}
    points = [p for p in model.points3D.values() if np.all(np.isfinite(p.xyz))]
    return Solution(
        [e[2] for e in entries],
        [sfm_dir / "undistorted" / "images" / e[2].name for e in entries],
        np.array([p.xyz for p in points], np.float32).reshape(-1, 3),
        np.array([p.color for p in points], np.float32).reshape(-1, 3) / 255.0,
        [
            np.array(
                [position[e.image_id] for e in p.track.elements if e.image_id in position],
                dtype=np.int64,
            )
            for p in points
        ],
        [records[e[2].name] for e in entries],
    )
