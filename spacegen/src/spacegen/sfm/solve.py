"""Camera solve: frames → features → pairs → matches → (loop check) → mapping → undistortion.

Input: an ingest directory (``frames.json`` + ``images/``).

Output (``<out>/sfm/``):
- ``features/``: ALIKED keypoints, DINOv2 descriptors, LightGlue matches and pair records;
- ``reference/``: the sequential-only solve used to check loops (video only);
- ``database.db`` and ``sparse/<k>/``: the COLMAP database and models, largest first;
- ``undistorted/{images,sparse}``: the largest model undistorted to PINHOLE cameras,
  which is the hand-off to splatting;
- ``report.json``: registration, reprojection error, loop check and timings.

COLMAP stores world-to-camera poses (OpenCV axes). Scene units are arbitrary.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np

from ..config import SfmConfig
from ..contracts import Camera, write_text_atomic
from .features import build_pairs, extract_features, global_descriptors, load_features, match_pairs
from .loops import check_loops
from .mapping import build_database, run_mapper, undistort


def _solve(folder, images, frames, features, matches, config, mapper):
    database = build_database(folder, images, frames, features, matches, config)
    return run_mapper(folder, database, images, mapper)


def continuity(model, frames: list[dict]) -> dict:
    """Smoothness of a video solve along capture order.

    Consecutive chosen frames are a small, similar motion apart, so a camera far from all
    of its temporal neighbours has an arbitrary pose (``isolated``), and a single step far
    larger than the typical one means two stretches of the walk were joined in the wrong
    place (``jumps``). Reprojection error does not show either: on a 991-frame apartment
    the solve had 1.28 px, yet its first 25 cameras were scattered hundreds of units
    away and the camera height dropped by 0.6 camera heights twice.
    """
    order = {f["name"]: f["position"] for f in frames}
    images = sorted(
        (im for im in model.images.values() if im.has_pose and im.name in order),
        key=lambda im: order[im.name],
    )
    if len(images) < 8:
        return {"median_step": None, "jumps": [], "isolated": []}
    centres = np.stack([im.projection_center() for im in images])
    positions = np.array([order[im.name] for im in images])
    gaps = np.maximum(np.diff(positions), 1)
    steps = np.linalg.norm(np.diff(centres, axis=0), axis=1) / gaps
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


def _quality(models, frames: list[dict], video: bool) -> tuple[float, float]:
    """Sort key: registered share minus continuity penalties (video), then lower error."""
    if not models:
        return (0.0, 0.0)
    errors = [p.error for p in models[0].points3D.values()]
    error = float(np.mean(errors)) if errors else 0.0
    share = models[0].num_reg_images() / len(frames)
    if video:
        check = continuity(models[0], frames)
        share -= 0.02 * len(check["jumps"]) + len(check["isolated"]) / len(frames)
    return (round(share, 2), -error)


def _map_with_fallbacks(output: Path, images, frames, features, matches, config: SfmConfig):
    """Map with the configured lens model and mapper; when too few frames register (or the
    reprojection error says the lens model is wrong), try the other mapper and then a
    fisheye lens model, and keep the best result in ``<output>/sparse``.

    Action cameras and phone ultra-wide lenses bend lines more than OPENCV's two radial
    terms describe; COLMAP's OPENCV_FISHEYE model fits them.
    """
    other = "incremental" if config.mapper == "global" else "global"
    attempts = [(config.camera_model, config.mapper), (config.camera_model, other)]
    if config.fisheye_fallback and config.camera_model != "OPENCV_FISHEYE":
        attempts.append(("OPENCV_FISHEYE", config.mapper))
    video = all(f.get("timestamp_s") is not None for f in frames)
    best, best_key, tried = None, None, {}
    for number, (lens, mapper) in enumerate(attempts):
        folder = output if number == 0 else output / f"retry_{lens.lower()}_{mapper}"
        attempt_config = replace(config, camera_model=lens)
        models = _solve(folder, images, frames, features, matches, attempt_config, mapper)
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
        good = key[0] >= config.min_registered_fraction and -key[1] <= config.max_reprojection_px
        good &= not check.get("jumps")
        if good:
            break
    if best and best_folder != output:
        _fresh(output / "sparse")
        for index, model in enumerate(best):
            model.write(_fresh(output / "sparse" / str(index)))
    return best or [], tried


def _model_summary(model, total: int) -> dict:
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


def _image_evidence(model, image) -> dict:
    """Measure per-observation residuals with COLMAP's calibrated camera model."""
    camera = model.cameras[image.camera_id]
    residuals, inlier_xy, point_ids = [], [], []
    invalid = 0
    for observation in image.points2D:
        if not observation.has_point3D():
            continue
        point = model.points3D[observation.point3D_id]
        xyz = np.asarray(point.xyz, dtype=float)
        xy = np.asarray(observation.xy, dtype=float)
        projected = image.project_point(xyz) if np.all(np.isfinite(xyz)) else None
        if projected is None or not np.all(np.isfinite(projected)) or not np.all(np.isfinite(xy)):
            invalid += 1
            continue
        residual = float(np.linalg.norm(np.asarray(projected) - xy))
        if not np.isfinite(residual):
            invalid += 1
            continue
        residuals.append(residual)
        inlier_xy.append(xy)
        point_ids.append(observation.point3D_id)
    residuals = np.asarray(residuals)
    inlier = residuals <= 2.0
    xy = np.asarray(inlier_xy, dtype=float).reshape(-1, 2)[inlier]
    if len(xy):
        cells = set(zip(np.clip((xy[:, 0] / camera.width * 4).astype(int), 0, 3),
                        np.clip((xy[:, 1] / camera.height * 4).astype(int), 0, 3), strict=True))
    else:
        cells = set()
    return {
        "observations": len(residuals) + invalid,
        "valid_observations": len(residuals),
        "invalid_observations": invalid,
        "inliers": int(inlier.sum()),
        "inlier_cells": len(cells),
        "median_residual_px": float(np.median(residuals)) if len(residuals) else None,
        "inlier_point_ids": [point_ids[i] for i in np.flatnonzero(inlier)],
        "inlier_xy": xy,
    }


def _trusted_anchor_links(
    point_id: int, point, strong_anchor_ids: set, evidence_by_id: dict
) -> set:
    """Return only anchors where this point is itself a calibrated reprojection inlier."""
    track_elements = getattr(getattr(point, "track", None), "elements", ())
    return {
        element.image_id for element in track_elements
        if element.image_id in strong_anchor_ids
        and point_id in evidence_by_id.get(element.image_id, {}).get("inlier_point_ids", ())
    }


def pose_admission(
    model, image, frames: list[dict], min_points: int = 30,
    evidence_by_id: dict | None = None, strong_anchor_ids: set | None = None,
    isolated_names: set | None = None,
) -> dict:
    """Return evidence and an admission decision for an image pose.

    Strong poses are independent anchors. Sparse poses remain uncertain unless their
    calibrated reprojections, spatial support, tracks shared with at least two healthy
    anchors, and (for video) continuity against those anchors all agree.
    """
    if not image.has_pose:
        return {"status": "no_pose", "accepted": False, "reason": "pose_missing"}
    evidence = (evidence_by_id or {}).get(image.image_id)
    if evidence is None:
        evidence = _image_evidence(model, image)
    base = {key: value for key, value in evidence.items() if key not in {"inlier_xy"}}
    count, coverage = evidence["inliers"], evidence["inlier_cells"]
    median = evidence["median_residual_px"]
    if not np.all(np.isfinite(image.projection_center())):
        return {**base, "status": "reject", "accepted": False, "reason": "non_finite_pose"}
    if evidence["invalid_observations"] or median is None:
        return {
            **base, "status": "uncertain", "accepted": False,
            "reason": "invalid_projection_evidence",
        }
    if median > 2.0:
        return {
            **base, "status": "reject", "accepted": False,
            "reason": "per_camera_reprojection_error",
        }
    if count >= min_points and coverage >= 4 and median <= 2.0:
        return {
            **base, "status": "accepted", "accepted": True,
            "reason": "strong_independent_support",
        }
    if count < 6 or coverage < 4:
        return {
            **base, "status": "uncertain", "accepted": False,
            "reason": "insufficient_inlier_distribution",
        }

    strong_anchor_ids = strong_anchor_ids or set()
    isolated_names = isolated_names or set()
    evidence_by_id = evidence_by_id or {}
    anchors = [candidate for candidate in model.images.values()
               if candidate.image_id in strong_anchor_ids and candidate.name not in isolated_names]
    order = {frame["name"]: frame["position"] for frame in frames}
    if frames and all(frame.get("timestamp_s") is not None for frame in frames):
        # A distant camera is not a local continuity reference, even if it is otherwise sound.
        anchors = [a for a in anchors if a.name in order and image.name in order
                   and abs(order[a.name] - order[image.name]) <= 3]
    linked_tracks = 0
    linked_anchors = set()
    point_map = model.points3D
    for point_id in evidence["inlier_point_ids"]:
        point = point_map[point_id]
        point_anchors = _trusted_anchor_links(
            point_id, point, strong_anchor_ids, evidence_by_id
        )
        point_anchors.intersection_update(a.image_id for a in anchors)
        if not point_anchors:
            continue
        xyz = np.asarray(point.xyz, dtype=float)
        candidate_center = np.asarray(image.projection_center(), dtype=float)
        candidate_ray = xyz - candidate_center
        if not np.all(np.isfinite(xyz)) or np.linalg.norm(candidate_ray) <= 1e-12:
            continue
        parallax = 0.0
        for anchor in anchors:
            if anchor.image_id not in point_anchors:
                continue
            anchor_ray = xyz - np.asarray(anchor.projection_center(), dtype=float)
            denominator = np.linalg.norm(candidate_ray) * np.linalg.norm(anchor_ray)
            if denominator > 1e-12:
                cosine = np.clip(np.dot(candidate_ray, anchor_ray) / denominator, -1.0, 1.0)
                parallax = max(parallax, float(np.degrees(np.arccos(cosine))))
        if parallax >= 1.0:
            linked_tracks += 1
            linked_anchors.update(point_anchors)
    shared = linked_anchors
    base["healthy_anchor_count"] = len(anchors)
    base["linked_anchor_count"] = len(shared)
    base["parallax_supported_tracks"] = linked_tracks
    if linked_tracks < 6 or len(shared) < 2:
        return {
            **base, "status": "uncertain", "accepted": False,
            "reason": "insufficient_healthy_track_links",
        }

    if frames and all(frame.get("timestamp_s") is not None for frame in frames):
        anchored = sorted((a for a in anchors if a.image_id in shared and a.name in order),
                          key=lambda item: order[item.name])
        if image.name not in order or len(anchored) < 2:
            return {
                **base, "status": "uncertain", "accepted": False,
                "reason": "insufficient_temporal_anchors",
            }
        nearest = min(anchored, key=lambda item: abs(order[item.name] - order[image.name]))
        step = np.linalg.norm(image.projection_center() - nearest.projection_center()) / max(
            1, abs(order[image.name] - order[nearest.name]))
        anchor_steps = [np.linalg.norm(a.projection_center() - b.projection_center()) /
                        max(1, order[b.name] - order[a.name]) for a, b in pairwise(anchored)
                        if order[b.name] > order[a.name]]
        typical = float(np.median(anchor_steps)) if anchor_steps else 0.0
        base["temporal_step"] = float(step)
        base["anchor_median_step"] = typical
        if not np.isfinite(step) or typical <= 1e-12:
            return {
                **base, "status": "uncertain", "accepted": False,
                "reason": "stationary_or_unscaled_trajectory",
            }
        if step > 12 * typical:
            return {
                **base, "status": "reject", "accepted": False,
                "reason": "temporal_discontinuity",
            }
    return {
        **base, "status": "accepted", "accepted": True,
        "reason": "linked_sparse_independent_evidence",
    }


def solve_cameras(frames_dir, output_dir, config: SfmConfig | None = None, device="cuda:0"):
    """Solve cameras; a finished solve with the same config is reused."""
    config = config or SfmConfig()
    frames_dir, output = Path(frames_dir).resolve(), Path(output_dir).resolve()
    report_path = output / "report.json"
    if report_path.exists() and (output / "undistorted" / "sparse").exists():
        report = json.loads(report_path.read_text())
        if report.get("config") == asdict(config):
            return report
    output.mkdir(parents=True, exist_ok=True)
    listing = json.loads((frames_dir / "frames.json").read_text())
    frames, images = listing["frames"], frames_dir / "images"
    names = [frame["name"] for frame in frames]
    timings = {}

    start = time.perf_counter()
    cache = output / "features"
    extract_features(images, names, cache, config, device)
    features = load_features(cache, names)
    descriptors = global_descriptors(images, names, cache, config, device)
    pairs = build_pairs(descriptors, config)
    matches, pair_records = match_pairs(cache, features, pairs, config, device)
    timings["matching_s"] = time.perf_counter() - start

    start = time.perf_counter()
    loop_summary = None
    kinds = {(p["i"], p["j"]): p["kind"] for p in pair_records}
    if config.loop_check and listing["kind"] == "video":
        sequential = {k: v for k, v in matches.items() if kinds[k] == "sequential"}
        reference = _solve(
            output / "reference", images, frames, features, sequential, config, "global"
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
    models, tried = _map_with_fallbacks(output, images, frames, features, matches, config)
    if not models:
        raise RuntimeError("SfM registered no images; the video may lack texture or overlap")
    timings["mapping_s"] = time.perf_counter() - start

    start = time.perf_counter()
    undistort(output, output / "sparse" / "0", images)
    timings["undistortion_s"] = time.perf_counter() - start

    report = {
        "config": asdict(config),
        "frames": len(frames),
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
    write_text_atomic(report_path, json.dumps(report, indent=1) + "\n")
    return report


def _fresh(path: Path) -> Path:
    import shutil

    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


@dataclass
class Solution:
    """Undistorted cameras in capture order, their images, and the SfM points."""

    cameras: list[Camera]
    image_paths: list[Path]
    points: np.ndarray  # [N, 3] world
    colors: np.ndarray  # [N, 3] in 0..1
    point_views: list[np.ndarray]  # per point, indices into ``cameras``
    frames: list[dict]  # ingest records, same order as ``cameras``


def load_solution(
    sfm_dir, frames_dir, min_points: int = 30, admission_policy: str = "legacy"
) -> Solution:
    """Read ``undistorted/``; principal points move to integer pixel centres (−0.5).

    ``legacy`` filters images with fewer than ``min_points`` tracks and video-isolated
    poses. ``evidence`` applies calibrated reprojection and anchor-link checks.
    ``all_registered`` retains registered images with finite poses and intrinsics,
    regardless of track count. Video poses isolated by the continuity check are excluded.
    Invalid numeric camera data, unregistered frames, and isolated poses are reported.
    No image or supplied pose is synthesized.
    """
    import pycolmap

    if admission_policy not in {"legacy", "evidence", "all_registered"}:
        raise ValueError("admission_policy must be 'legacy', 'evidence', or 'all_registered'")
    sfm_dir, frames_dir = Path(sfm_dir).resolve(), Path(frames_dir).resolve()
    records = {f["name"]: f for f in json.loads((frames_dir / "frames.json").read_text())["frames"]}
    model = pycolmap.Reconstruction(sfm_dir / "undistorted" / "sparse")
    frames = list(records.values())
    video = all(f.get("timestamp_s") is not None for f in frames)
    isolated = set(continuity(model, frames)["isolated"]) if video else set()
    evidence_by_id = {}
    strong_anchor_ids = set()
    if admission_policy == "evidence":
        evidence_by_id = {
            image.image_id: _image_evidence(model, image)
            for image in model.images.values() if image.has_pose
        }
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
    entries = []
    registered_names = set()
    invalid_names = set()
    for image in model.images.values():
        if image.has_pose:
            registered_names.add(image.name)
        finite_pose = False
        finite_intrinsics = False
        if image.has_pose:
            pose_matrix = np.asarray(image.cam_from_world().matrix(), dtype=float)
            finite_pose = pose_matrix.shape == (3, 4) and np.all(np.isfinite(pose_matrix))
            camera = model.cameras[image.camera_id]
            fx, fy, cx, cy = camera.params
            finite_intrinsics = np.all(np.isfinite([fx, fy, cx, cy]))
        if image.has_pose and not (finite_pose and finite_intrinsics):
            invalid_names.add(image.name)
        finite_pose = finite_pose and finite_intrinsics
        admitted = finite_pose and image.num_points3D >= min_points
        if admission_policy == "all_registered":
            admitted = finite_pose
        if admission_policy == "evidence":
            admitted = pose_admission(
                model, image, frames, min_points, evidence_by_id,
                strong_anchor_ids, isolated,
            )["accepted"]
        if not admitted or image.name in isolated:
            continue
        camera = model.cameras[image.camera_id]
        fx, fy, cx, cy = camera.params
        intrinsics = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1.0]])
        world_to_camera = np.eye(4)
        world_to_camera[:3] = image.cam_from_world().matrix()
        entries.append(
            (
                records[image.name]["index"],
                image.image_id,
                Camera(image.name, camera.width, camera.height, intrinsics, world_to_camera),
            )
        )
    if admission_policy == "all_registered":
        logging.getLogger(__name__).info(
            "all_registered SfM admission: %d retained; %d unregistered, "
            "%d registered poses skipped for non-finite pose/intrinsics "
            "(%s); %d isolated video poses dropped (%s); continuity diagnostics: %s",
            len(entries), len(records.keys() - registered_names),
            len(invalid_names), sorted(invalid_names),
            len(isolated), sorted(isolated),
            json.dumps(continuity(model, frames) if video else {"video": False}),
        )
    entries.sort(key=lambda e: e[0])
    position = {image_id: k for k, (_, image_id, _) in enumerate(entries)}
    points = list(model.points3D.values())
    return Solution(
        [e[2] for e in entries],
        [sfm_dir / "undistorted" / "images" / e[2].name for e in entries],
        np.array([p.xyz for p in points], np.float32).reshape(-1, 3),
        np.array([p.color for p in points], np.float32).reshape(-1, 3) / 255.0,
        [
            np.array([position[e.image_id] for e in p.track.elements if e.image_id in position])
            for p in points
        ],
        [records[e[2].name] for e in entries],
    )
