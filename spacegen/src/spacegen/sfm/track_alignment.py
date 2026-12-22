"""Verify alignment between COLMAP reconstructions using shared 3D tracks.

Transforms map source-world coordinates to target-world coordinates. COLMAP camera
rotations map world coordinates into camera coordinates (OpenCV convention).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import cv2
import numpy as np


def fit_sim3(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares proper similarity mapping source points into target points."""
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("source and target must be matching [N, 3] arrays")
    if len(source) < 3:
        raise ValueError("at least three point pairs are required")
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    centered_source, centered_target = source - source_center, target - target_center
    variance = np.mean(np.sum(centered_source**2, axis=1))
    if variance <= 1e-12:
        raise ValueError("source points are degenerate")
    u, singular, vt = np.linalg.svd(centered_target.T @ centered_source / len(source))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    scale = float(np.sum(singular * np.diag(correction)) / variance)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("similarity has invalid scale")
    translation = target_center - scale * rotation @ source_center
    return scale, rotation, translation


def robust_sim3(source: np.ndarray, target: np.ndarray, seed: int = 23,
                 iterations: int = 500) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit a robust Sim3, rejecting geometric outliers by RANSAC and MAD refinement."""
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("source and target must be matching [N, 3] arrays")
    finite = np.isfinite(source).all(axis=1) & np.isfinite(target).all(axis=1)
    source, target = source[finite], target[finite]
    if len(source) < 3:
        raise ValueError("fewer than three finite point pairs")
    radius = float(np.median(np.linalg.norm(target - np.median(target, axis=0), axis=1)))
    if radius <= 1e-9:
        raise ValueError("target points are degenerate")
    threshold = max(radius * 0.01, 1e-5)
    rng = np.random.default_rng(seed)
    best = np.zeros(len(source), dtype=bool)
    for _ in range(iterations):
        sample = rng.choice(len(source), 3, replace=False)
        try:
            scale, rotation, translation = fit_sim3(source[sample], target[sample])
        except (ValueError, np.linalg.LinAlgError):
            continue
        errors = np.linalg.norm(scale * (rotation @ source.T).T + translation - target, axis=1)
        mask = errors <= threshold
        if mask.sum() > best.sum():
            best = mask
    if best.sum() < 3:
        raise ValueError("RANSAC found no supported similarity")
    inliers = best
    for _ in range(8):
        scale, rotation, translation = fit_sim3(source[inliers], target[inliers])
        errors = np.linalg.norm(scale * (rotation @ source.T).T + translation - target, axis=1)
        local = errors[inliers]
        median = np.median(local)
        mad = np.median(np.abs(local - median))
        updated = errors <= min(0.02 * radius, max(threshold, median + 4.45 * mad))
        if updated.sum() < 3 or np.array_equal(updated, inliers):
            break
        inliers = updated
    scale, rotation, translation = fit_sim3(source[inliers], target[inliers])
    original_mask = np.zeros(finite.shape, dtype=bool)
    original_mask[np.flatnonzero(finite)[inliers]] = True
    return scale, rotation, translation, original_mask, radius


def _images(reconstruction) -> dict:
    """Return images by name; pycolmap ImageMap iteration yields IDs, not images."""
    return {reconstruction.images[image_id].name: reconstruction.images[image_id]
            for image_id in reconstruction.images}


def _project(reconstruction, image, xyz: np.ndarray) -> np.ndarray | None:
    camera_xyz = image.cam_from_world() * xyz
    if camera_xyz[2] <= 1e-6:
        return None
    camera = reconstruction.cameras[image.camera_id]
    return np.asarray(camera.img_from_cam([camera_xyz]), dtype=float)[0]


def _overlay(reconstruction, image, rows, transform, image_dir: Path, out_path: Path) -> dict:
    """Draw actual observations (green) and independently reprojected source tracks (red)."""
    scale, rotation, translation = transform
    image_path = image_dir / image.name
    if not image_path.is_file():
        return {"written": False, "reason": f"image missing: {image.name}"}
    canvas = cv2.imread(str(image_path))
    errors = []
    for source_xyz, observed_xy in rows:
        projected = _project(reconstruction, image, scale * rotation @ source_xyz + translation)
        if projected is None:
            continue
        observed = tuple(np.rint(observed_xy).astype(int))
        predicted = tuple(np.rint(projected).astype(int))
        cv2.circle(canvas, observed, 4, (0, 220, 0), 1, cv2.LINE_AA)
        cv2.circle(canvas, predicted, 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.line(canvas, observed, predicted, (255, 180, 0), 1, cv2.LINE_AA)
        errors.append(float(np.linalg.norm(projected - observed_xy)))
    cv2.putText(canvas, "green=observed  red=source landmark reprojected  cyan=error",
                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return {"written": True, "observations": len(errors),
            "median_px": float(np.median(errors)) if errors else None,
            "p90_px": float(np.quantile(errors, .9)) if errors else None}


def align_pair(source_path: Path, target_path: Path, overlay_dir: Path | None = None) -> dict:
    """Align two model directories and report track, pose, and pixel checks."""
    import pycolmap

    source_model = pycolmap.Reconstruction(str(source_path))
    target_model = pycolmap.Reconstruction(str(target_path))
    source_images, target_images = _images(source_model), _images(target_model)
    shared = sorted(source_images.keys() & target_images.keys())
    pairs: dict[tuple[int, int], dict] = {}
    view_rows: dict[str, list] = {name: [] for name in shared}
    observation_counts = {"matched_keypoint_positions": 0, "both_registered": 0,
                          "source_only": 0, "target_only": 0}
    for name in shared:
        first, second = source_images[name], target_images[name]
        # COLMAP shares observation ordering only when image keypoints are identical.
        for index in range(min(len(first.points2D), len(second.points2D))):
            a, b = first.points2D[index], second.points2D[index]
            if np.linalg.norm(a.xy - b.xy) > 1:
                continue
            observation_counts["matched_keypoint_positions"] += 1
            if a.has_point3D() and b.has_point3D():
                observation_counts["both_registered"] += 1
            elif a.has_point3D():
                observation_counts["source_only"] += 1
            elif b.has_point3D():
                observation_counts["target_only"] += 1
            else:
                continue
            if not a.has_point3D() or not b.has_point3D():
                continue
            key = (int(a.point3D_id), int(b.point3D_id))
            pairs.setdefault(key, {"views": set()})["views"].add(name)
            view_rows[name].append((key, np.asarray(a.xy), np.asarray(b.xy)))
    # Keep only a one-to-one correspondence between independently reconstructed landmarks.
    counts: dict[tuple[int, int], int] = {key: len(value["views"]) for key, value in pairs.items()}
    best_a: dict[int, tuple[int, int]] = {}
    best_b: dict[int, tuple[int, int]] = {}
    for (a, b), count in counts.items():
        if count > best_a.get(a, (-1, -1))[1]:
            best_a[a] = (b, count)
        if count > best_b.get(b, (-1, -1))[1]:
            best_b[b] = (a, count)
    keys = [key for key in pairs if best_a[key[0]][0] == key[1] and best_b[key[1]][0] == key[0]]
    key_set = set(keys)
    if len(keys) < 3:
        return {"status": "unsupported", "reason": "fewer than three shared tracks",
                "shared_views": len(shared), "track_pairs": len(keys)}
    heldout_views = set(shared[::5])
    training_views = set(shared) - heldout_views
    train_keys = [key for key in keys if pairs[key]["views"] & training_views]
    source_train = np.array([source_model.point3D(a).xyz for a, _ in train_keys])
    target_train = np.array([target_model.point3D(b).xyz for _, b in train_keys])
    scale, rotation, translation, train_inliers, radius = robust_sim3(source_train, target_train)
    training_errors = np.linalg.norm(scale * (rotation @ source_train.T).T + translation
                                     - target_train, axis=1)
    heldout_keys = [key for key in keys if pairs[key]["views"] & heldout_views]
    heldout_source = np.array([source_model.point3D(a).xyz for a, _ in heldout_keys])
    heldout_target = np.array([target_model.point3D(b).xyz for _, b in heldout_keys])
    heldout_errors = np.linalg.norm(scale * (rotation @ heldout_source.T).T + translation
                                    - heldout_target, axis=1) if len(heldout_keys) else np.array([])
    pose_errors = []
    reprojection_errors = []
    heldout_pixel_errors = []
    for name in shared:
        source_rotation = np.asarray(source_images[name].cam_from_world().rotation.matrix())
        target_rotation = np.asarray(target_images[name].cam_from_world().rotation.matrix())
        relative = target_rotation.T @ source_rotation
        cosine = np.clip((np.trace(rotation @ relative.T) - 1) / 2, -1, 1)
        pose_errors.append(float(np.degrees(np.arccos(cosine))))
        if name not in heldout_views:
            continue
        rows = view_rows[name]
        if len(rows) > 300:
            rows = [rows[index] for index in np.linspace(0, len(rows) - 1, 300, dtype=int)]
        for key, source_xy, target_xy in rows:
            if key not in key_set:
                continue
            source_point = source_model.point3D(key[0]).xyz
            target_point = target_model.point3D(key[1]).xyz
            projected_target = _project(target_model, target_images[name],
                                         scale * rotation @ source_point + translation)
            projected_source = _project(source_model, source_images[name],
                                         rotation.T @ (target_point - translation) / scale)
            if projected_target is not None:
                pixel_error = float(np.linalg.norm(projected_target - target_xy))
                reprojection_errors.append(pixel_error)
                heldout_pixel_errors.append(pixel_error)
            if projected_source is not None:
                reprojection_errors.append(float(np.linalg.norm(projected_source - source_xy)))
    overlays = {}
    if overlay_dir:
        for name in sorted(heldout_views):
            rows = [(source_model.point3D(key[0]).xyz, target_xy)
                    for key, _, target_xy in view_rows[name] if key in key_set]
            output_path = (overlay_dir / f"{source_path.parent.name}__"
                           f"{target_path.parent.name}__{Path(name).stem}.jpg")
            overlays[name] = _overlay(target_model, target_images[name], rows,
                                      (scale, rotation, translation),
                                      target_path.parent / "trainer_input/undistorted/images",
                                      output_path)
    return {"status": "checked", "src": source_path.name, "dst": target_path.name,
            "shared_views": len(shared), "training_views": len(training_views),
            "heldout_views": len(heldout_views), "track_pairs": len(keys),
            "training_track_pairs": len(train_keys), "inliers": int(train_inliers.sum()),
            "split_database_observations": observation_counts,
            "scale": scale, "R": rotation.tolist(), "t": translation.tolist(),
            "normalized_inlier_median": float(np.median(training_errors[train_inliers]) / radius),
            "heldout_normalized_median": (
                float(np.median(heldout_errors) / radius) if len(heldout_errors) else None
            ),
            "camera_rotation_median_deg": float(np.median(pose_errors)),
            "camera_rotation_p90_deg": float(np.quantile(pose_errors, .9)),
            "inlier_track_ratio": float(train_inliers.mean()),
            "reprojection_median_px": (
                float(np.median(reprojection_errors)) if reprojection_errors else None
            ),
            "reprojection_p90_px": (
                float(np.quantile(reprojection_errors, .9)) if reprojection_errors else None
            ),
            "heldout_reprojection_median_px": (
                float(np.median(heldout_pixel_errors)) if heldout_pixel_errors else None
            ),
            "heldout_reprojection_p90_px": (
                float(np.quantile(heldout_pixel_errors, .9)) if heldout_pixel_errors else None
            ),
            "overlays": overlays}


def check_plan(plan_path: Path, blocks: Path, overlay_dir: Path | None = None,
               overlay_pairs: set[tuple[str, str]] | None = None) -> list[dict]:
    """Check adjacent blocks listed in a plan, restricted to consecutive clip names."""
    plan = json.loads(plan_path.read_text())
    names = [entry["name"] if isinstance(entry, dict) else entry for entry in plan]
    by_clip: dict[str, list[str]] = {}
    for name in names:
        clip, _ = name.rsplit("_", 1)
        by_clip.setdefault(clip, []).append(name)
    results = []
    for names_in_clip in by_clip.values():
        ordered = sorted(names_in_clip, key=lambda item: int(item.rsplit("_", 1)[1]))
        for source, target in itertools.pairwise(ordered):
            try:
                pair_overlay_dir = (overlay_dir if overlay_pairs is None
                                    or (source, target) in overlay_pairs else None)
                result = align_pair(blocks / source / "model", blocks / target / "model",
                                    pair_overlay_dir)
            except Exception as error:  # Keep diagnostics for all seams.
                result = {"status": "error", "reason": f"{type(error).__name__}: {error}"}
            result.update(src=source, dst=target)
            results.append(result)
    return results
