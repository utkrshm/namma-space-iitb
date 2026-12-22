"""Validate PocketTrack against visual SfM before exporting a metric COLMAP model.

Input poses are camera-to-floor-anchor transforms, quaternion xyzw, metres,
ARCore OpenGL camera axes. Image rotation is counter-clockwise in degrees, as
in ingest's rotation_deg. This convention is a hypothesis, not a calibration.
Visual pose and reprojection gates must pass before publishing any model.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from ..camera_config import SfmConfig
from .mapping import supplied_intrinsics
from .solve import solve_cameras


@dataclass(frozen=True)
class Options:
    min_common: int = 12
    max_center_m: float = 0.15
    max_rotation_deg: float = 8.0
    min_inlier_fraction: float = 0.8
    max_reprojection_px: float = 3.0
    min_points: int = 20
    min_retained_track_fraction: float = 0.25
    min_camera_tracks: int = 32
    min_camera_grid_cells: int = 4

    def __post_init__(self):
        if self.min_camera_tracks < 32:
            raise ValueError("PocketTrack requires at least 32 retained observations per camera")
        if not 0 < self.min_retained_track_fraction <= 1:
            raise ValueError("min_retained_track_fraction must be in (0, 1]")
        if not 1 <= self.min_camera_grid_cells <= 16:
            raise ValueError("min_camera_grid_cells must be between 1 and 16")


def parse_pose(frame, rotation_deg=0):
    """Return camera centre and OpenCV camera-from-world rotation, or None."""
    data = frame.get("pockettrack")
    if data is None and "pose" in frame:
        data = {"pose": frame["pose"], "tracking": frame.get("tracking")}
    if data is None and "translation" in frame and "quaternion_xyzw" in frame:
        try:
            data = {
                "pose": [*frame["translation"], *frame["quaternion_xyzw"]],
                "tracking": frame.get("tracking"),
            }
        except TypeError:
            return None
    if not isinstance(data, dict):
        return None
    tracking = data.get("tracking")
    if tracking is not None and str(tracking).lower() not in {
        "tracking",
        "good",
        "weak",
        "true",
        "1",
        "2",
    }:
        return None
    try:
        values = data.get("pose")
        if values is None:
            values = [data[k] for k in ("px", "py", "pz", "qx", "qy", "qz", "qw")]
        try:
            values = np.asarray(values, dtype=float)
        except ValueError:
            return None
        if values.shape != (7,) or not np.isfinite(values).all():
            return None
        norm = np.linalg.norm(values[3:])
        if norm < 1e-8:
            return None
        x, y, z, w = values[3:] / norm
        world_from_gl = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        angle = float(frame.get("rotation_deg", rotation_deg))
        if not np.isfinite(angle) or angle % 90:
            raise ValueError("PocketTrack image rotation must be a multiple of 90 degrees")
        a = np.deg2rad(angle)
        c, s = np.cos(a), np.sin(a)
        image_rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        return values[:3], image_rotation @ np.diag([1, -1, -1]) @ world_from_gl.T
    except (KeyError, TypeError, OverflowError):
        return None


def _similarity(source, target):
    a, b = source.mean(axis=0), target.mean(axis=0)
    x, y = source - a, target - b
    if np.linalg.matrix_rank(x, tol=1e-8) < 2:
        raise ValueError(
            "camera centres are degenerate; capture translation in multiple directions"
        )
    u, d, vt = np.linalg.svd(y.T @ x / len(x))
    sign = np.diag([1, 1, np.linalg.det(u @ vt)])
    rotation = u @ sign @ vt
    scale = np.sum(d * np.diag(sign)) / np.mean(np.sum(x * x, axis=1))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid similarity scale")
    return scale, rotation, b - scale * rotation @ a


def verify_poses(
    visual_centres, visual_rotations, centres, rotations, options=None, diagnostics=None
):
    """Deterministic RANSAC fit on 80%, evaluate the remaining 20% held out."""
    options = options or Options()
    n = len(centres)
    if n < options.min_common:
        raise ValueError(f"need at least {options.min_common} tracked visual cameras, got {n}")
    held = np.arange(n) % 5 == 0
    if diagnostics is not None:
        diagnostics.update(
            common=n,
            train=int((~held).sum()),
            heldout=int(held.sum()),
            heldout_indices=np.flatnonzero(held).tolist(),
        )
    train = np.flatnonzero(~held)
    rng = np.random.default_rng(42)
    best = None
    for _ in range(512):
        try:
            ids = rng.choice(train, 3, replace=False)
            scale, rotation, translation = _similarity(visual_centres[ids], centres[ids])
        except ValueError:
            continue
        error = np.linalg.norm(
            scale * (visual_centres @ rotation.T) + translation - centres, axis=1
        )
        inliers = train[error[train] <= options.max_center_m]
        if best is None or len(inliers) > len(best):
            best = inliers
    if best is None or len(best) < 3:
        raise ValueError(
            "PocketTrack camera centres disagree with visual SfM; check sync and scale"
        )
    scale, rotation, translation = _similarity(visual_centres[best], centres[best])
    error = np.linalg.norm(scale * (visual_centres @ rotation.T) + translation - centres, axis=1)
    predicted = visual_rotations @ rotation.T
    relative = predicted @ np.transpose(rotations, (0, 2, 1))
    angle = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    good = (error <= options.max_center_m) & (angle <= options.max_rotation_deg)
    metrics = {
        "scale_m_per_visual_unit": float(scale),
        "train_inlier_fraction": float(good[~held].mean()),
        "heldout_inlier_fraction": float(good[held].mean()),
        "heldout_center_median_m": float(np.median(error[held])),
        "heldout_rotation_median_deg": float(np.median(angle[held])),
    }
    if diagnostics is not None:
        diagnostics.update(metrics)
        diagnostics["aligned_visual_centres"] = (
            scale * (visual_centres @ rotation.T) + translation
        ).tolist()
    if len(best) < int(np.ceil(len(train) * options.min_inlier_fraction)):
        raise ValueError(f"PocketTrack camera centres disagree with visual SfM: {metrics}")
    if (
        min(metrics["train_inlier_fraction"], metrics["heldout_inlier_fraction"])
        < options.min_inlier_fraction
    ):
        raise ValueError(
            f"PocketTrack pose agreement failed: {metrics}; check axes, rotation and timestamps"
        )
    return scale, rotation, translation, metrics


def _trajectory_overlay(path, aligned, tracked):
    """Visual diagnosis only: red aligned visual, green PocketTrack; coordinates in metres."""
    import cv2

    aligned, tracked = np.asarray(aligned), np.asarray(tracked)
    canvas = np.full((600, 1200, 3), 255, np.uint8)
    for panel, axes, title in ((0, (0, 2), "X/Z floor"), (1, (0, 1), "X/Y elevation")):
        all_points = np.concatenate((aligned[:, axes], tracked[:, axes]))
        low, high = all_points.min(axis=0), all_points.max(axis=0)
        scale = min(500 / max(high[0] - low[0], 1e-6), 480 / max(high[1] - low[1], 1e-6))
        for points, color in ((aligned, (0, 0, 220)), (tracked, (0, 150, 0))):
            xy = (points[:, axes] - (low + high) / 2) * scale
            xy[:, 0] += 300 + 600 * panel
            xy[:, 1] = 300 - xy[:, 1]
            cv2.polylines(canvas, [np.rint(xy).astype(np.int32)], False, color, 2)
            for p in np.rint(xy).astype(int):
                cv2.circle(canvas, tuple(p), 2, color, -1)
        cv2.putText(
            canvas, title, (20 + 600 * panel, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2
        )
    cv2.putText(
        canvas,
        "red: aligned visual, green: PocketTrack",
        (20, 570),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        2,
    )
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"could not write trajectory overlay: {path}")


def _reprojection_overlays(output, reference, model, pairs, image_points, points):
    import cv2

    output.mkdir(parents=True, exist_ok=True)
    for index in np.unique(np.linspace(0, len(pairs) - 1, min(3, len(pairs)), dtype=int)):
        image, (centre, rotation) = pairs[index]
        rgb = cv2.imread(str(reference / "images" / image.name))
        if rgb is None:
            raise ValueError(f"cannot read original undistorted image {image.name}")
        k = model.cameras[image.camera_id].calibration_matrix()
        for xy, point_id in image_points[image.image_id]:
            camera = rotation @ (points[point_id - 1][0] - centre)
            projected = k @ camera
            measured = tuple(np.rint(xy - 0.5).astype(int))
            predicted = tuple(np.rint(projected[:2] / projected[2] - 0.5).astype(int))
            cv2.line(rgb, measured, predicted, (0, 0, 255), 1)
            cv2.circle(rgb, measured, 2, (0, 255, 0), 1)
        if not cv2.imwrite(str(output / image.name), rgb):
            raise OSError(f"could not write reprojection overlay for {image.name}")


def _triangulate(observations, limit):
    rows = []
    for xy, k, rotation, centre in observations:
        p = k @ np.column_stack((rotation, -rotation @ centre))
        rows.extend((xy[0] * p[2] - p[0], xy[1] * p[2] - p[1]))
    _, _, vt = np.linalg.svd(np.asarray(rows))
    if abs(vt[-1, 3]) < 1e-10:
        return None
    point = vt[-1, :3] / vt[-1, 3]
    directions = [point - centre for _, _, _, centre in observations]
    if not np.isfinite(point).all() or any(np.linalg.norm(d) < 1e-10 for d in directions):
        return None
    directions = [direction / np.linalg.norm(direction) for direction in directions]
    if min(np.dot(a, b) for a in directions for b in directions) > np.cos(np.deg2rad(0.5)):
        return None
    for xy, k, rotation, centre in observations:
        camera = rotation @ (point - centre)
        if camera[2] <= 0:
            return None
        projected = k @ camera
        if np.linalg.norm(projected[:2] / projected[2] - xy) > limit:
            return None
    return point


def _coverage(usable, accepted_names):
    """Coverage of selected usable poses, not coverage of the entire capture or scene."""
    names = set(accepted_names)
    ordered = sorted(usable, key=lambda item: item[0]["position"])
    accepted = [(frame, pose) for frame, pose in ordered if frame["name"] in names]
    missing = [(frame, pose) for frame, pose in ordered if frame["name"] not in names]
    gaps, run = [], []
    for frame, _ in ordered:
        if frame["name"] not in names:
            run.append(frame)
        elif run:
            gaps.append(run)
            run = []
    if run:
        gaps.append(run)

    def bounds(items):
        if not items:
            return None
        xyz = np.stack([pose[0] for _, pose in items])
        return {"min_m": xyz.min(axis=0).tolist(), "max_m": xyz.max(axis=0).tolist()}

    distances = []
    if accepted:
        xyz = np.stack([pose[0] for _, pose in accepted])
        distances = [float(np.min(np.linalg.norm(xyz - pose[0], axis=1))) for _, pose in missing]
    times = [frame.get("timestamp_s") for frame, _ in accepted]
    time_gaps = [
        float(b - a)
        for a, b in pairwise(times)
        if isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and np.isfinite(a)
        and np.isfinite(b)
        and b >= a
    ]
    return {
        "scope": "usable selected frames only; unselected capture and unseen space are not covered",
        "usable_selected": len(ordered),
        "accepted": len(accepted),
        "accepted_fraction": len(accepted) / len(ordered) if ordered else 0.0,
        "missing_names": [frame["name"] for frame, _ in missing],
        "missing_runs": [
            {
                "first": group[0]["name"],
                "last": group[-1]["name"],
                "frames": len(group),
                "first_timestamp_s": group[0].get("timestamp_s"),
                "last_timestamp_s": group[-1].get("timestamp_s"),
            }
            for group in gaps
        ],
        "longest_missing_run_frames": max((len(group) for group in gaps), default=0),
        "max_time_between_accepted_s": max(time_gaps) if time_gaps else None,
        "usable_centres_bbox_m": bounds(ordered),
        "accepted_centres_bbox_m": bounds(accepted),
        "missing_nearest_accepted_median_m": float(np.median(distances)) if distances else None,
        "missing_nearest_accepted_max_m": max(distances) if distances else None,
    }


def _require_coverage(usable, accepted_names, minimum, report):
    coverage = report["coverage"] = _coverage(usable, accepted_names)
    coverage["required_fraction"] = minimum
    if coverage["accepted_fraction"] < minimum:
        raise ValueError(
            f"accepted pose coverage {coverage['accepted']}/{coverage['usable_selected']} "
            f"is below configured minimum {minimum:.3f}; inspect coverage gaps"
        )


def _require_track_support(
    candidate_tracks, image_points, image_info, options, report, *, allow_bad=False
):
    """Gate candidate survival and spatially distributed retained support in every camera."""
    retained = sum(len(points) for points in image_points.values())
    cameras = {}
    for image_id, points in image_points.items():
        name, width, height = image_info[image_id]
        cells = set()
        inside = 0
        for xy, _ in points:
            x, y = xy
            if 0 <= x < width and 0 <= y < height:
                inside += 1
                cells.add((min(int(x * 4 / width), 3), min(int(y * 4 / height), 3)))
        cameras[name] = {
            "retained_observations": len(points),
            "in_frame_observations": inside,
            "occupied_cells_4x4": len(cells),
        }
    count = report["counts"]["retriangulated_tracks"]
    fraction = count / candidate_tracks if candidate_tracks else 0.0
    report["track_support"] = {
        "candidate_tracks": candidate_tracks,
        "retained_tracks": count,
        "retained_fraction": fraction,
        "required_fraction": options.min_retained_track_fraction,
        "retained_observations": retained,
        "min_camera_tracks": options.min_camera_tracks,
        "min_camera_grid_cells_4x4": options.min_camera_grid_cells,
        "cameras": cameras,
    }
    bad = [
        name
        for name, support in cameras.items()
        if support["in_frame_observations"] < options.min_camera_tracks
        or support["occupied_cells_4x4"] < options.min_camera_grid_cells
    ]
    if allow_bad and bad:
        return bad
    if count < options.min_points or fraction < options.min_retained_track_fraction:
        raise ValueError(
            f"fixed-pose reprojection retained {count}/{candidate_tracks} tracks; "
            f"need at least {options.min_points} and fraction "
            f"{options.min_retained_track_fraction:.3f}"
        )
    if bad and not allow_bad:
        raise ValueError(f"insufficient distributed fixed-pose track support in cameras: {bad}")
    return bad


def _triangulate_tracks(model, pairs, options):
    """Rebuild all tracks from visual observations using only the retained cameras."""
    poses = {im.image_id: pose for im, pose in pairs}
    points, image_points = [], {im.image_id: [] for im, _ in pairs}
    candidate_tracks = 0
    for point in model.points3D.values():
        observations, elements = [], []
        for element in point.track.elements:
            if element.image_id not in poses:
                continue
            im = model.images[element.image_id]
            camera = model.cameras[im.camera_id]
            if camera.model.name not in ("PINHOLE", "SIMPLE_PINHOLE"):
                raise ValueError(f"unexpected undistorted camera model {camera.model.name}")
            centre, rotation = poses[element.image_id]
            observations.append(
                (im.points2D[element.point2D_idx].xy, camera.calibration_matrix(), rotation, centre)
            )
            elements.append(element.image_id)
        if len(observations) < 2:
            continue
        candidate_tracks += 1
        xyz = _triangulate(observations, options.max_reprojection_px)
        if xyz is None:
            continue
        point_id = len(points) + 1
        track = []
        for image_id, (xy, _, _, _) in zip(elements, observations, strict=True):
            index = len(image_points[image_id])
            image_points[image_id].append((xy, point_id))
            track.extend((image_id, index))
        residuals = []
        for xy, k, rotation, centre in observations:
            projected = k @ (rotation @ (xyz - centre))
            residuals.append(np.linalg.norm(projected[:2] / projected[2] - xy))
        points.append((xyz, point.color, track, float(np.mean(residuals))))
    return points, image_points, candidate_tracks


def _filter_support(model, pairs, usable, minimum, options, report):
    report["support_filter"] = []
    initial_camera_count = len(pairs)
    # Every unsuccessful iteration removes at least one camera, so this is bounded.
    for iteration in range(len(pairs) + 1):
        points, image_points, candidate_tracks = _triangulate_tracks(model, pairs, options)
        report["counts"].update(
            visual_tracks=model.num_points3D(),
            candidate_tracks=candidate_tracks,
            retriangulated_tracks=len(points),
            accepted_poses=len(pairs),
            rejected_low_support_poses=initial_camera_count - len(pairs),
        )
        if points:
            report["reprojection_mean_per_track_median_px"] = float(
                np.median([point[3] for point in points])
            )
        image_info = {
            im.image_id: (
                im.name,
                model.cameras[im.camera_id].width,
                model.cameras[im.camera_id].height,
            )
            for im, _ in pairs
        }
        bad = _require_track_support(
            candidate_tracks, image_points, image_info, options, report, allow_bad=True
        )
        report["support_filter"].append(
            {
                "iteration": iteration,
                "removed": {name: report["track_support"]["cameras"][name] for name in bad},
                "candidate_tracks": candidate_tracks,
                "retained_tracks": len(points),
            }
        )
        report["coverage_phase"] = "after_support_filter"
        if not bad:
            _require_coverage(usable, [im.name for im, _ in pairs], minimum, report)
            return pairs, points, image_points
        bad_names = set(bad)
        pairs = [(im, pose) for im, pose in pairs if im.name not in bad_names]
        report["counts"]["accepted_poses"] = len(pairs)
        report["counts"]["rejected_low_support_poses"] = initial_camera_count - len(pairs)
        _require_coverage(usable, [im.name for im, _ in pairs], minimum, report)
    raise ValueError("fixed-pose support filter did not converge")


def _run_pockettrack_visual_reference(ingest_dir, output_dir, config, device="cuda", options=None):
    """Export fixed-pose retriangulated tracks, or fail without a downstream model."""
    options = options or Options()
    ingest, output = Path(ingest_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "undistorted"
    shutil.rmtree(target, ignore_errors=True)
    (output / "manifest.json").unlink(missing_ok=True)
    report_path = output / "pockettrack_report.json"
    overlay_path = output / "trajectory_overlay.jpg"
    overlay_path.unlink(missing_ok=True)
    shutil.rmtree(output / "reprojection_overlays", ignore_errors=True)
    report = {
        "status": "failed",
        "convention": "hypothesis: ARCore OpenGL camera-to-floor-anchor; image rotation CCW",
        "calibration_assumptions": (
            "supplied intrinsics describe decoded image; pinhole, no distortion; unit zoom"
        ),
    }
    try:
        import pycolmap

        listing = json.loads((ingest / "frames.json").read_text())
        frames = {f["name"]: f for f in listing["frames"]}
        usable = [
            (f, pose)
            for f in frames.values()
            if (pose := parse_pose(f, listing.get("rotation_deg", 0))) is not None
        ]
        report["counts"] = {"input_frames": len(frames), "usable_tracked": len(usable)}
        usable_names = {f["name"] for f, _ in usable}
        report["unusable_selected_frames"] = [
            {"name": f["name"], "timestamp_s": f.get("timestamp_s")}
            for f in frames.values()
            if f["name"] not in usable_names
        ]
        report["visual_reference_limitation"] = (
            "Only visually registered selected frames can be validated or exported; "
            "this does not recover unregistered PocketTrack poses or unseen space."
        )
        if config is None:
            from ..camera_config import SfmConfig

            config = SfmConfig()
        visual_report = solve_cameras(ingest, output / "visual_reference", config, device=device)
        report["visual_reference"] = visual_report
        calibrated_model = pycolmap.Reconstruction(output / "visual_reference" / "sparse" / "0")
        for image in calibrated_model.images.values():
            if not image.has_pose or image.name not in frames:
                continue
            camera = calibrated_model.cameras[image.camera_id]
            if camera.model.name != "PINHOLE" or not np.allclose(
                camera.params, supplied_intrinsics(frames[image.name]), rtol=1e-8, atol=1e-6
            ):
                raise ValueError(f"visual mapping changed supplied calibration for {image.name}")
        reference = output / "visual_reference" / "undistorted"
        model = pycolmap.Reconstruction(reference / "sparse")
        images = sorted(
            (im for im in model.images.values() if im.has_pose and im.name in frames),
            key=lambda im: frames[im.name]["position"],
        )
        pairs = [(im, parse_pose(frames[im.name], listing.get("rotation_deg", 0))) for im in images]
        pairs = [(im, pose) for im, pose in pairs if pose is not None]
        report["counts"].update(
            visual_registered=len(images),
            common=len(pairs),
            common_fraction_of_usable=len(pairs) / max(len(usable), 1),
        )
        report["coverage_phase"] = "visual_reference_registered"
        _require_coverage(
            usable, [im.name for im, _ in pairs], config.min_registered_fraction, report
        )
        vc = np.array([im.projection_center() for im, _ in pairs])
        vr = np.array([im.cam_from_world().matrix()[:, :3] for im, _ in pairs])
        centres = np.array([pose[0] for _, pose in pairs])
        rotations = np.array([pose[1] for _, pose in pairs])
        diagnostics = report["agreement"] = {}
        try:
            scale, alignment, translation, _metrics = verify_poses(
                vc, vr, centres, rotations, options, diagnostics
            )
        finally:
            aligned = diagnostics.pop("aligned_visual_centres", None)
            if aligned is not None:
                _trajectory_overlay(overlay_path, aligned, centres)
            if "heldout_indices" in diagnostics:
                diagnostics["heldout_names"] = [
                    pairs[i][0].name for i in diagnostics["heldout_indices"]
                ]
        errors = np.linalg.norm(scale * (vc @ alignment.T) + translation - centres, axis=1)
        relative = (vr @ alignment.T) @ np.transpose(rotations, (0, 2, 1))
        angles = np.degrees(
            np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1))
        )
        aligned_centres = {
            im.image_id: scale * (alignment @ centre) + translation
            for (im, _), centre in zip(pairs, vc, strict=True)
        }
        pairs = [
            pair
            for pair, error, angle in zip(pairs, errors, angles, strict=True)
            if error <= options.max_center_m and angle <= options.max_rotation_deg
        ]
        report["counts"]["accepted_poses"] = len(pairs)
        report["counts"]["rejected_common_poses"] = len(centres) - len(pairs)
        report["coverage_phase"] = "accepted_after_pose_agreement"
        _require_coverage(
            usable, [im.name for im, _ in pairs], config.min_registered_fraction, report
        )
        pairs, points, image_points = _filter_support(
            model, pairs, usable, config.min_registered_fraction, options, report
        )
        _trajectory_overlay(
            overlay_path,
            [aligned_centres[im.image_id] for im, _ in pairs],
            [pose[0] for _, pose in pairs],
        )
        _reprojection_overlays(
            output / "reprojection_overlays", reference, model, pairs, image_points, points
        )
        target_sparse = target / "sparse"
        target_sparse.mkdir(parents=True)
        shutil.copytree(reference / "images", target / "images")
        cameras = list(model.cameras.values())
        (target_sparse / "cameras.txt").write_text(
            "".join(
                f"{c.camera_id} {c.model.name} {c.width} {c.height} "
                f"{' '.join(map(str, c.params))}\n"
                for c in cameras
            )
        )
        from scipy.spatial.transform import Rotation

        lines = []
        for im, (centre, rotation) in pairs:
            q = Rotation.from_matrix(rotation).as_quat()
            t = -rotation @ centre
            lines.append(
                f"{im.image_id} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} "
                f"{im.camera_id} {im.name}\n"
            )
            lines.append(
                " ".join(f"{xy[0]} {xy[1]} {pid}" for xy, pid in image_points[im.image_id]) + "\n"
            )
        (target_sparse / "images.txt").write_text("".join(lines))
        (target_sparse / "points3D.txt").write_text(
            "".join(
                f"{i} {' '.join(map(str, xyz))} {' '.join(map(str, color))} {error} "
                f"{' '.join(map(str, track))}\n"
                for i, (xyz, color, track, error) in enumerate(points, 1)
            )
        )
        # Validate the exact handoff with COLMAP, not just our text serialization.
        exported = pycolmap.Reconstruction(target_sparse)
        if exported.num_points3D() != len(points) or exported.num_reg_images() != len(pairs):
            raise ValueError("COLMAP rejected the exported fixed-pose reconstruction")
        report.update(
            status="passed",
            points=len(points),
            registered=len(pairs),
            units="metres",
            world_axes="PocketTrack floor-anchor coordinates, ARCore +Y up",
            intrinsics="supplied resized and rotated PINHOLE calibration, fixed during mapping",
            trajectory_overlay=overlay_path.name,
            reprojection_overlays="reprojection_overlays",
        )
        return {"frames": len(frames), "largest_model": {"registered": len(pairs)}}
    except Exception as exc:
        shutil.rmtree(target, ignore_errors=True)
        report["error"] = str(exc)
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n")


def _publish_pretriangulated(
    ingest, target, frames, listing, source, database, report, report_path
):
    """Validate a completed full fixed-pose run before copying its binary handoff."""
    import sqlite3

    import pycolmap

    if database is None or not Path(database).is_file():
        raise ValueError("pretriangulated model requires its matching database snapshot")
    database = Path(database).resolve()
    completion_path = source.parent / "report.json"
    completion = json.loads(completion_path.read_text())
    expected = {frame["name"]: frame for frame in frames}
    if len(expected) != len(frames) or not frames:
        raise ValueError("ingest contains duplicate names or no frames")
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        rows = db.execute("SELECT image_id, name, camera_id FROM images").fetchall()
    db_images = {name: (image_id, camera_id) for image_id, name, camera_id in rows}
    if len(db_images) != len(rows) or set(db_images) != set(expected):
        raise ValueError("matching database image names differ from ingest")
    for filename in ("cameras.bin", "images.bin", "points3D.bin"):
        if not (source / filename).is_file():
            raise FileNotFoundError(source / filename)
    model = pycolmap.Reconstruction(source)
    images = {image.name: image for image in model.images.values()}
    if len(images) != len(model.images) or set(images) != set(expected):
        raise ValueError("pretriangulated image names differ from ingest")
    n = len(frames)
    if (
        any(
            completion.get(key) != n
            for key in ("selected_frames", "registered_images", "fixed_pose_checks_passed")
        )
        or model.num_reg_images() != n
    ):
        raise ValueError("full run did not pass all fixed-pose checks")
    if completion.get("points3D") != model.num_points3D() or not model.num_points3D():
        raise ValueError("full run point count differs from model or is empty")
    for name, image in images.items():
        frame = expected[name]
        if (image.image_id, image.camera_id) != db_images[name] or not image.has_pose:
            raise ValueError(f"image identity or pose differs from database for {name}")
        pose = parse_pose(frame, listing.get("rotation_deg", 0))
        if pose is None:
            raise ValueError(f"invalid fixed pose for {name}")
        centre, rotation = pose
        if not np.allclose(image.projection_center(), centre, rtol=0, atol=1e-8) or not np.allclose(
            image.cam_from_world().matrix()[:, :3], rotation, rtol=0, atol=1e-8
        ):
            raise ValueError(f"fixed pose differs for {name}")
        camera = model.cameras[image.camera_id]
        if (
            camera.model.name != "PINHOLE"
            or (camera.width, camera.height) != (frame["width"], frame["height"])
            or not np.allclose(camera.params, supplied_intrinsics(frame), rtol=1e-7, atol=1e-5)
        ):
            raise ValueError(f"fixed intrinsics differ for {name}")
        if not (ingest / "images" / name).is_file():
            raise FileNotFoundError(f"missing ingest image {name}")
    observations = 0
    colored = 0
    for point_id, point in model.points3D.items():
        if not np.isfinite(point.xyz).all() or len(point.track.elements) < 2:
            raise ValueError(f"invalid point or track {point_id}")
        colored += bool(np.any(point.color))
        for element in point.track.elements:
            image = model.images[element.image_id]
            if element.point2D_idx >= len(image.points2D):
                raise ValueError(f"broken track link for point {point_id}")
            observation = image.points2D[element.point2D_idx]
            if not observation.has_point3D() or observation.point3D_id != point_id:
                raise ValueError(f"broken track link for point {point_id}")
            observations += 1
    for image in images.values():
        for index, observation in enumerate(image.points2D):
            if observation.has_point3D():
                point = model.points3D[observation.point3D_id]
                if not any(
                    e.image_id == image.image_id and e.point2D_idx == index
                    for e in point.track.elements
                ):
                    raise ValueError(f"broken image observation link for {image.name}")
    if observations != completion.get("observations") or not colored:
        raise ValueError("observation count differs or point colors are absent")
    digest = hashlib.sha256()
    with database.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    target.mkdir()
    (target / "sparse").mkdir()
    for filename in ("cameras.bin", "images.bin", "points3D.bin"):
        shutil.copy2(source / filename, target / "sparse" / filename)
    shutil.copytree(ingest / "images", target / "images")
    report.update(
        status="passed",
        source_model=str(source),
        source_report=str(completion_path),
        matching_database=str(database),
        matching_database_sha256=digest.hexdigest(),
        counts={
            "input_frames": n,
            "registered": n,
            "points": model.num_points3D(),
            "track_observations": observations,
            "nonblack_points": colored,
        },
        pose_adjustment="none",
        calibration="supplied fixed PINHOLE intrinsics",
        heldout_validation={
            "status": "not_run",
            "reason": "all selected views used; no independent holdout",
        },
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return {"frames": n, "largest_model": {"registered": n}}


def run_pockettrack(
    ingest_dir,
    output_dir,
    config=None,
    device="cuda",
    options=None,
    *,
    matching_database=None,
    pretriangulated_model=None,
):
    """Triangulate matched observations at the supplied PocketTrack camera poses.

    ``matching_database`` is an explicit, validated COLMAP database path. It must
    contain keypoints and verified two-view geometries for the ingested image names.
    Camera poses and calibration are fixed; no visual camera mapper is run.
    Output coordinates are PocketTrack floor-anchor metres.
    """
    import sqlite3
    import tempfile

    import pycolmap

    from .mapping import supplied_intrinsics

    ingest, output = Path(ingest_dir).resolve(), Path(output_dir).resolve()
    listing = json.loads((ingest / "frames.json").read_text())
    frames = sorted(listing["frames"], key=lambda frame: frame["position"])
    report_path = output / "pockettrack_report.json"
    target = output / "undistorted"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing reconstruction: {target}")
    report = {
        "status": "failed",
        "method": "fixed_pose_triangulation",
        "units": "metres",
        "pose_convention": "ARCore OpenGL camera-to-floor-anchor; image rotation CCW",
    }
    output.mkdir(parents=True, exist_ok=True)
    scratch = None
    try:
        if pretriangulated_model is not None:
            return _publish_pretriangulated(
                ingest,
                target,
                frames,
                listing,
                Path(pretriangulated_model).resolve(),
                matching_database,
                report,
                report_path,
            )
        if matching_database is None:
            from .solve import build_matching_database

            config = config or SfmConfig()
            database, matching_summary = build_matching_database(
                ingest, output / "matching", config, device
            )
            report["matching"] = {"source": "generated", **matching_summary}
        else:
            database = Path(matching_database).resolve()
            if not database.is_file():
                raise FileNotFoundError(f"matching database does not exist: {database}")
            report["matching"] = {"source": "provided"}
        report["matching_database"] = str(database)
        hasher = hashlib.sha256()
        with database.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        report["matching_database_sha256"] = hasher.hexdigest()
        scratch = Path(tempfile.mkdtemp(prefix="pockettrack-fixed-", dir=output))
        db = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        try:
            rows = db.execute("SELECT image_id,name,camera_id FROM images ORDER BY name").fetchall()
            available = {name: (image_id, camera_id) for image_id, name, camera_id in rows}
            present_frames = [frame for frame in frames if frame["name"] in available]
            usable = {
                frame["name"]: parse_pose(frame, listing.get("rotation_deg", 0))
                for frame in present_frames
            }
            usable = {name: pose for name, pose in usable.items() if pose is not None}
            expected = {frame["name"] for frame in frames}
            missing = sorted(expected - available.keys())
            report["counts"] = {
                "input_frames": len(frames),
                "database_images": len(available),
                "matched_input_images": len(present_frames),
                "usable_fixed_poses": len(usable),
                "missing_database_images": len(missing),
            }
            if missing:
                raise ValueError(
                    f"matching database is missing {len(missing)} ingested image names: "
                    f"{missing[:5]}"
                )
            if len(usable) < 2:
                raise ValueError("at least two database images with valid fixed poses are required")

            database_api = pycolmap.Database.open(database)
            try:
                cameras_by_id = {
                    camera.camera_id: camera for camera in database_api.read_all_cameras()
                }
                missing_keypoints = []
                for frame in present_frames:
                    name = frame["name"]
                    image_id, camera_id = available[name]
                    if database_api.num_keypoints_for_image(image_id) == 0:
                        missing_keypoints.append(name)
                    expected_params = supplied_intrinsics(frame)
                    camera = cameras_by_id[camera_id]
                    if (
                        camera.model.name != "PINHOLE"
                        or (camera.width, camera.height) != (frame["width"], frame["height"])
                        or not np.allclose(camera.params, expected_params, rtol=1e-7, atol=1e-5)
                    ):
                        raise ValueError(f"matching database calibration differs for {name}")
                if missing_keypoints:
                    raise ValueError(
                        "matching database has no keypoints for "
                        f"{len(missing_keypoints)} input images"
                    )
            finally:
                database_api.close()

            cameras = {}
            lines = []
            from scipy.spatial.transform import Rotation

            for frame in present_frames:
                name = frame["name"]
                if name not in usable:
                    continue
                image_id, camera_id = available[name]
                params = supplied_intrinsics(frame)
                signature = (frame["width"], frame["height"], params)
                if camera_id in cameras and cameras[camera_id] != signature:
                    raise ValueError(
                        f"database camera {camera_id} conflicts with supplied calibration"
                    )
                cameras[camera_id] = signature
                centre, rotation = usable[name]
                quaternion = Rotation.from_matrix(rotation).as_quat()
                translation = -rotation @ centre
                lines.append(
                    f"{image_id} {quaternion[3]} {quaternion[0]} {quaternion[1]} {quaternion[2]} "
                    f"{translation[0]} {translation[1]} {translation[2]} {camera_id} {name}\n\n"
                )
            (scratch / "images.txt").write_text("".join(lines))
            (scratch / "cameras.txt").write_text(
                "".join(
                    f"{camera_id} PINHOLE {width} {height} {' '.join(map(str, params))}\n"
                    for camera_id, (width, height, params) in cameras.items()
                )
            )
            (scratch / "points3D.txt").write_text("")
            reconstruction = pycolmap.Reconstruction(scratch)
            triangulation = scratch / "triangulated"
            triangulation.mkdir()
            triangulation_options = pycolmap.IncrementalPipelineOptions()
            triangulation_options.num_threads = 4
            triangulation_options.ba_use_gpu = False
            triangulation_options.extract_colors = True
            reconstruction = pycolmap.triangulate_points(
                reconstruction,
                database,
                ingest / "images",
                triangulation,
                options=triangulation_options,
                refine_intrinsics=False,
            )
            # COLMAP's triangulator preserves supplied poses. Check before publishing.
            for image in reconstruction.images.values():
                if image.name in usable:
                    centre, rotation = usable[image.name]
                    if not np.allclose(image.projection_center(), centre, atol=1e-8):
                        raise ValueError(f"triangulation changed fixed pose for {image.name}")
                    if not np.allclose(image.cam_from_world().matrix()[:, :3], rotation, atol=1e-8):
                        raise ValueError(f"triangulation changed fixed rotation for {image.name}")
            if reconstruction.num_points3D() == 0:
                raise ValueError("fixed-pose triangulation produced no valid 3D points")
            invalid_tracks = 0
            for point_id, point in reconstruction.points3D.items():
                for element in point.track.elements:
                    image = reconstruction.images[element.image_id]
                    if (
                        element.point2D_idx >= len(image.points2D)
                        or not image.points2D[element.point2D_idx].has_point3D()
                        or image.points2D[element.point2D_idx].point3D_id != point_id
                    ):
                        invalid_tracks += 1
            if invalid_tracks:
                raise ValueError(f"COLMAP model contains {invalid_tracks} broken point-track links")

            target.mkdir()
            sparse = target / "sparse"
            sparse.mkdir()
            reconstruction.write(sparse)
            shutil.copytree(ingest / "images", target / "images")
            report.update(
                status="passed",
                counts={
                    **report["counts"],
                    "registered": reconstruction.num_reg_images(),
                    "points": reconstruction.num_points3D(),
                    "track_observations": sum(
                        len(point.track.elements) for point in reconstruction.points3D.values()
                    ),
                },
                pose_adjustment="none",
                calibration="supplied fixed PINHOLE intrinsics",
                heldout_validation={
                    "status": "not_run",
                    "reason": (
                        "this reconstruction uses all selected views; "
                        "no independent holdout was run"
                    ),
                },
            )
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            return {
                "frames": len(frames),
                "largest_model": {"registered": reconstruction.num_reg_images()},
            }
        finally:
            db.close()
    except Exception as exc:
        shutil.rmtree(target, ignore_errors=True)
        report["error"] = str(exc)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        raise
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
