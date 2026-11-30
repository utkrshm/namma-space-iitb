"""Vendored sequential-reference rotation verification for retrieval loops."""

from __future__ import annotations

import cv2
import numpy as np


def normalized_points(model, image, xy):
    camera = model.cameras[image.camera_id]
    params = camera.params
    if camera.model.name in ("OPENCV", "OPENCV_FISHEYE"):
        k = np.array([[params[0], 0, params[2]], [0, params[1], params[3]], [0, 0, 1]])
        distortion = np.array(params[4:8])
    elif camera.model.name == "SIMPLE_RADIAL":
        k = np.array([[params[0], 0, params[1]], [0, params[0], params[2]], [0, 0, 1]])
        distortion = np.array([params[3], 0, 0, 0])
    else:
        k, distortion = camera.calibration_matrix(), np.zeros(4)
    shifted = (xy + 0.5).reshape(-1, 1, 2).astype(np.float64)
    if camera.model.name == "OPENCV_FISHEYE":
        return cv2.fisheye.undistortPoints(shifted, k, distortion).reshape(-1, 2)
    return cv2.undistortPoints(shifted, k, distortion).reshape(-1, 2)


def relative_rotation(a, b, threshold):
    if len(a) < 16:
        return None, 0
    essential, mask = cv2.findEssentialMat(a, b, np.eye(3), cv2.USAC_MAGSAC, 0.999, threshold)
    if essential is None or essential.shape != (3, 3):
        return None, 0
    count, rotation, _, _ = cv2.recoverPose(essential, a, b, np.eye(3), mask=mask)
    return rotation, int(count)


def rotation_angle_deg(rotation):
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))


def check_loops(
    matches, listing, features, names, reference_models, max_rotation_deg, ransac_px, min_inliers
):
    kinds = {(p["i"], p["j"]): p["kind"] for p in listing}
    located = {}
    for number, model in enumerate(reference_models):
        for image in model.images.values():
            if image.has_pose:
                located[image.name] = (number, model, image)
    kept, records = {}, []
    for (i, j), pair_matches in matches.items():
        if kinds[(i, j)] != "retrieval":
            kept[(i, j)] = pair_matches
            continue
        record = {"i": i, "j": j}
        a, b = located.get(names[i]), located.get(names[j])
        if a is None or b is None:
            record["accepted"], record["reason"] = False, "unregistered in reference"
        elif a[0] != b[0]:
            record["accepted"], record["reason"] = (
                len(pair_matches) >= 2 * min_inliers,
                "joins models",
            )
        else:
            model = a[1]
            xy_a = normalized_points(model, a[2], features[i]["keypoints"][pair_matches[:, 0]])
            xy_b = normalized_points(model, b[2], features[j]["keypoints"][pair_matches[:, 1]])
            focal = model.cameras[a[2].camera_id].mean_focal_length()
            measured, inliers = relative_rotation(xy_a, xy_b, ransac_px / focal)
            record["inliers"] = inliers
            if measured is None:
                record["accepted"], record["reason"] = False, "no essential matrix"
            else:
                expected = (
                    b[2].cam_from_world().rotation.matrix()
                    @ a[2].cam_from_world().rotation.matrix().T
                )
                error = rotation_angle_deg(measured @ expected.T)
                record["rotation_error_deg"] = error
                record["accepted"], record["reason"] = error <= max_rotation_deg, "rotation"
        if record["accepted"]:
            kept[(i, j)] = pair_matches
        records.append(record)
    errors = [r["rotation_error_deg"] for r in records if "rotation_error_deg" in r]
    return kept, {
        "checked": len(records),
        "accepted": int(sum(r["accepted"] for r in records)),
        "joins_models": int(sum(r.get("reason") == "joins models" for r in records)),
        "rotation_error_deg_percentiles": {
            str(q): float(np.percentile(errors, q)) for q in (0, 25, 50, 75, 100)
        }
        if errors
        else {},
        "pairs": records,
    }
