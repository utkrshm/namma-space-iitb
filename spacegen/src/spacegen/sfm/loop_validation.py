"""Geometry checks for retrieval loops using landmarks observed across view neighborhoods."""

from __future__ import annotations

import cv2
import numpy as np


def triangulate_landmarks(
    points_a: np.ndarray,
    points_b: np.ndarray,
    rotation_b_from_a: np.ndarray,
    translation_b_from_a: np.ndarray,
    camera_matrix: np.ndarray,
) -> np.ndarray:
    """Triangulate pixel correspondences; return NaN for points behind either camera."""
    if len(points_a) != len(points_b):
        raise ValueError("point arrays must have equal lengths")
    if len(points_a) < 2:
        return np.empty((0, 3), dtype=np.float64)
    projection_a = camera_matrix @ np.column_stack((np.eye(3), np.zeros(3)))
    projection_b = camera_matrix @ np.column_stack((rotation_b_from_a, translation_b_from_a))
    homogeneous = cv2.triangulatePoints(
        projection_a, projection_b, points_a.T.astype(float), points_b.T.astype(float)
    )
    points = (homogeneous[:3] / homogeneous[3]).T
    depth_b = (rotation_b_from_a @ points.T + translation_b_from_a[:, None])[2]
    points[(points[:, 2] <= 0) | (depth_b <= 0)] = np.nan
    return points


def verify_landmark_observations(
    landmarks: np.ndarray,
    pixels: np.ndarray,
    camera_matrix: np.ndarray,
    *,
    reprojection_threshold: float = 3.0,
    minimum_inliers: int = 12,
) -> dict:
    """Estimate a query camera with PnP-RANSAC and report geometric support."""
    landmarks = np.asarray(landmarks, dtype=np.float64).reshape(-1, 3)
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    valid = np.isfinite(landmarks).all(axis=1) & np.isfinite(pixels).all(axis=1)
    landmarks, pixels = landmarks[valid], pixels[valid]
    result = {
        "inliers": 0,
        "observations": len(pixels),
        "accepted": False,
        "inlier_mask": np.zeros(len(valid), dtype=bool),
    }
    if len(pixels) < max(4, minimum_inliers):
        return result
    success, rotation_vector, translation, inliers = cv2.solvePnPRansac(
        landmarks,
        pixels,
        camera_matrix,
        None,
        iterationsCount=2000,
        reprojectionError=reprojection_threshold,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or inliers is None:
        return result
    selected = inliers.ravel()
    rotation, _ = cv2.Rodrigues(rotation_vector)
    camera_points = (rotation @ landmarks.T + translation)[2]
    positive = camera_points > 0
    selected = selected[positive[selected]]
    result.update(
        inliers=len(selected),
        accepted=len(selected) >= minimum_inliers,
        inlier_mask=np.isin(np.arange(len(valid)), selected),
    )
    return result


def validate_multiview_loop(
    landmark_sets: list[tuple[np.ndarray, np.ndarray]],
    camera_matrix: np.ndarray,
    *,
    minimum_views: int = 3,
    minimum_inliers: int = 12,
) -> dict:
    """Require successful local landmark registration in multiple neighboring views."""
    view_results = [
        verify_landmark_observations(points, pixels, camera_matrix, minimum_inliers=minimum_inliers)
        for points, pixels in landmark_sets
    ]
    supported = sum(result["accepted"] for result in view_results)
    return {
        "accepted": supported >= minimum_views,
        "supported_views": supported,
        "view_count": len(view_results),
        "views": view_results,
    }
