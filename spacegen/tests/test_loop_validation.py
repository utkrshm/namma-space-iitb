import cv2
import numpy as np

from spacegen.sfm.loop_validation import triangulate_landmarks, verify_landmark_observations


def test_triangulation_recovers_positive_depth_points():
    camera = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    points = np.array([[-0.5, 0.1, 4.0], [0.4, -0.2, 6.0], [0.1, 0.3, 3.0]])
    rotation = np.eye(3)
    translation = np.array([-1.0, 0.0, 0.0])
    p_a, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), camera, None)
    p_b, _ = cv2.projectPoints(points, np.zeros(3), translation, camera, None)
    result = triangulate_landmarks(
        p_a.reshape(-1, 2), p_b.reshape(-1, 2), rotation, translation, camera
    )
    np.testing.assert_allclose(result, points, atol=1e-5)


def test_pnp_requires_consistent_positive_depth_support():
    rng = np.random.default_rng(4)
    camera = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    points = rng.uniform([-1, -1, 4], [1, 1, 8], (80, 3))
    pixels, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), camera, None)
    pixels = pixels.reshape(-1, 2)
    pixels[::3] += 100
    result = verify_landmark_observations(points, pixels, camera, minimum_inliers=40)
    assert result["accepted"]
    assert result["inliers"] >= 40
    assert not verify_landmark_observations(points[:3], pixels[:3], camera)["accepted"]
