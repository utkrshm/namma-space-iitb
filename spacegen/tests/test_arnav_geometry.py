"""Frame conventions of spacegen.arnav: image rotation for phone sensors, ARCore → floor fit."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from spacegen.arnav.align import ARCORE_TO_ZUP, GL_TO_COLMAP, ArcoreAlignment, rot_z
from spacegen.arnav.server import rotate_upright


def project(point_world, arcore_from_glcam, intrinsics):
    """Pixel of a world point for a GL-convention camera pose and pinhole intrinsics."""
    fx, fy, cx, cy = intrinsics
    cam_gl = np.linalg.inv(arcore_from_glcam) @ np.append(point_world, 1.0)
    x, y, z = GL_TO_COLMAP @ cam_gl[:3]  # COLMAP axes: y down, z forward
    return np.array([fx * x / z + cx, fy * y / z + cy])


def test_rotate_upright_keeps_projection_consistent():
    rng = np.random.default_rng(0)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.random(random_state=1).as_matrix()
    pose[:3, 3] = rng.normal(size=3)
    intrinsics = [500.0, 505.0, 320.0, 240.0]
    image = np.zeros((480, 640, 3), np.uint8)
    # A point 3 m in front of the camera, off-centre.
    point = pose[:3, :3] @ (GL_TO_COLMAP @ np.array([0.4, -0.3, 3.0])) + pose[:3, 3]
    u, v = project(point, pose, intrinsics)
    for turns in range(4):
        rotated, k, p = rotate_upright(image, intrinsics, pose, 90 * turns)
        u2, v2 = project(point, p, k)
        # Where that pixel lands after turning the image clockwise `turns` times.
        uu, vv, w, h = u, v, 640, 480
        for _ in range(turns):
            uu, vv, w, h = h - vv, uu, h, w
        assert rotated.shape[:2] == (h, w)
        assert np.allclose([u2, v2], [uu, vv], atol=1e-6)


def make_samples(rng, yaw, offset, scale, count, noise=0.0):
    """Camera poses in the floor frame and the matching ARCore (GL) poses."""
    samples = []
    floor_from_zup = np.eye(4)
    floor_from_zup[:3, :3] = scale * rot_z(yaw)
    floor_from_zup[:3, 3] = offset
    for _ in range(count):
        floor_pose = np.eye(4)
        floor_pose[:3, :3] = Rotation.from_euler(
            "zyx", [rng.uniform(-3, 3), 0.1, rng.uniform(-1.8, -1.4)]
        ).as_matrix()
        floor_pose[:3, 3] = [rng.uniform(-4, 4), rng.uniform(-4, 4), 1.5]
        zup_pose = np.linalg.inv(floor_from_zup) @ floor_pose
        zup_pose[:3, :3] /= scale  # rotation part only
        arcore = np.eye(4)
        arcore[:3, :3] = ARCORE_TO_ZUP.T @ zup_pose[:3, :3] @ GL_TO_COLMAP
        arcore[:3, 3] = ARCORE_TO_ZUP.T @ zup_pose[:3, 3]
        measured = floor_pose.copy()
        measured[:3, 3] += rng.normal(0, noise, 3)
        samples.append((arcore, measured, floor_pose))
    return samples, floor_from_zup


def test_alignment_recovers_yaw_offset_and_scale():
    rng = np.random.default_rng(4)
    yaw, offset, scale = 1.1, np.array([2.0, -3.0, 0.2]), 1.08
    samples, truth = make_samples(rng, yaw, offset, scale, 5)
    fit = ArcoreAlignment()
    for arcore, measured, _ in samples:
        assert fit.add(arcore, measured)["accepted"]
    assert math.isclose(fit.yaw, yaw, abs_tol=1e-6)
    assert math.isclose(fit.scale, scale, rel_tol=1e-6)
    assert np.allclose(fit.translation, offset, atol=1e-6)
    zup = np.eye(4)
    zup[:3, :3] = ARCORE_TO_ZUP
    assert np.allclose(fit.floor_from_arcore(), truth @ zup, atol=1e-6)


def test_alignment_rejects_an_outlier():
    rng = np.random.default_rng(5)
    samples, _ = make_samples(rng, -0.4, np.array([1.0, 1.0, 0.0]), 1.0, 4, noise=0.02)
    fit = ArcoreAlignment()
    for arcore, measured, _ in samples[:3]:
        fit.add(arcore, measured)
    arcore, measured, _ = samples[3]
    wrong = measured.copy()
    wrong[:3, 3] += [2.0, 0, 0]
    assert not fit.add(arcore, wrong)["accepted"]
    assert fit.residuals()["residual_m_max"] < 0.1
