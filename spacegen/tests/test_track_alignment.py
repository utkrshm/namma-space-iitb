import numpy as np
import pytest

from spacegen.sfm.track_alignment import fit_sim3, robust_sim3


def test_robust_sim3_recovers_transform_and_rejects_outliers():
    rng = np.random.default_rng(4)
    source = rng.normal(size=(80, 3))
    angle = 0.4
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    target = 1.8 * (rotation @ source.T).T + [2, -1, 3]
    target += rng.normal(0, 0.0001, target.shape)
    target[:15] += 10
    scale, fitted_rotation, translation, inliers, _ = robust_sim3(source, target, seed=9)
    assert inliers.sum() >= 60
    assert not inliers[:15].any()
    assert scale == pytest.approx(1.8, rel=0.001)
    np.testing.assert_allclose(fitted_rotation, rotation, atol=0.001)
    np.testing.assert_allclose(translation, [2, -1, 3], atol=0.001)


def test_fit_sim3_rejects_invalid_shapes_and_degenerate_points():
    with pytest.raises(ValueError, match="matching"):
        fit_sim3(np.zeros((3, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="degenerate"):
        fit_sim3(np.ones((4, 3)), np.ones((4, 3)))


def test_robust_sim3_rejects_insufficient_points():
    with pytest.raises(ValueError, match="three finite"):
        robust_sim3(np.array([[0., 0, 0], [1, 0, 0]]), np.array([[0., 0, 0], [1, 0, 0]]))
