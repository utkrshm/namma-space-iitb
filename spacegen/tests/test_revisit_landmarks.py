import numpy as np
import pycolmap as pc
import pytest

from spacegen.sfm.revisit_landmarks import View, check_group, localize


@pytest.mark.parametrize("spread,expected", [(1.0, True), (0.08, False)])
def test_real_pnp_unique_and_spatial_support(spread, expected):
    rng = np.random.default_rng(17)
    camera = pc.Camera(model="PINHOLE", width=800, height=800, params=[400.0, 400.0, 400.0, 400.0])
    rays = rng.uniform(-0.9, 0.9, (64, 2)) * spread
    xyz = np.column_stack([rays, np.ones(64)]) * rng.uniform(2, 8, (64, 1))
    view = View("block", camera, camera.img_from_cam(xyz), np.arange(64), xyz, None)
    matches = np.column_stack([np.arange(64)] * 2)
    result = localize(view, view, np.vstack([matches, matches]))
    assert result["passed"] is expected
    assert 60 <= result["inliers"] == result["unique"] <= 64
    assert result["median_px"] < 1e-4
    with pytest.raises(ValueError):
        localize(view, view, np.array([[0, -1]]))


def test_sim3_requires_distinct_supported_consistent_pairs():
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    rows = []
    for i in range(2):
        x = np.stack([np.eye(3, 4)] * 2)
        x[:, 0, 3] = [i, i + 0.1]
        y = rotation @ x
        y[:, :, 3] = 2 * y[:, :, 3] + [2, 4, 6]
        rows.append(dict(index=i, image_a=i, image_b=i, poses_a=x, poses_b=y, bilateral=True))
    test = check_group(rows)[0]
    assert test["credible"] and test["b_from_a"]["scale"] == pytest.approx(2)
    rows[1]["image_b"] = 0
    assert not check_group(rows)[0]["credible"]
    rows[1]["image_b"] = 1
    rows[1]["bilateral"] = False
    assert not check_group(rows)[0]["credible"]
    rows[1]["bilateral"] = True
    rows[1]["poses_b"][0, 2, 3] += 3
    assert not check_group(rows)[0]["compatible"]
