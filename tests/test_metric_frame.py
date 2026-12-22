import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.bundle.geometry import estimate_frame, transform
from src.config import load_config
from src.labeling.inference import estimate_scene_frame


def metric_geometry():
    # The anchor is 0.4 m above the floor; camera height is 2 m, not 1.5 m.
    x, z = np.meshgrid(np.linspace(-2, 2, 21), np.linspace(-2, 2, 21))
    points = np.column_stack((x.ravel(), np.full(x.size, -0.4), z.ravel()))
    pose = np.eye(4)
    pose[:3, 3] = [0.3, 1.6, -0.2]
    return [SimpleNamespace(world_to_camera=np.linalg.inv(pose))], points


def test_metric_floor_preserves_scale_and_uses_geometry_not_anchor():
    cameras, points = metric_geometry()
    frame = estimate_frame(cameras, points, metric=True, up=[0, 2, 0])
    floor = transform(points, frame["floor_from_world"])
    center = transform([0.3, 1.6, -0.2], frame["floor_from_world"])
    assert frame["metres_per_unit"] == 1
    assert frame["camera_height_world_units"] == pytest.approx(2)
    np.testing.assert_allclose(floor[:, 2], 0, atol=1e-12)
    np.testing.assert_allclose(center, [0, 0, 2], atol=1e-12)
    assert np.linalg.norm(floor[1] - floor[0]) == pytest.approx(0.2)
    point = [1, 0.5, -1]
    np.testing.assert_allclose(
        transform(point, frame["viewer_from_world"]),
        transform(transform(point, frame["floor_from_world"]), frame["viewer_from_floor"]),
    )


@pytest.mark.parametrize("up", [None, [0, 0, 0], [0, float("nan"), 0], [1, 2]])
def test_metric_requires_valid_up(up):
    cameras, points = metric_geometry()
    with pytest.raises(ValueError):
        estimate_frame(cameras, points, metric=True, up=up)


def test_report_selects_metric_and_checks_depth_scale(tmp_path):
    cameras, points = metric_geometry()
    sfm = tmp_path / "sfm"
    sfm.mkdir()
    report = sfm / "pockettrack_report.json"
    report.write_text(json.dumps({"status": "passed"}))
    (sfm / "manifest.json").write_text(
        json.dumps({"coordinate_frame": "pockettrack_floor_anchor_meters"})
    )
    frame = estimate_scene_frame(tmp_path, cameras, points, {})
    assert frame["metres_per_unit"] == 1
    with pytest.raises(ValueError, match=r"depth\.metres_per_unit"):
        estimate_scene_frame(tmp_path, cameras, points, {"metres_per_unit": 2})
    report.write_text(json.dumps({"status": "failed"}))
    with pytest.raises(ValueError, match="requires a passed pockettrack_report"):
        estimate_scene_frame(tmp_path, cameras, points, {})
    report.unlink()
    with pytest.raises(ValueError, match="requires a passed pockettrack_report"):
        estimate_scene_frame(tmp_path, cameras, points, {})


@pytest.mark.parametrize("coordinate_frame", [None, "visual_sfm"])
def test_stale_report_keeps_legacy_camera_height_scaling(tmp_path, coordinate_frame):
    cameras, points = metric_geometry()
    pose = np.linalg.inv(cameras[0].world_to_camera)
    pose[:3, :3] = np.diag([1, -1, -1])
    cameras[0].world_to_camera = np.linalg.inv(pose)
    sfm = tmp_path / "sfm"
    sfm.mkdir()
    (sfm / "pockettrack_report.json").write_text(json.dumps({"status": "passed"}))
    (sfm / "manifest.json").write_text(json.dumps({"coordinate_frame": coordinate_frame}))
    frame = estimate_scene_frame(tmp_path, cameras, points, {})
    assert frame["metres_per_unit"] == pytest.approx(0.75)
    assert transform(pose[:3, 3], frame["floor_from_world"])[2] == pytest.approx(1.5)


@pytest.mark.parametrize("value", ["0.2", "0", "1"])
def test_fractional_overlap_config(tmp_path, value):
    path = tmp_path / "config.toml"
    path.write_text(f"[scene]\nid='test'\n[training.blocks]\noverlap={value}\n")
    assert load_config(path)["training"]["blocks"]["overlap"] == float(value)


@pytest.mark.parametrize("value", ["-0.1", "1.1", "true", "nan"])
def test_invalid_overlap_config(tmp_path, value):
    path = tmp_path / "config.toml"
    path.write_text(f"[scene]\nid='test'\n[training.blocks]\noverlap={value}\n")
    with pytest.raises(ValueError, match=r"training\.blocks\.overlap"):
        load_config(path)
