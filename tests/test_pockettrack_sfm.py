import json
import logging

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.camera_config import SfmConfig
from src.contracts import StageContext
from src.sfm import _manifest, run
from src.sfm.features import extract_features
from src.sfm.mapping import build_database, supplied_intrinsics
from src.sfm.pockettrack import (
    Options,
    _filter_support,
    _require_coverage,
    _require_track_support,
    _triangulate,
    parse_pose,
    run_pockettrack,
    verify_poses,
)
from src.sfm.solve import solve_cameras


def test_pose_rotation_and_image_rotation():
    q = Rotation.from_euler("y", 90, degrees=True).as_quat()
    frame = {"pockettrack": {"pose": [1, 2, 3, *q], "tracking": 1}}
    centre, rotation = parse_pose(frame, 90)
    expected = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) @ np.diag([1, -1, -1])
    expected = expected @ Rotation.from_quat(q).as_matrix().T
    np.testing.assert_allclose(centre, [1, 2, 3])
    np.testing.assert_allclose(rotation, expected, atol=1e-12)
    assert parse_pose({"pockettrack": {"pose": [0] * 7}}) is None
    assert parse_pose({"pockettrack": {"pose": [0, 0, 0, 0, 0, 0, 1], "tracking": 0}}) is None
    parsed = parse_pose({"translation": [1, 2, 3], "quaternion_xyzw": q, "tracking": 2})
    np.testing.assert_allclose(parsed[0], [1, 2, 3])


def test_similarity_with_rotation_and_outliers():
    rng = np.random.default_rng(12)
    visual = rng.normal(size=(40, 3))
    alignment = Rotation.from_euler("xyz", [20, -30, 15], degrees=True).as_matrix()
    vr = Rotation.random(40, random_state=rng).as_matrix()
    target = 2.3 * visual @ alignment.T + [1, 2, 3]
    rotations = vr @ alignment.T
    target[1] += 2
    scale, actual, translation, metrics = verify_poses(visual, vr, target, rotations)
    assert scale == pytest.approx(2.3)
    np.testing.assert_allclose(actual, alignment, atol=1e-10)
    np.testing.assert_allclose(translation, [1, 2, 3], atol=1e-10)
    assert metrics["heldout_inlier_fraction"] == 1
    with pytest.raises(ValueError, match="agreement failed"):
        verify_poses(visual, vr, target, np.broadcast_to(np.eye(3), (40, 3, 3)))
    with pytest.raises(ValueError, match="disagree"):
        verify_poses(visual, vr, rng.normal(size=(40, 3)), rotations)


def test_fixed_pose_triangulation_and_reprojection():
    k = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    point = np.array([0.2, 0.3, 4.0])
    observations = []
    for centre in (np.zeros(3), np.array([1.0, 0, 0]), np.array([0.0, 1, 0])):
        rotation = Rotation.from_euler("y", 5, degrees=True).as_matrix()
        p = k @ rotation @ (point - centre)
        observations.append((p[:2] / p[2], k, rotation, centre))
    np.testing.assert_allclose(_triangulate(observations, 0.01), point, atol=1e-10)
    xy, k, rotation, centre = observations[-1]
    observations[-1] = (xy + 100, k, rotation, centre)
    assert _triangulate(observations, 2) is None


def test_missing_pycolmap_fails_closed(tmp_path):
    pytest.importorskip("cv2")
    import importlib.util

    if importlib.util.find_spec("pycolmap") is not None:
        pytest.skip("only checks the missing dependency path")
    output = tmp_path / "sfm"
    (output / "undistorted" / "sparse").mkdir(parents=True)
    (output / "manifest.json").write_text("{}")
    with pytest.raises(ModuleNotFoundError):
        run_pockettrack(tmp_path, output, None)
    assert not (output / "undistorted").exists()
    assert not (output / "manifest.json").exists()
    assert json.loads((output / "pockettrack_report.json").read_text())["status"] == "failed"


def test_fixed_pose_solver_requires_explicit_database_and_preserves_existing_model(tmp_path):
    ingest = tmp_path / "ingest"
    ingest.mkdir()
    (ingest / "frames.json").write_text('{"frames": []}')
    output = tmp_path / "sfm"
    existing = output / "undistorted"
    existing.mkdir(parents=True)
    marker = existing / "keep.txt"
    marker.write_text("existing run")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        run_pockettrack(ingest, output, SfmConfig(), matching_database=tmp_path / "db")

    assert marker.read_text() == "existing run"


def test_fixed_pose_solver_rejects_too_few_frames_before_matching(tmp_path):
    ingest = tmp_path / "ingest"
    ingest.mkdir()
    (ingest / "frames.json").write_text('{"frames": []}')

    with pytest.raises(ValueError, match="at least two frames"):
        run_pockettrack(ingest, tmp_path / "sfm", SfmConfig())


def test_real_colmap_model_triangulation(tmp_path):
    pycolmap = pytest.importorskip("pycolmap")
    (tmp_path / "cameras.txt").write_text("1 PINHOLE 640 480 500 500 320 240\n")
    (tmp_path / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 a.jpg\n320 240 1\n2 1 0 0 0 -1 0 0 1 b.jpg\n195 240 1\n"
    )
    (tmp_path / "points3D.txt").write_text("1 0 0 4 100 150 200 0 1 0 2 0\n")
    model = pycolmap.Reconstruction(tmp_path)
    point = model.points3D[1]
    observations = []
    for element in point.track.elements:
        image = model.images[element.image_id]
        transform = image.cam_from_world().matrix()
        observations.append(
            (
                image.points2D[element.point2D_idx].xy,
                model.cameras[image.camera_id].calibration_matrix(),
                transform[:, :3],
                image.projection_center(),
            )
        )
    np.testing.assert_allclose(_triangulate(observations, 1), point.xyz, atol=1e-10)


def test_supplied_intrinsics_and_zoom():
    frame = {
        "name": "portrait.jpg",
        "width": 200,
        "height": 400,
        "intrinsics": {"fx": 310, "fy": 315, "cx": 90, "cy": 195},
        "zoom": 1,
    }
    assert supplied_intrinsics(frame) == (310, 315, 90.5, 195.5)
    frame["zoom"] = 1.1
    with pytest.raises(ValueError, match="unsupported PocketTrack zoom"):
        supplied_intrinsics(frame)
    del frame["zoom"]
    with pytest.raises(ValueError, match="invalid intrinsics or zoom"):
        supplied_intrinsics(frame)


def test_real_colmap_per_frame_calibration(tmp_path):
    pycolmap = pytest.importorskip("pycolmap")
    import cv2

    images = tmp_path / "images"
    images.mkdir()
    frames = []
    for i in range(3):
        name = f"{i}.png"
        assert cv2.imwrite(str(images / name), np.full((120, 80, 3), 128, dtype=np.uint8))
        frames.append(
            {
                "name": name,
                "width": 80,
                "height": 120,
                "zoom": 1,
                "intrinsics": {"fx": 100 + i, "fy": 110 + i, "cx": 39, "cy": 60},
            }
        )
    features = [{"keypoints": np.empty((0, 2), dtype=np.float32)} for _ in frames]
    db = build_database(tmp_path / "db", images, frames, features, {}, SfmConfig(), True)
    with pycolmap.Database.open(db) as database:
        cameras = {c.camera_id: c for c in database.read_all_cameras()}
        for image in database.read_all_images():
            frame = next(f for f in frames if f["name"] == image.name)
            camera = cameras[image.camera_id]
            assert camera.model.name == "PINHOLE"
            np.testing.assert_allclose(camera.params, supplied_intrinsics(frame))


def test_real_enhanced_feature_image_preserved(tmp_path):
    pytest.importorskip("lightglue")
    import cv2
    import torch

    torch.set_num_threads(1)
    original = tmp_path / "images"
    enhanced = tmp_path / "features_images"
    cache = tmp_path / "cache"
    original.mkdir()
    enhanced.mkdir()
    rng = np.random.default_rng(123)
    rgb = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    assert cv2.imwrite(str(original / "one.jpg"), rgb)
    assert cv2.imwrite(str(enhanced / "one.jpg"), cv2.bitwise_not(rgb))
    before = (enhanced / "one.jpg").read_bytes()
    config = SfmConfig(feature_long_side=128, max_keypoints=128)
    extract_features(original, ["one.jpg"], cache, config, "cpu", {"one.jpg": enhanced / "one.jpg"})
    extract_features(original, ["one.jpg"], tmp_path / "original_cache", config, "cpu")
    assert (enhanced / "one.jpg").read_bytes() == before
    with (
        np.load(cache / "one.npz") as features,
        np.load(tmp_path / "original_cache" / "one.npz") as raw_features,
    ):
        assert features["keypoints"].shape[1] == 2
        assert not np.array_equal(features["keypoints"], raw_features["keypoints"])


def test_pose_coverage_rejects_missing_selected_frames():
    usable = [
        (
            {"name": f"{i}.jpg", "position": i, "timestamp_s": i * 0.5},
            (np.array([float(i), 0, 0]), np.eye(3)),
        )
        for i in range(12)
    ]
    report = {}
    with pytest.raises(ValueError, match="below configured minimum"):
        _require_coverage(usable, [f"{i}.jpg" for i in range(9)], 0.9, report)
    assert report["coverage"]["accepted"] == 9
    assert report["coverage"]["longest_missing_run_frames"] == 3
    assert report["coverage"]["missing_nearest_accepted_max_m"] == 3
    _require_coverage(usable, [f"{i}.jpg" for i in range(12) if i != 5], 0.9, report)
    assert report["coverage"]["max_time_between_accepted_s"] == 1.0
    assert report["coverage"]["missing_names"] == ["5.jpg"]


def test_reprojection_support_rejects_tiny_survivor_and_concentration():
    options = Options()
    info = {1: ("one.jpg", 100, 100)}
    diverse = [(np.array([10 + 30 * (i % 3), 10 + 30 * (i // 3 % 3)]), i) for i in range(40)]
    report = {"counts": {"retriangulated_tracks": 40}}
    with pytest.raises(ValueError, match="reprojection retained 40/1000"):
        _require_track_support(1000, {1: diverse}, info, options, report)
    assert report["track_support"]["retained_fraction"] == pytest.approx(0.04)
    with pytest.raises(ValueError, match="insufficient distributed"):
        _require_track_support(
            40, {1: diverse[:20]}, info, options, {"counts": {"retriangulated_tracks": 40}}
        )
    concentrated = [(np.array([10.0, 10.0]), i) for i in range(40)]
    with pytest.raises(ValueError, match="insufficient distributed"):
        _require_track_support(
            40, {1: concentrated}, info, options, {"counts": {"retriangulated_tracks": 40}}
        )
    _require_track_support(
        40, {1: diverse}, info, options, {"counts": {"retriangulated_tracks": 40}}
    )


def test_direct_visual_solve_clears_stale_pockettrack_provenance(tmp_path):
    output = tmp_path / "sfm"
    output.mkdir()
    (output / "pockettrack_report.json").write_text('{"status":"passed"}')
    with pytest.raises(FileNotFoundError):
        solve_cameras(tmp_path / "missing_ingest", output, SfmConfig(), device="cpu")
    assert not (output / "pockettrack_report.json").exists()


def test_normal_dispatch_clears_stale_pockettrack_report(tmp_path):
    ingest = tmp_path / "ingest"
    output = tmp_path / "sfm"
    ingest.mkdir()
    output.mkdir()
    (ingest / "frames.json").write_text('{"kind":"video","frames":[]}')
    (output / "pockettrack_report.json").write_text('{"status":"passed"}')
    context = StageContext(
        {"sfm": {}, "runtime": {"device": "cpu"}}, tmp_path, tmp_path, logging.getLogger(__name__)
    )
    with pytest.raises(ValueError, match="at least three"):
        run(context)
    assert not (output / "pockettrack_report.json").exists()


def test_pockettrack_dispatch_preserves_existing_run_report(tmp_path):
    ingest = tmp_path / "ingest"
    output = tmp_path / "sfm"
    (ingest / "images").mkdir(parents=True)
    (ingest / "frames.json").write_text('{"kind":"pockettrack","frames":[]}')
    (output / "undistorted").mkdir(parents=True)
    report_path = output / "pockettrack_report.json"
    report_path.write_text('{"status":"passed"}')
    context = StageContext(
        {"sfm": {}, "runtime": {"device": "cpu"}},
        tmp_path,
        tmp_path,
        logging.getLogger(__name__),
    )

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        run(context)

    assert json.loads(report_path.read_text())["status"] == "passed"


def test_only_pockettrack_success_manifest_has_metric_frame():
    report = {"frames": 48, "largest_model": {"registered": 46}}
    assert _manifest(report, True)["coordinate_frame"] == "pockettrack_floor_anchor_meters"
    assert "coordinate_frame" not in _manifest(report, False)


@pytest.mark.parametrize("weak_count", [1, 2])
def test_filter_real_colmap_tracks_and_enforce_coverage(tmp_path, weak_count):
    pycolmap = pytest.importorskip("pycolmap")
    (tmp_path / "cameras.txt").write_text("1 PINHOLE 100 100 100 100 50 50\n")
    image_observations = [[] for _ in range(4)]
    point_lines = []
    centres = [np.array([0.15 * i, 0, 0]) for i in range(4)]
    for point_id, (x, y) in enumerate(
        ((x, y) for y in np.linspace(-1, 1, 8) for x in np.linspace(-1, 1, 8)), 1
    ):
        point = np.array([x, y, 3.0])
        track = []
        for i, centre in enumerate(centres):
            if i >= 4 - weak_count and point_id > 4:
                continue
            camera = point - centre
            xy = 100 * camera[:2] / camera[2] + 50
            observation_index = len(image_observations[i])
            image_observations[i].append(f"{xy[0]} {xy[1]} {point_id}")
            track.extend((i + 1, observation_index))
        point_lines.append(f"{point_id} {x} {y} 3 128 128 128 0 {' '.join(map(str, track))}\n")
    (tmp_path / "points3D.txt").write_text("".join(point_lines))
    image_lines = []
    for i, centre in enumerate(centres):
        image_lines.append(f"{i + 1} 1 0 0 0 {-centre[0]} 0 0 1 {i}.jpg\n")
        image_lines.append(" ".join(image_observations[i]) + "\n")
    (tmp_path / "images.txt").write_text("".join(image_lines))
    model = pycolmap.Reconstruction(tmp_path)
    pairs = [(model.images[i + 1], (centre, np.eye(3))) for i, centre in enumerate(centres)]
    usable = [
        ({"name": f"{i}.jpg", "position": i, "timestamp_s": float(i)}, pose)
        for i, (_, pose) in enumerate(pairs)
    ]
    if weak_count == 1:
        report = {"counts": {}}
        retained, points, image_points = _filter_support(
            model, pairs, usable, 0.75, Options(), report
        )
        assert [im.name for im, _ in retained] == ["0.jpg", "1.jpg", "2.jpg"]
        assert len(points) == 64
        assert all(len(p) >= 32 for p in image_points.values())
        assert set(image_points) == {1, 2, 3}
        assert report["coverage"]["accepted_fraction"] == 0.75
        assert list(report["support_filter"][0]["removed"]) == ["3.jpg"]
        assert report["support_filter"][-1]["removed"] == {}
    with pytest.raises(ValueError, match="below configured minimum"):
        _filter_support(model, pairs, usable, 0.9, Options(), {"counts": {}})
