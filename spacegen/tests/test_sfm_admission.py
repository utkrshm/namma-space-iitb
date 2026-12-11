"""Admission rules for registered SfM image poses."""

import json
from types import SimpleNamespace

import numpy as np
import pycolmap

from spacegen.sfm import solve
from spacegen.sfm.solve import _trusted_anchor_links, pose_admission


def make_model(count, error=0.0, concentrated=False, has_pose=True):
    points = []
    point3d = {}
    for index in range(count):
        x = 40 if concentrated else 30 + (index % 4) * 80
        y = 40 if concentrated else 30 + (index // 4 % 4) * 60
        point_id = index + 1
        points.append(SimpleNamespace(xy=np.array([x, y]), has_point3D=lambda: True,
                                      point3D_id=point_id))
        point3d[point_id] = SimpleNamespace(xyz=np.array([x, y, 1.0]))
    def project_point(xyz):
        return xyz[:2] + np.array([error, 0.0])
    image = SimpleNamespace(
        has_pose=has_pose, points2D=points, camera_id=1, name="frame.jpg",
        image_id=1, projection_center=lambda: np.zeros(3), project_point=project_point,
    )
    model = SimpleNamespace(points3D=point3d, cameras={1: SimpleNamespace(width=320, height=240)},
                            images={1: image})
    return model, image


def test_strong_support_requires_good_reprojection_and_spread():
    model, image = make_model(30)
    result = pose_admission(model, image, [])
    assert result["accepted"]
    assert result["reason"] == "strong_independent_support"

    model, image = make_model(30, concentrated=True)
    assert pose_admission(model, image, [])["status"] == "uncertain"

    model, image = make_model(30, error=5)
    result = pose_admission(model, image, [])
    assert result["status"] == "reject"
    assert result["reason"] == "per_camera_reprojection_error"


def test_sparse_pose_without_healthy_anchor_links_is_uncertain():
    model, image = make_model(8)
    result = pose_admission(model, image, [])
    assert not result["accepted"]
    assert result["reason"] == "insufficient_healthy_track_links"

    model, image = make_model(30, error=5)
    result = pose_admission(model, image, [])
    assert result["status"] == "reject"
    assert result["reason"] == "per_camera_reprojection_error"

    model, image = make_model(30)
    image.project_point = lambda xyz: np.array([np.nan, np.nan])
    result = pose_admission(model, image, [])
    assert result["status"] == "uncertain"
    assert result["reason"] == "invalid_projection_evidence"


def test_pycolmap_track_link_requires_anchor_observation_to_be_an_inlier():
    track = pycolmap.Track()
    track.add_element(11, 0)
    track.add_element(12, 0)
    point = SimpleNamespace(track=track)

    links = _trusted_anchor_links(
        42,
        point,
        {11, 12},
        {
            11: {"inlier_point_ids": [42]},
            12: {"inlier_point_ids": [99]},  # Track exists, but this camera rejected it.
        },
    )
    assert links == {11}

    model, image = make_model(5)
    assert pose_admission(model, image, [])["status"] == "uncertain"

    model, image = make_model(0, has_pose=False)
    result = pose_admission(model, image, [])
    assert result == {"status": "no_pose", "accepted": False, "reason": "pose_missing"}


def test_all_registered_keeps_sparse_but_excludes_isolated_video_pose(tmp_path, monkeypatch):
    reconstruction = pycolmap.Reconstruction()
    camera = pycolmap.Camera.create_from_model_id(
        1, pycolmap.CameraModelId.PINHOLE, 100, 640, 480
    )
    reconstruction.add_camera_with_trivial_rig(camera)
    image_records = [
        (1, "thirty.jpg", 30, 2),
        (2, "zero.jpg", 0, 0),
        (3, "twenty_nine.jpg", 29, 1),
        (4, "one.jpg", 1, 3),
    ]
    for image_id, name, point_count, _frame_index in image_records:
        frame = pycolmap.Frame(frame_id=image_id, rig_id=1)
        frame.add_data_id(pycolmap.data_t(
            pycolmap.sensor_t(pycolmap.SensorType.CAMERA, 1), image_id
        ))
        frame.rig_from_world = pycolmap.Rigid3d()
        reconstruction.add_frame(frame)
        image = pycolmap.Image(name=name, camera_id=1, image_id=image_id, frame_id=image_id)
        reconstruction.add_image(image)
        reconstruction.images[image_id].points2D = pycolmap.Point2DList(
            [pycolmap.Point2D() for _ in range(point_count)]
        )
        for point_index in range(point_count):
            track = pycolmap.Track()
            track.add_element(image_id, point_index)
            reconstruction.add_point3D(
                np.array([float(point_index), 0.0, 2.0]), track
            )
    # Keep real pycolmap reconstruction/image behavior; only redirect disk loading.
    monkeypatch.setattr(pycolmap, "Reconstruction", lambda _path: reconstruction)
    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    records = [
        {"name": name, "index": index, "position": index, "timestamp_s": float(index)}
        for index, (_, name, _, _) in enumerate(
            sorted(image_records, key=lambda item: item[3])
        )
    ]
    (frame_dir / "frames.json").write_text(json.dumps({"frames": records}))
    sfm_dir = tmp_path / "sfm"
    (sfm_dir / "undistorted" / "images").mkdir(parents=True)

    monkeypatch.setattr(solve, "continuity", lambda *_: {"isolated": ["zero.jpg"]})
    all_registered = solve.load_solution(
        sfm_dir, frame_dir, admission_policy="all_registered"
    )
    assert [camera.name for camera in all_registered.cameras] == [
        "twenty_nine.jpg", "thirty.jpg", "one.jpg"
    ]
    assert all_registered.frames == [record for record in records if record["name"] != "zero.jpg"]
    assert [camera.world_to_camera.shape for camera in all_registered.cameras] == [(4, 4)] * 3

    legacy = solve.load_solution(sfm_dir, frame_dir, admission_policy="legacy")
    assert [camera.name for camera in legacy.cameras] == ["thirty.jpg"]

    # The same registered poses are not subject to trajectory isolation for still images.
    still_records = [{**record, "timestamp_s": None} for record in records]
    (frame_dir / "frames.json").write_text(json.dumps({"frames": still_records}))
    still = solve.load_solution(sfm_dir, frame_dir, admission_policy="all_registered")
    assert len(still.cameras) == len(image_records)
