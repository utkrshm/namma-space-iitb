import numpy as np

from src.camera_contracts import Camera
from src.training.partition import balanced_split, block_members, visibility_owner


def test_balanced_split_assigns_every_view_to_spatial_groups():
    centres = np.column_stack((np.arange(10, dtype=float), np.zeros((10, 2))))

    labels = balanced_split(centres, 3)

    assert set(labels) == {0, 1, 2}
    assert sorted(np.bincount(labels).tolist()) == [3, 3, 4]


def test_balanced_split_rejects_impossible_group_count():
    try:
        balanced_split(np.zeros((2, 3)), 3)
    except ValueError as error:
        assert "between one" in str(error)
    else:
        raise AssertionError("more groups than camera centres must fail")


def test_block_overlap_and_seed_indices_are_point_to_camera_tracks():
    tracks = [np.array([0, 1]), np.array([0]), np.array([2]), np.array([2, 3])]
    blocks = block_members(tracks, np.array([0, 0, 1, 1]), 0.5)
    assert blocks == [([0, 1], [0, 1]), ([2, 3], [2, 3])]


def test_block_overlap_admits_shared_camera_and_its_seed_points():
    tracks = [np.array([0, 1]), np.array([0, 2]), np.array([2]), np.array([2, 3])]
    blocks = block_members(tracks, np.array([0, 0, 1, 1]), 0.5)
    assert blocks == [([0, 1], [0, 1]), ([2, 3, 0], [0, 1, 2, 3])]


def test_visibility_merge_rejects_occluded_votes(tmp_path):
    # Camera 0 is closer to the queried point, but sees a foreground surface.
    pose0, pose1 = np.eye(4), np.eye(4)
    pose1[2, 3] = 1
    k = np.array([[5, 0, 2], [0, 5, 2], [0, 0, 1]])
    cameras = [Camera("a.png", 5, 5, k, pose0), Camera("b.png", 5, 5, k, pose1)]
    points = np.array([[0, 0, 2.0]])
    labels = np.array([0, 1])
    assert visibility_owner(cameras, labels, points).tolist() == [0]
    selected = tmp_path / "selected"
    selected.mkdir()
    np.savez(
        selected / "a.npz",
        depth=np.ones((5, 5), np.float32),
        confidence=np.ones((5, 5), np.float32),
    )
    np.savez(
        selected / "b.npz",
        depth=np.full((5, 5), 3.0, np.float32),
        confidence=np.ones((5, 5), np.float32),
    )
    assert visibility_owner(
        cameras, labels, points, tmp_path, [camera.name for camera in cameras]
    ).tolist() == [1]
