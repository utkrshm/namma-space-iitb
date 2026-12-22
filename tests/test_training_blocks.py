from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.camera_contracts import Camera
from src.training.partition import (
    _automatic_block_count,
    _check_joint_memory,
    balanced_split,
    block_members,
    train_in_blocks,
    visibility_owner,
)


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


def test_overlap_is_bounded_and_deterministic_even_with_all_shared_views():
    labels = np.repeat(np.arange(3), 400)
    tracks = [np.arange(1200)]
    blocks = block_members(tracks, labels, 0.2, 500)
    assert all(len(views) == 500 for views, _ in blocks)
    assert all(
        set(np.flatnonzero(labels == i)).issubset(views) for i, (views, _) in enumerate(blocks)
    )
    assert blocks[0][0][-100:] == list(range(400, 500))
    assert blocks == block_members(tracks, labels, 0.2, 500)


@pytest.mark.parametrize(("views", "expected_count"), [(501, 2), (1000, 3), (1500, 4)])
def test_automatic_blocks_reserve_capacity_for_actual_shared_views(views, expected_count):
    centres = np.column_stack((np.arange(views, dtype=float), np.zeros((views, 2))))
    count = _automatic_block_count(views, 500)
    labels = balanced_split(centres, count)
    tracks = [np.arange(views)]
    blocks = block_members(tracks, labels, max_images=500)

    assert count == expected_count
    assert set().union(*(set(members) for members, _ in blocks)) == set(range(views))
    assert all(len(members) <= 500 for members, _ in blocks)
    assert all(
        len(members) > np.count_nonzero(labels == i) for i, (members, _) in enumerate(blocks)
    )
    assert blocks == block_members(tracks, labels, max_images=500)


@pytest.mark.parametrize(
    ("views", "max_images", "expected"),
    [
        (1, 500, 1),
        (450, 500, 1),
        (499, 500, 1),
        (500, 500, 1),
        (501, 500, 2),
        (100, 100, 1),
        (101, 100, 2),
        (2, 1, 2),
    ],
)
def test_automatic_block_count_boundary(views, max_images, expected):
    assert _automatic_block_count(views, max_images) == expected


@pytest.mark.parametrize("views", [500, 1000, 1500])
def test_automatic_blocks_do_not_add_views_without_shared_points(views):
    centres = np.column_stack((np.arange(views, dtype=float), np.zeros((views, 2))))
    labels = balanced_split(centres, _automatic_block_count(views, 500))
    tracks = [np.array([index]) for index in range(views)]
    blocks = block_members(tracks, labels, overlap=0, max_images=500)

    assert [members for members, _ in blocks] == [
        np.flatnonzero(labels == label).tolist() for label in range(labels.max() + 1)
    ]
    assert sum(len(members) for members, _ in blocks) == views


def test_block_rejects_too_many_owned_views():
    with pytest.raises(ValueError, match="block count is too small"):
        block_members([], np.zeros(501, dtype=int), max_images=500)


def test_fixed_count_never_constructs_strategy(monkeypatch):
    import gsplat.strategy

    from src.training.train import _make_strategy

    def forbidden(*args, **kwargs):
        raise AssertionError("fixed-count refinement must not instantiate MCMC")

    monkeypatch.setattr(gsplat.strategy, "MCMCStrategy", forbidden)
    assert _make_strategy({"mcmc_relocation": True}, 100, 1, 10, True) is None


def test_joint_memory_guard_uses_actual_model_and_preserves_saved_merge(tmp_path, monkeypatch):
    from src.training.model import save_ply
    from src.training.train import _initial_model

    model = _initial_model(np.array([[0, 0, 2]], np.float32), np.ones((1, 3)), 1, 0, "cpu")
    camera = SimpleNamespace(width=32, height=32)
    merged = tmp_path / "merged.ply"
    save_ply(merged, model)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (512 * 1024**2, 1024**3))

    with pytest.raises(RuntimeError, match="no Gaussians were removed") as error:
        _check_joint_memory(model, [camera], {"resolution": 1}, merged)
    assert str(merged) in str(error.value)
    assert "resume" in str(error.value)
    assert merged.is_file() and model.count == 1

    # A huge configured cap alone does not reject a small actual model.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1024**3, 1024**3))
    _check_joint_memory(model, [camera], {"gaussian_count": 99_000_000}, merged)


@pytest.mark.parametrize(
    ("blocks", "joint", "message"),
    [
        ({"max_images": 501}, {}, "max_images"),
        ({"max_images": 1, "count": 1}, {}, "block count is too small"),
        ({"gaussian_count": 1_500_001}, {}, "blocks.gaussian_count"),
        ({"gaussian_count": 2}, {"gaussian_count": 3}, "joint.gaussian_count"),
    ],
)
def test_block_configuration_rejected_before_training(tmp_path, blocks, joint, message):
    camera = SimpleNamespace(centre=np.zeros(3))
    solution = SimpleNamespace(cameras=[camera, camera], point_views=[])
    with pytest.raises(ValueError, match=message):
        train_in_blocks(solution, tmp_path, {"blocks": blocks, "joint": joint}, None)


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
