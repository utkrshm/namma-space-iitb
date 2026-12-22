import numpy as np
import pytest

from spacegen.sfm.revisits import (
    colmap_to_aliked,
    rank_cross_clip,
    rank_within_clip,
    sequence_votes,
)


def test_colmap_coordinates_preserve_row_indices_and_ignore_extra_columns():
    points = np.array([[8.5, 12.5, 3, 4], [0.5, 0.5, 1, 2]], dtype=np.float32)
    np.testing.assert_array_equal(colmap_to_aliked(points), [[8, 12], [0, 0]])


def test_within_clip_gap_is_inclusive_before_subsampling():
    rows = rank_within_clip(
        np.ones((4, 2)), np.array([0, 0, 0, 1]), np.array([0, 16, 112, 320]), minimum_gap=112
    )
    assert [(a, b) for a, b, _ in rows] == [(0, 2)]
    with pytest.raises(ValueError, match="minimum_gap"):
        rank_within_clip(np.ones((2, 3)), np.zeros(2), np.arange(2), minimum_gap=0)


def test_cross_clip_ranking_excludes_same_clip_and_self():
    descriptors = np.array([[1, 0], [0.99, 0.01], [0.8, 0.6]], dtype=float)
    rows = rank_cross_clip(descriptors, np.array([0, 0, 1]), top_k=2)
    assert rows
    assert all(a != b and np.array([0, 0, 1])[a] != np.array([0, 0, 1])[b] for a, b, _ in rows)
    assert set(rows[0][:2]) == {1, 2} or set(rows[0][:2]) == {0, 2}


def test_sequence_votes_keep_reverse_traversal_together():
    votes = sequence_votes([(1, 9, 0.9), (2, 8, 0.8), (3, 7, 0.7)])
    assert len(votes) == 1
    assert votes[0]["votes"] == 3
    assert votes[0]["direction"] == "reverse"


def test_invalid_inputs_fail_clearly():
    with pytest.raises(ValueError):
        rank_cross_clip(np.ones((2, 3)), np.array([0]))
    with pytest.raises(ValueError):
        sequence_votes([], radius=-1)
