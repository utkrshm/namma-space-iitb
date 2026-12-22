import numpy as np
import pytest

from spacegen.sfm.dense_revisits import anchors, geometry, neighborhoods, remap, sustained
from spacegen.sfm.revisit_landmarks import check_group


def test_remap_centres_permutation_collision_and_unmatched():
    db = np.array([[4.5, 5.5], [1.5, 1.5], [1, 1]])
    xy = np.array([[1, 1], [4.3, 5], [4, 5], [10, 10]])
    assert remap(xy, db).tolist() == [1, -1, 0, -1]


def test_boundary_search_recovers_pairs_missing_from_coarse_and_clips_grid():
    names = [list("abcdefghij")] * 3
    descriptors = [np.eye(10), np.eye(10)[::-1], np.eye(10)]
    seeds = list(anchors(names, descriptors, [], {"pairs": []}))
    assert {(a, b) for a, b, *_ in seeds} == {(0, 1), (0, 2), (1, 2)}
    grid = neighborhoods(seeds, names, [-2, 0, 2])
    assert all(0 <= i < 10 and 0 <= j < 10 for a, b, i, j in grid)
    assert any(i >= 8 and j < 2 for a, b, i, j in grid)
    assert any(i < 2 and j >= 8 for a, b, i, j in grid)


@pytest.mark.parametrize("planar", [False, True])
def test_geometry_rejects_plane_and_removes_missing_db_rows(planar):
    rng = np.random.default_rng(111)
    a = rng.uniform(100, 700, (100, 2)).astype(np.float32)
    b = a.copy()
    b[:, 0] -= 50 if planar else rng.uniform(15, 90, len(a))
    matches = np.column_stack([np.arange(len(a))] * 2)
    matches[0, 0] = -1
    result = geometry(matches, a, b, [800, 800])
    assert result["accepted"] is not planar
    assert all(i > 0 for i, j in result["matches"])


def test_fixed_sim3_requires_distinct_intermediate_pair_in_both_clips():
    pairs, rows = [], []
    for i in range(3):
        pairs.append(dict(sample_index_a=4 * i, sample_index_b=20 - 5 * i))
        src = np.stack([np.eye(3, 4)] * 2)
        src[:, 0, 3] = [i, i + 0.1]
        dst = src.copy()
        dst[:, :, 3] = src[:, :, 3] * 3 + 2
        rows.append(
            dict(
                index=i,
                image_a=i,
                image_b=i,
                poses_a=src,
                poses_b=dst,
                bilateral=True,
                a_in_b={"inliers": 20},
                b_in_a={"inliers": 30},
            )
        )
    group = dict(pair_ids=[0, 1, 2], tests=check_group(rows), blocks=["a", "b"])
    assert sustained(group, pairs, rows)["pair_ids"] == [0, 1, 2]
    pairs[2]["sample_index_b"] = 16
    pairs[1]["sample_index_b"] = 18
    assert sustained(group, pairs, rows) is None
    assert sustained(group, pairs, rows, min_span=2)["pair_ids"] == [0, 1, 2]
    pairs[2]["sample_index_b"] = 10
    pairs[1]["sample_index_b"] = 20
    assert sustained(group, pairs, rows) is None
    pairs[1]["sample_index_b"] = 15
    rows[1]["poses_b"][0, 1, 3] += 2
    assert sustained(group, pairs, rows) is None
