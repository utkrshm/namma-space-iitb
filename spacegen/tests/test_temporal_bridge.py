import numpy as np
import pytest

from spacegen.sfm.temporal_bridge import alignment, window


def test_window_preserves_source_indices_and_checks_neighbors():
    records = [{"index": 11 * i} for i in range(10)]
    assert window(records, 44, 55, 3) == records[1:9]
    with pytest.raises(ValueError, match="insufficient"):
        window(records, 11, 22, 3)
    with pytest.raises(ValueError, match="consecutive"):
        window(records, 44, 66, 3)


def test_alignment_detects_discontinuity_in_held_out_pose():
    ids = list(range(9))
    local = {i: np.eye(3, 4) for i in ids}
    original = {i: np.eye(3, 4) for i in ids}
    for i in ids:
        local[i][0, 3] = i
        original[i][0, 3] = 3 * i + 2

    assert alignment(ids, local, original)["robust"]
    original[0][0, 3] += 10
    result = alignment(ids, local, original)
    assert 0 in result["held_out"]
    assert result["fit"]["scale"] == pytest.approx(3)
    assert not result["robust"]
    assert not alignment(ids[:3], local, original)["robust"]
