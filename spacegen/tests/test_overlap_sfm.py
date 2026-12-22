import importlib.util
from pathlib import Path

import pytest

script = Path(__file__).parents[1] / "scripts" / "overlap_sfm.py"
spec = importlib.util.spec_from_file_location("overlap_sfm", script)
overlap_sfm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlap_sfm)
chunk_ranges = overlap_sfm.chunk_ranges


def test_chunk_ranges_cover_frames_with_expected_overlap():
    ranges = chunk_ranges(11, overlap=2)

    assert ranges == [(0, 6), (4, 11)]
    assert ranges[0][1] - ranges[1][0] == 2


@pytest.mark.parametrize("count", [0, 1, 2])
def test_chunk_ranges_reject_too_few_frames(count):
    with pytest.raises(ValueError, match="at least three"):
        chunk_ranges(count)


@pytest.mark.parametrize("overlap", [0, 10, 11])
def test_chunk_ranges_reject_invalid_overlap(overlap):
    with pytest.raises(ValueError, match="overlap"):
        chunk_ranges(10, overlap=overlap)
