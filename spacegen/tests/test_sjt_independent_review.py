import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sjt_independent_review import block_checks, review


def test_rates_use_capture_time_even_across_missing_frames():
    names = ["a", "b", "c", "d"]
    times = np.array([0.0, 0.25, 0.5, 2.0])
    track = {
        names[i]: (
            np.array([2 * t, 0, 0]),
            Rotation.from_euler("z", 30 * t, degrees=True).as_matrix(),
        )
        for i, t in enumerate(times)
        if i != 1
    }

    result, (_, _, _, speed, angular_rate, _, _) = block_checks(names, times, track)

    assert result["coverage"] == 0.75
    assert result["missing"] == ["b"]
    assert speed == pytest.approx([2, 2])
    assert angular_rate == pytest.approx([30, 30])
    assert result["flagged_pairs"] == []


def test_missing_sfm_report_does_not_create_outputs(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"sfm/report\.json"):
        review(tmp_path)
    assert not (tmp_path / "independent_review").exists()
