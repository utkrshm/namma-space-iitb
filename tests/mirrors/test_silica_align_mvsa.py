import importlib.util
from pathlib import Path

import numpy as np

PATH = Path(__file__).resolve().parents[2] / "experiments/mirror-seg-n-depth/silica/alignment.py"
spec = importlib.util.spec_from_file_location("alignment", PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_fit_excludes_glass_and_invalid_and_recovers_affine():
    disparity = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, np.nan]])
    depth = 1 / (2 * disparity + 0.2)
    depth[0, 2] = 99
    glass = np.array([[False, False, True], [False, False, False]])
    aligned, stats = module.fit(disparity, depth, glass)
    assert stats["support"] == 4
    assert np.isclose(stats["scale"], 2)
    assert np.isclose(stats["shift"], 0.2)
    assert np.isclose(aligned[0, 2], 1 / 0.8)
    assert np.isnan(aligned[1, 2])


def test_degenerate_and_nonpositive_aligned_disparity():
    result, stats = module.fit(np.ones((2, 2)), np.ones((2, 2)), np.zeros((2, 2), bool))
    assert result is None and "failure" in stats
    disp = np.array([[0.1, 0.2, 0.9]])
    result, stats = module.fit(disp, np.array([[1.0, 2.0, 1.0]]), np.array([[False, False, True]]))
    assert np.isnan(result[0, 2]) and stats["aligned_nonpositive_pixels"] == 1
