import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).parents[1] / "scripts" / "mvsanywhere_infer.py"
SPEC = importlib.util.spec_from_file_location("mvsanywhere_infer", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
INFER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INFER)


def test_depth_for_storage_zeros_invalid_and_float16_overflow():
    limit = float(np.finfo(np.float16).max)
    values = np.array([[2.0, limit, limit + 1], [0.0, -1.0, np.nan], [np.inf, -np.inf, 4.0]])

    saved, invalid_count, out_of_range_count = INFER.depth_for_storage(values, 1.0)

    assert saved.dtype == np.float16
    np.testing.assert_array_equal(
        saved,
        np.array([[2.0, limit, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 4.0]], dtype=np.float16),
    )
    assert invalid_count == 5
    assert out_of_range_count == 1


def test_depth_for_storage_applies_unit_conversion_before_range_check():
    limit = float(np.finfo(np.float16).max)
    values = np.array([limit * 2, limit * 4, 0.0])

    saved, invalid_count, out_of_range_count = INFER.depth_for_storage(values, 2.0)

    np.testing.assert_array_equal(saved, np.array([limit, 0.0, 0.0], dtype=np.float16))
    assert invalid_count == 1
    assert out_of_range_count == 1
