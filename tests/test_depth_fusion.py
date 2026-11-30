"""CPU checks of real depth alignment, selection and invalid handling."""

import numpy as np
import pytest

from src.depth.fusion import apply_fit, fit_inverse_depth, fuse_depth


def test_robust_affine_alignment_and_invalid_inverse():
    prediction = np.linspace(0.1, 2, 300)
    target = 0.4 * prediction + 0.2
    target[::10] *= 10
    fit = fit_inverse_depth(prediction, target)
    assert fit["a"] == pytest.approx(0.4, abs=1e-6)
    assert fit["b"] == pytest.approx(0.2, abs=1e-6)
    result = apply_fit(np.array([np.nan, 0, 1, 3]), {"a": 1, "b": -2})
    assert np.isnan(result[:3]).all()
    assert result[3] == 1


def test_degenerate_and_negative_alignment_rejected():
    with pytest.raises(ValueError, match="support"):
        fit_inverse_depth(np.ones(100), np.ones(100))
    with pytest.raises(ValueError, match="positive"):
        fit_inverse_depth(np.arange(1, 101), np.arange(100, 0, -1))


def test_selection_excludes_reflective_raw_and_da2():
    disparity = np.linspace(0.2, 1, 400).reshape(20, 20).astype(np.float32)
    raw = 1 / (0.3 * disparity + 0.1)
    mask = np.zeros_like(raw, bool)
    mask[8:12, 8:12] = True
    raw[mask] = 10000  # must never affect alignment or be retained
    raw[0, 0], raw[0, 1], raw[0, 2] = np.nan, 0, np.inf
    mono = np.full_like(raw, 9)
    selected, fit = fuse_depth(raw, mono, disparity, mask)
    assert fit["a"] == pytest.approx(0.3, abs=1e-6)
    assert np.allclose(selected["depth"][mask], (1 / (0.3 * disparity + 0.1))[mask])
    assert selected["fallback_mask"][0, :3].all()
    assert (selected["depth"][0, :3] == 9).all()
    assert not selected["stereo_mask"][mask].any()
    assert not selected["fallback_mask"][mask].any()
    assert selected["depth"].dtype == np.float32


def test_supported_reflective_fill_uses_only_raw_exterior():
    raw = np.full((20, 20), 4, np.float32)
    mask = np.zeros_like(raw, bool)
    mask[8:12, 8:12] = True
    raw[mask] = 1000
    selected, fit = fuse_depth(raw, np.full_like(raw, 30), np.ones_like(raw), mask)
    assert "failure" in fit  # constant disparity cannot support affine alignment
    assert (selected["source"][mask] == 4).all()
    assert np.allclose(selected["depth"][mask], 4)


def test_unsupported_reflective_holes_remain_invalid():
    raw = np.full((20, 20), np.nan, np.float32)
    mask = np.zeros_like(raw, bool)
    mask[8:12, 8:12] = True
    selected, _ = fuse_depth(raw, np.ones_like(raw), np.ones_like(raw), mask)
    assert np.isnan(selected["depth"][mask]).all()
    assert (selected["confidence"][mask] == 0).all()
    assert not selected["fallback_mask"][mask].any()
    assert selected["fallback_mask"][~mask].all()


def test_local_fill_rejects_discontinuous_exterior_depth():
    raw = np.full((20, 20), 2, np.float32)
    raw[:, 10:] = 10
    mask = np.zeros_like(raw, bool)
    mask[8:12, 8:12] = True
    selected, _ = fuse_depth(raw, np.ones_like(raw), np.ones_like(raw), mask)
    assert np.isnan(selected["depth"][mask]).all()
    assert not selected["fallback_mask"][mask].any()


def test_mismatched_grids_fail():
    with pytest.raises(ValueError, match="grids"):
        fuse_depth(np.ones((4, 4)), np.ones((3, 4)), np.ones((4, 4)), np.zeros((4, 4), bool))
