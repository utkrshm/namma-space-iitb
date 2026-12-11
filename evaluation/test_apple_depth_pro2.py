"""Checks for the actual cached predictions and fixed smoothing/scoring contract."""

import json

import numpy as np
import pytest
from apple_depth_pro2 import BASE, DATA, OUT, PREV, grid, smooth
from evaluate import metrics, read_reference, valid


def test_bilateral_preserves_constant_and_rejects_invalid():
    z = np.full((20, 20), 2.0, dtype=np.float32)
    np.testing.assert_allclose(smooth(z), z, atol=1e-6)
    z[1, 1] = np.nan
    with pytest.raises(ValueError):
        smooth(z)


def test_real_cached_results_match_reference_and_previous_mask():
    scores = json.loads((OUT / "scores.json").read_text())
    manifest = json.loads((BASE / "da3_comparison/manifest.json").read_text())
    assert set(scores["frames"]) == set(manifest["test"])
    for stem in manifest["test"]:
        ref = grid(read_reference(DATA / "reference_depth" / f"{stem}.png"))
        with (
            np.load(OUT / f"{stem}.npz") as pred,
            np.load(OUT / f"{stem}_masks.npz") as mask,
            np.load(PREV / f"{stem}_masks.npz") as old,
        ):
            raw = grid(pred["depth_m"])
            assert pred["depth_m"].shape == (994, 738)
            assert float(pred["focal_px"]) > 0
            common = mask["common"]
            np.testing.assert_array_equal(mask["prior_common"], old["common"])
            np.testing.assert_array_equal(common, old["common"] & valid(raw) & valid(smooth(raw)))
            observed = metrics(raw, ref, common)
            assert observed["count"] == scores["frames"][stem]["common_pixels"]
            assert observed["mean_abs_rel"] == pytest.approx(
                scores["frames"][stem]["arms"]["apple_raw"]["mean_abs_rel"]
            )
