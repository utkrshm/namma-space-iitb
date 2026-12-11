"""Verify real temporal output and held-out scoring/calibration contracts."""

import json

import numpy as np
import pytest
from apple_depth_pro2_video import BASE, DATA, OUT, STILL, grid, image_paths, training_scale
from evaluate import metrics, read_reference


def test_sequence_and_actual_inference_outputs():
    meta = json.loads((OUT / "inference.json").read_text())
    paths = image_paths()
    assert len(paths) == 391
    assert meta["frames"] == [p.stem for p in paths]
    assert meta["window"] == 16 and meta["mode"] == "unbuffered"
    assert len(set(meta["focal_px"])) == 1
    assert len(list((OUT / "depth_grid").glob("*.npy"))) == 391
    for path in (OUT / "heldout_native").glob("*.npz"):
        with np.load(path) as output:
            np.testing.assert_array_equal(
                grid(output["depth_m"]), np.load(OUT / "depth_grid" / f"{path.stem}.npy")
            )


def test_calibration_and_frozen_scoring():
    results = json.loads((OUT / "scores.json").read_text())
    manifest = json.loads((BASE / "da3_comparison/manifest.json").read_text())
    test_ids = set((DATA / "test.txt").read_text().split())
    train_ids = results["calibration"]["train_frame_ids"]
    assert len(train_ids) == 269 and not set(train_ids) & test_ids
    assert training_scale(train_ids, test_ids)["scale"] == pytest.approx(
        results["calibration"]["scale"]
    )
    with pytest.raises(ValueError):
        training_scale([next(iter(test_ids))], test_ids)
    assert set(results["frames"]) == set(manifest["test"])
    assert len(list((OUT / "heldout_native").glob("*.npz"))) == 27
    for stem in manifest["test"]:
        with np.load(OUT / f"{stem}_mask.npz") as mask, np.load(STILL / f"{stem}_masks.npz") as old:
            np.testing.assert_array_equal(mask["common"], old["common"])
            pred = np.load(OUT / "depth_grid" / f"{stem}.npy")
            ref = grid(read_reference(DATA / "reference_depth" / f"{stem}.png"))
            got = metrics(pred, ref, mask["common"])
        assert got["mean_abs_rel"] == pytest.approx(
            results["frames"][stem]["arms"]["apple_video_absolute"]["mean_abs_rel"]
        )
