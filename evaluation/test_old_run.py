"""Checks on the real R1 run and its saved depth comparison."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from evaluate import metrics, read_prediction, read_reference, valid

pytestmark = pytest.mark.real_artifacts


def test_real_run_split_and_saved_score():
    if not os.environ.get("EVAL_OUT") or not os.environ.get("EVAL_DATA"):
        pytest.skip("set EVAL_OUT and EVAL_DATA to real R1 evaluation artifacts and capture")
    out = Path(os.environ["EVAL_OUT"]) / "old_pipeline"
    data = Path(os.environ["EVAL_DATA"])
    if not (out / "depth_comparison.json").is_file() or not (data / "test.txt").is_file():
        pytest.skip("real R1 evaluation artifacts or capture unavailable")
    provenance = json.loads((out / "provenance.json").read_text())
    report = json.loads((out / "depth_comparison.json").read_text())
    test = set((data / "test.txt").read_text().split())
    train = {Path(p).stem for p in provenance["train"]}
    held_out = {Path(p).stem for p in provenance["test"]}
    assert len(train) == 269 and len(held_out) == 27
    assert not train & test and held_out <= test
    assert len(report["per_frame"]) == report["frames"] == 27
    row = report["per_frame"][0]
    ref = read_reference(data / "reference_depth" / (row["frame"] + ".png"))
    prediction = read_prediction(out / "predictions/r1_splat" / (row["frame"] + ".npy"), ref.shape)
    prediction *= report["scale_m_per_unit"]
    actual = metrics(prediction, ref, valid(prediction) & valid(ref))
    saved = row["arms"]["r1_splat"]["full_valid"]
    assert actual["count"] == saved["count"]
    assert np.isclose(actual["mean_abs_rel"], saved["mean_abs_rel"], rtol=1e-6)
