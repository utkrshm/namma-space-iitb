"""Integration checks against the actual six-frame experiment artifacts."""

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path("/home/utkarsh/r2-wt/openings")
EXPERIMENT = ROOT / "experiments/mirror-seg-n-depth/silica"
OUT = ROOT / "outputs/openings/silica/seq1/known-pose-mvsa-six"


@pytest.mark.skipif(not (OUT / "report.json").is_file(), reason="experiment artifacts unavailable")
def test_real_artifacts_and_recompute_fits():
    spec = importlib.util.spec_from_file_location("alignment", EXPERIMENT / "alignment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    selection = json.loads((OUT / "selection.json").read_text())
    report = json.loads((OUT / "report.json").read_text())
    job = np.load(OUT / "job.npz", allow_pickle=False)
    assert len(selection["frames"]) == len(report["frames"]) == 6
    assert selection["max_supplied_pose_matrix_error"] < 1e-5
    for row, result in zip(selection["frames"], report["frames"]):
        stem = row["id"]
        assert stem == result["id"]
        assert len(row["sources"]) >= 2
        assert all(
            0.03 <= s["baseline_m"] <= 1 and s["view_angle_deg"] <= 30 for s in row["sources"]
        )
        assert all(Path(job["paths"][s["index"]]).is_file() for s in row["sources"])
        depth = np.load(OUT / "mvsa" / f"{stem}.npy")
        assert depth.shape == (250, 250)
        assert np.isfinite(depth).all() and (depth > 0).sum() == result["mvsa_valid_pixels"]
        wp = module.resize_valid(depth.astype(np.float32), (500, 500), cv2.INTER_LINEAR)
        disp = np.load(ROOT / "outputs/openings/silica/seq1/glass/depth_np" / f"{stem}.npy")
        seg = cv2.imread(
            str(ROOT / "outputs/openings/silica/seq1/glass/segmentation" / f"{stem}.png"), 0
        )
        disp = cv2.resize(disp, (500, 500), interpolation=cv2.INTER_NEAREST)
        glass = cv2.resize(seg, (500, 500), interpolation=cv2.INTER_NEAREST) > 0
        aligned, stats = module.fit(disp, wp, glass)
        saved = np.load(OUT / "aligned" / f"{stem}.npy")
        np.testing.assert_allclose(aligned.astype(np.float32), saved, equal_nan=True)
        assert stats == result["fit"]
        assert (OUT / "maps" / f"{stem}.png").is_file()
