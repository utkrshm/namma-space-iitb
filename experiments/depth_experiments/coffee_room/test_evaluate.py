import json

import cv2
import numpy as np
import pytest
from evaluate import (
    evaluate,
    fit_scale,
    metrics,
    native_normal_metrics,
    normal_metrics,
    resize_depth,
)


def test_metrics_and_normals():
    ref = np.ones((5, 5), np.float32) * 2
    pred = ref * 1.5
    result = metrics(pred, ref, np.ones_like(ref, dtype=bool))
    assert result["mean_abs_rel"] == pytest.approx(0.5)
    assert result["rmse_m"] == pytest.approx(1)
    assert result["delta_1_25"] == 0
    n = normal_metrics(pred, ref, np.ones_like(ref, dtype=bool), (4, 4, 2, 2))
    assert n["count"] == 9
    assert n["mean_deg"] == pytest.approx(0, abs=0.03)


def test_resize_keeps_sparse_invalid():
    p = np.array([[2, 0], [0, 3]], np.float32)
    result = resize_depth(p, (4, 4))
    assert set(np.unique(result)) == {0, 2, 3}
    with pytest.raises(ValueError):
        resize_depth(p, (4, 10))


def test_train_only_calibration_and_masks(tmp_path):
    capture = tmp_path / "capture"
    refs, images = capture / "reference_depth", capture / "images"
    a, b = tmp_path / "predictions" / "dense", tmp_path / "predictions" / "mvs"
    for directory in (refs, images, a, b):
        directory.mkdir(parents=True)
    (capture / "test.txt").write_text("frame_00002\nframe_00003\nframe_00004\n")
    (capture / "transformations_colmap.json").write_text(
        json.dumps({"w": 4, "h": 4, "fl_x": 4, "fl_y": 4, "cx": 1.5, "cy": 1.5})
    )
    for frame in ("frame_00001", "frame_00002", "frame_00003"):
        cv2.imwrite(str(refs / f"{frame}.png"), np.full((4, 4), 2000, np.uint16))
        cv2.imwrite(str(images / f"{frame}.jpg"), np.full((4, 4, 3), 100, np.uint8))
    np.save(a / "frame_00001.npy", np.ones((4, 4), np.float32))
    np.save(a / "frame_00002.npy", np.full((4, 4), 10, np.float32))
    np.save(a / "frame_00003.npy", np.ones((4, 4), np.float32))
    sparse = np.zeros((4, 4), np.float32)
    sparse[:2, :] = 2
    np.save(b / "frame_00002.npy", sparse)
    for kind in ("confidence", "normals", "intervention"):
        (a / kind).mkdir()
    np.save(a / "confidence/frame_00002.npy", np.full((4, 4), 0.75))
    n = np.zeros((4, 4, 3), np.float32)
    n[..., 2] = 1
    np.save(a / "normals/frame_00002.npy", n)
    intervention = np.zeros((4, 4), np.uint8)
    intervention[2:] = 1
    np.save(a / "intervention/frame_00002.npy", intervention)
    (b / "manifest.json").write_text(json.dumps({"units": "m"}))
    fit = fit_scale(a, refs, {"frame_00002", "frame_00003", "frame_00004"})
    assert fit["scale_m_per_unit"] == 2
    assert fit["train_frame_ids"] == ["frame_00001"]
    config = {
        "policy": "shared",
        "provenance": "test scale",
        "train_frame_ids": [],
        "scale_m_per_unit": 2,
        "arm_scene_units_per_unit": {"dense": 1, "mvs": 1},
    }
    report = evaluate(
        capture, a.parent, tmp_path / "out", {}, "mvs", visual_count=1, calibration=config
    )
    assert (tmp_path / "out/frame_00002.png").is_file()
    assert report["reference_missing"] == ["frame_00004"]
    assert report["arms"]["mvs"]["calibration"]["scale_m_per_unit"] == 2
    f2 = report["frames"]["frame_00002"]
    assert f2["common_pixels"] == 8
    assert f2["arms"]["dense"]["aligned"]["full_valid"]["count"] == 16
    assert f2["arms"]["dense"]["aligned"]["support_limited"]["count"] == 8
    assert f2["arms"]["dense"]["aligned"]["mvs_gap"]["count"] == 8
    assert f2["arms"]["dense"]["aligned"]["intervention"]["count"] == 8
    assert f2["arms"]["dense"]["aligned"]["full_valid"]["normal_source"] == "sidecar"
    assert f2["arms"]["dense"]["confidence"]["mean"] == pytest.approx(0.75)
    assert f2["dense_common_pixels"] == 16
    assert report["paired_comparisons"]["dense vs mvs"]["common_all"]["frames"] == 1
    assert f2["arms"]["mvs"]["absolute"]["common_all"]["rmse_m"] == 0
    f3 = report["frames"]["frame_00003"]
    assert f3["common_pixels"] == 0
    assert not f3["support_known"]
    assert "support_limited" not in f3["arms"]["dense"]["aligned"]
    assert report["arms"]["mvs"]["missing_predictions"] == ["frame_00003"]
    assert report["arms"]["mvs"]["overall_reference_coverage"] == pytest.approx(0.25)

    independent = {
        "policy": "independent_train",
        "provenance": "training reference",
        "train_frame_ids": ["frame_00001"],
    }
    with pytest.raises(ValueError, match="No usable training calibration for mvs"):
        evaluate(
            capture, a.parent, tmp_path / "independent", calibration=independent, visual_count=0
        )
    np.save(b / "frame_00001.npy", np.full((4, 4), 4, np.float32))
    report = evaluate(
        capture, a.parent, tmp_path / "independent", calibration=independent, visual_count=0
    )
    assert report["arms"]["dense"]["calibration"]["scale_m_per_unit"] == 2
    assert report["arms"]["mvs"]["calibration"]["scale_m_per_unit"] == 0.5
    assert report["arms"]["mvs"]["calibration"]["train_frame_ids"] == ["frame_00001"]


def test_supplied_scale_does_not_claim_metric(tmp_path):
    capture = tmp_path / "capture"
    (capture / "reference_depth").mkdir(parents=True)
    (capture / "images").mkdir()
    arm = tmp_path / "predictions" / "method"
    arm.mkdir(parents=True)
    (capture / "test.txt").write_text("frame_00001\n")
    (capture / "transformations_colmap.json").write_text(
        json.dumps({"w": 4, "h": 4, "fl_x": 4, "fl_y": 4, "cx": 1.5, "cy": 1.5})
    )
    cv2.imwrite(str(capture / "reference_depth/frame_00001.png"), np.full((4, 4), 2000, np.uint16))
    np.save(arm / "frame_00001.npy", np.ones((4, 4), np.float32))
    config = {
        "policy": "shared",
        "provenance": "external",
        "train_frame_ids": [],
        "scale_m_per_unit": 2,
        "arm_scene_units_per_unit": {"method": 1},
    }
    report = evaluate(capture, arm.parent, tmp_path / "out", visual_count=0, calibration=config)
    item = report["frames"]["frame_00001"]["arms"]["method"]
    assert item["aligned"]["full_valid"]["rmse_m"] == 0
    assert "absolute" not in item
    absolute = {"policy": "absolute", "provenance": "manifest", "train_frame_ids": []}
    with pytest.raises(ValueError, match="documented metric units"):
        evaluate(capture, arm.parent, tmp_path / "absolute", calibration=absolute, visual_count=0)
    (arm / "manifest.json").write_text(json.dumps({"units": "mm"}))
    report = evaluate(
        capture, arm.parent, tmp_path / "absolute", calibration=absolute, visual_count=0
    )
    assert report["arms"]["method"]["calibration"]["scale_m_per_unit"] == 0.001


def test_slanted_plane_native_normals_and_noninteger_resize():
    camera = {"w": 13, "h": 11, "fl_x": 12, "fl_y": 12, "cx": 6, "cy": 5}

    def plane(shape):
        h, w = shape
        y, x = np.indices(shape)
        x = (x + 0.5) * 13 / w - 0.5
        y = (y + 0.5) * 11 / h - 0.5
        return (2 / (1 + 0.15 * (x - 6) / 12 + 0.1 * (y - 5) / 12)).astype(np.float32)

    pred, ref = plane((7, 8)), plane((11, 13))
    result = native_normal_metrics(pred, ref, np.ones_like(ref, bool), camera)
    assert result["count"] > 20
    assert result["mean_deg"] < 0.03
    sample = np.arange(56, dtype=np.float32).reshape(7, 8) + 1
    resized = resize_depth(sample, (11, 13))
    for y, x in [(0, 0), (3, 4), (9, 11)]:
        assert resized[y, x] == sample[int((y + 0.5) * 7 / 11), int((x + 0.5) * 8 / 13)]


def test_invalid_and_occlusion_do_not_make_normals():
    camera = {"w": 9, "h": 9, "fl_x": 9, "fl_y": 9, "cx": 4, "cy": 4}
    ref = np.ones((9, 9), np.float32)
    pred = ref.copy()
    pred[:, 4:] = 4
    pred[2, 2] = 0
    result = native_normal_metrics(pred, ref, np.ones_like(ref, bool), camera)
    assert result["mean_deg"] < 0.03
    assert result["count"] < 49


def test_native_normal_support_respects_native_neighbours():
    camera = {"w": 20, "h": 20, "fl_x": 20, "fl_y": 20, "cx": 9.5, "cy": 9.5}
    pred = np.ones((5, 5), np.float32)
    ref = np.ones((20, 20), np.float32)
    mask = np.zeros_like(ref, dtype=bool)
    mask[8:12, 8:12] = True
    # A reference-grid interior exists, but no complete native stencil does.
    assert native_normal_metrics(pred, ref, mask, camera)["count"] == 0


def test_sidecar_normals_do_not_require_predicted_depth_stencil():
    camera = {"w": 9, "h": 9, "fl_x": 9, "fl_y": 9, "cx": 4, "cy": 4}
    pred = np.zeros((9, 9), np.float32)
    pred[4, 4] = 2
    ref = np.ones((9, 9), np.float32)
    sidecar = np.zeros((9, 9, 3), np.float32)
    sidecar[4, 4, 2] = 1
    result = native_normal_metrics(pred, ref, np.ones_like(ref, bool), camera, sidecar)
    assert result["count"] == 1
    assert result["mean_deg"] == pytest.approx(0, abs=0.03)


def test_sloped_normals_invariant_to_depth_units():
    camera = {"w": 13, "h": 11, "fl_x": 12, "fl_y": 12, "cx": 6, "cy": 5}
    y, x = np.indices((11, 13))
    plane = (2 / (1 + 0.15 * (x - 6) / 12 + 0.1 * (y - 5) / 12)).astype(np.float32)
    mask = np.ones_like(plane, dtype=bool)
    results = [native_normal_metrics(plane * s, plane, mask, camera) for s in (1, 1e-9, 1e9)]
    assert all(r["count"] == results[0]["count"] for r in results)
    assert all(r["mean_deg"] < 0.03 for r in results)


def test_explicit_policy_rejects_held_out_and_missing(tmp_path):
    capture = tmp_path / "capture"
    capture.mkdir()
    (capture / "test.txt").write_text("frame_00001\n")
    with pytest.raises(ValueError, match="Explicit calibration"):
        evaluate(capture, tmp_path, tmp_path / "out")
    with pytest.raises(ValueError, match="disjoint"):
        evaluate(
            capture,
            tmp_path,
            tmp_path / "out",
            calibration={
                "policy": "independent_train",
                "provenance": "reference",
                "train_frame_ids": ["frame_00001"],
            },
        )
