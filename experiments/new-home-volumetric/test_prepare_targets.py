"""Synthetic CPU tests for New Home preparation helpers; no model/GPU execution."""

import importlib.util
import hashlib
import json

import cv2
import numpy as np
import pytest


MODULE_PATH = __file__.replace("test_prepare_targets.py", "prepare_targets.py")
spec = importlib.util.spec_from_file_location("prepare_targets", MODULE_PATH)
prepare_targets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_targets)


def test_rgb_copy_preserves_colored_pixels_and_aspect_ratio(tmp_path):
    rgb = np.zeros((3, 5, 3), dtype=np.uint8)
    rgb[:] = (220, 30, 10)
    rgb[1, 2] = (7, 90, 240)
    path = tmp_path / "frame.png"
    assert cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    loaded = prepare_targets.original_rgb(path, 10)

    np.testing.assert_array_equal(loaded, rgb)
    resized = prepare_targets.original_rgb(path, 3)
    assert resized.shape == (2, 3, 3)
    assert np.all(resized[..., 0] != resized[..., 1])


def test_rgb_copy_rejects_missing_image(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_targets.original_rgb(tmp_path / "absent.png", 512)


def test_prediction_provenance_requires_exact_run_input_and_output(tmp_path):
    run = tmp_path / "run"
    predictions = tmp_path / "predictions"
    input_dir = run / "sfm/undistorted/images"
    input_dir.mkdir(parents=True)
    predictions.mkdir()
    with pytest.raises(FileNotFoundError, match="refusing predictions"):
        prepare_targets.prediction_provenance(predictions, run)

    invocation = {"command": ["python", "infer", "--input_dir", str(input_dir),
                               "--output_dir", str(predictions)]}
    invocation_path = predictions / "invocation.json"
    invocation_path.write_text(json.dumps(invocation))
    assert prepare_targets.prediction_provenance(predictions, run)["kind"] == "official_silica_invocation"

    invocation["command"][invocation["command"].index("--input_dir") + 1] = str(tmp_path / "other-run")
    invocation_path.write_text(json.dumps(invocation))
    with pytest.raises(ValueError, match="does not match this run"):
        prepare_targets.prediction_provenance(predictions, run)


def test_camera_hash_matches_trainer_canonical_serialization():
    class CameraRecord:
        def to_dict(self):
            # Deliberately unsorted to verify canonical key ordering.
            return {"intrinsics": [420.0, 421.0, 12.0, 8.0], "name": "frame_007",
                    "camera_to_world": [[1.0, 0.0], [0.0, 1.0]]}

    camera = CameraRecord()
    expected = hashlib.sha256(json.dumps(camera.to_dict(), sort_keys=True,
                                         separators=(",", ":"), allow_nan=False)
                              .encode("utf-8")).hexdigest()
    assert prepare_targets.camera_sha256(camera) == expected

    class InvalidCamera:
        def to_dict(self):
            return {"invalid": float("nan")}

    with pytest.raises(ValueError):
        prepare_targets.camera_sha256(InvalidCamera())

def test_existing_target_helpers_keep_raw_mvsa_when_alignment_missing():
    helper = prepare_targets.reference_helpers()
    disparity = np.tile(np.linspace(1, 2, 8, dtype=np.float32), (8, 1))
    raw = np.tile(np.linspace(4, 2, 8, dtype=np.float32), (8, 1))
    mask = np.zeros((8, 8), dtype=bool)

    def wp2(_depth_dir, _stem, image=None, fit=None):
        assert fit is None
        return type("Prior", (), {"depth": raw, "confidence": raw / 4,
                                  "stereo_mask": raw > 0, "fallback_mask": raw < 0,
                                  "fallback_activated": False})()

    selected, wp2_depth, _, stereo, _, fit, report = helper.frame_depth_targets(
        disparity, mask, raw, wp2, None, "f", fit=None, min_support=4)
    np.testing.assert_array_equal(selected, raw)
    np.testing.assert_array_equal(wp2_depth, raw)
    assert stereo.all()
    assert "failure" not in fit
    assert report["available"]


def test_invalid_reflective_predictions_are_quarantined():
    helper = prepare_targets.reference_helpers()
    disparity = np.tile(np.linspace(1, 2, 8, dtype=np.float32), (8, 1))
    raw = np.tile(np.linspace(4, 2, 8, dtype=np.float32), (8, 1))
    mask = np.zeros((8, 8), dtype=bool)
    mask[0, :] = True
    disparity[0, :] = np.nan

    def no_prior(*_args, **_kwargs):
        return None

    selected, *_ = helper.frame_depth_targets(disparity, mask, raw, no_prior,
                                               None, "f", min_support=4)
    assert np.isnan(selected[0]).all()
    assert np.isnan(selected).all()


def test_depth_fit_rejects_insufficient_support():
    helper = prepare_targets.reference_helpers()
    values = np.ones((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="insufficient/degenerate"):
        helper.fit_disparity(values, values, np.zeros_like(values, dtype=bool), min_support=5)
