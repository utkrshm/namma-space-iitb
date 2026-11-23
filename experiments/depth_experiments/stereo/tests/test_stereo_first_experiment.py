"""Checks on a real cached scene; no model or pipeline is replaced."""

import importlib.util
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from spacegen.depth import observed_points
from spacegen.depth_fusion import FusionSettings, fused_prior
from spacegen.sfm import load_solution

SCRIPT = Path(__file__).resolve().parents[1] / "stereo_first_experiment.py"
spec = importlib.util.spec_from_file_location("stereo_first_experiment", SCRIPT)
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


@pytest.mark.skipif(os.environ.get('DEPTH_EXPERIMENT_REAL_ARTIFACTS') != '1', reason='Real-artifact opt-in required')
def test_real_scene_fit_and_explicit_metric_exclusion(monkeypatch):
    run = experiment.ROOT / "vyas_room_r2"
    if not (run / 'sfm').is_dir() or not (run / 'frames').is_dir():
        pytest.skip("real scene is not available")
    solution = load_solution(run / "sfm", run / "frames")
    image = solution.image_paths[10]
    mono = np.load(run / "depth" / f"{image.stem}.npy").astype(np.float32)
    points = [j for j, views in enumerate(solution.point_views) if 10 in views]
    pixel, z = observed_points(solution.cameras[10], solution.points[points], mono.shape[::-1])
    fit, held = experiment.fit_guide(mono, pixel, z, 10)
    assert fit and len(held) > 0
    old_load, old_read = np.load, Path.read_text
    try:
        experiment.forbid_metric_loads()
        with pytest.raises(RuntimeError, match="forbidden"):
            np.load(run / "depth/metric" / f"{image.stem}.npy")
        with pytest.raises(RuntimeError, match="forbidden"):
            (run / "depth/metric/scale.json").read_text()
        with pytest.raises(RuntimeError, match="forbidden"):
            fused_prior(run / "depth", image.stem, fit=fit)
        for backend, folder in (("mvs", "mvs"), ("mvsanywhere", "mvsa")):
            fused = fused_prior(
                run / "depth",
                image.stem,
                image,
                fit=fit,
                scale_entry={},
                settings=FusionSettings(stereo=backend, metric_weight=0),
            )
            assert fused is not None and fused.stereo == backend and (fused.depth > 0).any()
            raw = np.load(run / "depth" / folder / f"{image.stem}.npy").astype(np.float32)
            output = experiment.shared_guide_detail(
                raw, fused.normals_source_depth, np.zeros_like(raw)
            )
            assert np.allclose(output[raw > 0], raw[raw > 0], rtol=1e-5)
            monkeypatch.setitem(sys.modules, "stereo_first_experiment", experiment)
            expanded_spec = importlib.util.spec_from_file_location(
                "stereo_first_expanded", SCRIPT.with_name("stereo_first_expanded.py")
            )
            expanded = importlib.util.module_from_spec(expanded_spec)
            expanded_spec.loader.exec_module(expanded)
            rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, raw.shape[::-1], interpolation=cv2.INTER_AREA)
            blank = experiment.textureless_map(rgb, 0.05)
            regions = expanded.masks(
                {"raw": raw, "mono_first": fused.depth, "stereo_first": output}, blank
            )
            assert np.all(regions["all_methods"] <= regions["fused_pair"])
            assert np.array_equal(
                regions["fused_textureless"], regions["fused_pair"] & (blank > 0.8)
            )
    finally:
        np.load, Path.read_text = old_load, old_read
