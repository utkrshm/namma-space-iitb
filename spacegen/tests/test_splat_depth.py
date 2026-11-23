import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from spacegen.config import PipelineConfig, SplatConfig
from spacegen.contracts import Camera
from spacegen.depth import tilted_inverse_depth
from spacegen.depth_fusion import independent_splat_depth, splat_depth_prior, textureless_map
from spacegen.partition import surface_maps
from spacegen.sfm import Solution
from spacegen.splat.init import depth_seeds
from spacegen.splat.train import Priors, fusion_settings, prior_weights, train_splat
from spacegen.splat_stage import build_splat
from spacegen.transients import find_transients


def test_raw_and_fallback_and_training(tmp_path, capsys):
    (tmp_path / "mvsa").mkdir()
    mono = np.full((24, 32), 0.5, np.float32)
    raw = np.full_like(mono, 2.125)
    raw[5, 5], raw[6, 6], raw[7, 7] = 0, np.nan, -1
    np.save(tmp_path / "frame.npy", mono)
    np.save(tmp_path / "mvsa/frame.npy", raw)
    (tmp_path / "alignment.json").write_text(json.dumps({"frame": {"a": 1, "b": 0}}))
    result = splat_depth_prior(tmp_path, "frame")
    valid = np.isfinite(raw) & (raw > 0)
    assert np.array_equal(result.depth[valid].view(np.uint32), raw[valid].view(np.uint32))
    candidate, _ = independent_splat_depth(raw, mono, np.ones_like(mono))
    np.testing.assert_array_equal(result.depth[~valid], candidate[~valid])
    assert result.report() == {
        "fallback_activated": True,
        "raw_pixels": 765,
        "filled_pixels": 3,
        "unresolved_pixels": 0,
    }
    priors = Priors(tmp_path, [tmp_path / "frame.png"], fusion=fusion_settings(SplatConfig()))
    prior = priors.get(0, "cpu")
    np.testing.assert_array_equal(prior.metric.numpy(), 1 / result.depth)
    assert priors.diagnostics[0] == {**result.report(), "grid": [24, 32]}
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("sparse", [False, True])
def test_fallback_matches_retained_independent_experiment(tmp_path, sparse):
    experiment_dir = Path(__file__).resolve().parents[2] / "experiments/depth_experiments/stereo"
    sys.path.insert(0, str(experiment_dir))
    try:
        experiment = importlib.import_module("stereo_primary_independent")
    finally:
        sys.path.pop(0)
    assert Path(experiment.__file__).resolve() == experiment_dir / "stereo_primary_independent.py"

    height, width = 96, 144
    y, x = np.mgrid[:height, :width]
    mono = (0.4 + 0.002 * x + 0.001 * y + 0.02 * np.sin(x / 7)).astype(np.float32)
    raw = (1 / (0.7 * mono + 0.08)).astype(np.float32)
    raw[:, width // 2 :] *= 1.6  # physical jump, not a smooth surface
    if sparse:
        raw[:, :] = 0
        raw[10:20, 10:20] = 2
    else:
        raw[20:35, 25:42] = 0
        raw[40:60, 70:90] = np.nan
        raw[75:80, 100:110] = -1
    raw[5, 5] = 0
    mono[5, 5] = 0  # no usable guide at this hole
    rgb = np.full((height, width, 3), 120, np.uint8)
    rgb[:, width // 2 :, :] = np.where((x[:, width // 2 :] % 4 < 2)[..., None], 30, 220)
    fit = {"a": 0.8, "b": 0.1, "tilt": {"a": 0.8, "b": 0.1, "c": 0.03, "d": -0.02}}
    guide = tilted_inverse_depth(mono, fit).astype(np.float32)
    guide[mono <= 0] = 0
    blank = textureless_map(rgb, 0.05)
    reference, _, support, _ = experiment.independent_depth(raw, guide, blank)
    assert blank.min() < 0.1 and blank.max() > 0.9
    if sparse:
        assert (support < 0.01).any() and (support > 0.01).any()

    (tmp_path / "mvsa").mkdir()
    np.save(tmp_path / "mvsa/frame.npy", raw)
    np.save(tmp_path / "frame.npy", mono)
    result = splat_depth_prior(tmp_path, "frame", rgb, fit=fit)
    valid = np.isfinite(raw) & (raw > 0)
    expected = ~valid & (guide > 0) & np.isfinite(reference) & (reference > 0)
    np.testing.assert_array_equal(result.fallback_mask, expected)
    np.testing.assert_array_equal(result.depth[expected], reference[expected])
    np.testing.assert_array_equal(result.depth[valid].view(np.uint32), raw[valid].view(np.uint32))
    assert result.depth[5, 5] == 0


def test_null_tilt_and_fresh_diagnostics(tmp_path, capsys):
    (tmp_path / "mvsa").mkdir()
    np.save(tmp_path / "a.npy", np.full((8, 8), 0.5, np.float32))
    (tmp_path / "alignment.json").write_text(json.dumps({"a": {"a": 1, "b": 0, "tilt": None}}))
    paths = [tmp_path / "a.jpg", tmp_path / "absent.jpg"]
    priors = Priors(tmp_path, paths, fusion="splat")
    assert priors.get(0, "cpu").metric.mean() == 0.5
    assert priors.get(1, "cpu") is None
    output = tmp_path / "depth_diagnostics.json"
    records = priors.write_diagnostics(output, [0, 1])
    assert json.loads(output.read_text())["frames"] == records
    assert records["a"]["filled_pixels"] == 64
    assert records["absent"] == {
        "fallback_activated": True,
        "raw_pixels": 0,
        "filled_pixels": 0,
        "unresolved_pixels": None,
        "grid": None,
    }
    np.save(tmp_path / "mvsa/a.npy", np.ones((8, 8), np.float32))
    records = priors.write_diagnostics(output, [0])
    assert not records["a"]["fallback_activated"]
    assert set(json.loads(output.read_text())["frames"]) == {"a"}
    assert torch.all(priors.get(0, "cpu").metric == 1)
    assert capsys.readouterr() == ("", "")


def _solution(tmp_path, names):
    cameras, paths = [], []
    for name in names:
        camera = Camera(name, 16, 16, np.array([[10, 0, 8], [0, 10, 8], [0, 0, 1]]), np.eye(4))
        path = tmp_path / f"{name}.png"
        cv2.imwrite(str(path), np.full((16, 16, 3), 100, np.uint8))
        cameras.append(camera)
        paths.append(path)
    return Solution(
        cameras,
        paths,
        np.empty((0, 3)),
        np.empty((0, 3)),
        [],
        [{"index": i} for i in range(len(names))],
    )


@pytest.mark.parametrize(
    "config",
    [
        SplatConfig(depth_fusion=False),
        SplatConfig(stereo_source="mvs"),
        SplatConfig(planar_prior=True),
    ],
)
def test_direct_training_rejects_unsupported_config_without_depth(tmp_path, config):
    solution = _solution(tmp_path, ["a"])
    output = tmp_path / "splat"
    output.mkdir()
    report = output / "depth_diagnostics.json"
    report.write_text("unchanged")
    (output / "metrics.json").write_text("{}")
    (output / "scene.ply").write_text("")
    with pytest.raises(ValueError, match="WP3"):
        train_splat(
            solution.cameras,
            solution.image_paths,
            solution.points,
            solution.colors,
            output,
            config,
            depth_dir=None,
            train_indices=[0],
            device="cpu",
        )
    assert report.read_text() == "unchanged"


def test_train_entry_writes_report_before_image_load(tmp_path):
    solution = _solution(tmp_path, ["a", "heldout"])
    solution.image_paths[0].unlink()
    output = tmp_path / "splat"
    with pytest.raises(cv2.error):
        train_splat(
            solution.cameras,
            solution.image_paths,
            solution.points,
            solution.colors,
            output,
            depth_dir=tmp_path,
            train_indices=[0],
            val_indices=[1],
            device="cpu",
        )
    report = json.loads((output / "depth_diagnostics.json").read_text())
    assert report["frames"]["a"]["fallback_activated"] is True
    assert report["frames"]["a"]["unresolved_pixels"] is None
    assert report["frames"]["heldout"]["fallback_activated"] is True
    assert report["frames"]["heldout"]["grid"] is None


def test_wp3_block_surfaces_ignore_other_depth_sources(tmp_path):
    solution = _solution(tmp_path, ["raw_only", "mixed", "absent"])
    for folder in ("mvsa", "mvs", "metric"):
        (tmp_path / folder).mkdir()
    for stem in ("raw_only", "mixed"):
        np.save(tmp_path / "mvsa" / f"{stem}.npy", np.full((16, 16), 2, np.float32))
        np.save(tmp_path / "mvs" / f"{stem}.npy", np.full((16, 16), 10, np.float32))
        np.save(tmp_path / "metric" / f"{stem}.npy", np.full((16, 16), 0.1, np.float32))
    np.save(tmp_path / "mixed.npy", np.full((16, 16), 0.25, np.float32))
    (tmp_path / "alignment.json").write_text(json.dumps({"mixed": {"a": 1, "b": 0}}))
    (tmp_path / "metric/scale.json").write_text(json.dumps({"mixed": {"scale": 1, "near": 1}}))
    approved = surface_maps(
        tmp_path, solution.image_paths, solution.cameras, "cpu", 16, fusion="splat"
    )
    assert torch.all(approved[:2] == 0.5)
    assert torch.all(approved[2] == 0)
    legacy = surface_maps(tmp_path, solution.image_paths, solution.cameras, "cpu", 16)
    assert torch.all(legacy[0] == 0) and torch.allclose(legacy[1], torch.full((16, 16), 0.1))


def test_splat_stage_skips_metric_and_uses_real_seeds(tmp_path, monkeypatch):
    from spacegen import depth as depth_module

    def forbidden(*args, **kwargs):
        raise AssertionError("metric depth inference/alignment must not run")

    monkeypatch.setattr(depth_module, "compute_depth", forbidden)
    monkeypatch.setattr(depth_module, "align_metric_depth", forbidden)
    solution = _solution(tmp_path, ["heldout", "train"])
    (tmp_path / "mvsa").mkdir()
    for stem in ("heldout", "train"):
        np.save(tmp_path / "mvsa" / f"{stem}.npy", np.full((16, 16), 2, np.float32))
    (tmp_path / "alignment.json").write_text("{}")
    config = PipelineConfig().replace(
        splat={
            "reflections": False,
            "mvs_seed_points": 16,
            "normal_prior_target": "stop-before-training",
        }
    )
    assert config.depth.metric_model
    logs = []
    with pytest.raises(ValueError, match="normal_prior_target"):
        build_splat(solution, tmp_path / "run", config, tmp_path, "cpu", logs.append)
    assert any("16 stereo" in message for message in logs)
    report = json.loads((tmp_path / "run/splat/depth_diagnostics.json").read_text())
    assert set(report["frames"]) == {"heldout", "train"}
    assert all(not entry["fallback_activated"] for entry in report["frames"].values())
    assert not (tmp_path / "metric").exists()

    config = config.replace(splat={"stereo_source": "mvs"})
    monkeypatch.setattr(depth_module, "align_depth_maps", forbidden)
    with pytest.raises(ValueError, match="WP3 requires"):
        build_splat(solution, tmp_path / "invalid", config, tmp_path, "cpu", logs.append)
    assert not (tmp_path / "invalid").exists()


def test_wp3_seeds_raw_only_and_fallback_no_sfm(tmp_path):
    (tmp_path / "mvsa").mkdir()
    solution = _solution(tmp_path, ["raw", "fallback"])
    np.save(tmp_path / "mvsa/raw.npy", np.full((16, 16), 2, np.float32))
    np.save(tmp_path / "fallback.npy", np.full((16, 16), 0.5, np.float32))
    (tmp_path / "alignment.json").write_text(json.dumps({"fallback": {"a": 1, "b": 0}}))
    raw, _, _ = depth_seeds(solution, tmp_path, [0], 16, 16, "splat")
    fallback, _, _ = depth_seeds(solution, tmp_path, [1], 16, 16, "splat", True)
    assert len(raw) and len(fallback)
    np.testing.assert_allclose(raw[:, 2], 2)
    np.testing.assert_allclose(fallback[:, 2], 2)
    empty, _, _ = depth_seeds(solution, tmp_path, [0], 16, 16, "splat", True)
    assert len(empty) == 0


def test_wp3_transients_fingerprint_and_source(tmp_path):
    (tmp_path / "mvsa").mkdir()
    (tmp_path / "mvs").mkdir()
    solution = _solution(tmp_path, ["a", "b"])
    for stem in ("a", "b"):
        np.save(tmp_path / "mvsa" / f"{stem}.npy", np.full((16, 16), 2, np.float32))
        np.save(tmp_path / "mvs" / f"{stem}.npy", np.full((16, 16), 100, np.float32))
    config = SplatConfig(transient_views=1)
    messages = []
    first = find_transients(
        solution, tmp_path, [0, 1], config, "cpu", messages.append, fusion="splat"
    )
    assert first["parameters"]["depth_source"] == "splat"
    assert first["images"] == {"a": 0, "b": 0}
    find_transients(solution, tmp_path, [0, 1], config, "cpu", messages.append, fusion="splat")
    assert "reusing" in messages[-1]
    np.save(tmp_path / "mvs/a.npy", np.full((16, 16), 3, np.float32))
    find_transients(solution, tmp_path, [0, 1], config, "cpu", messages.append, fusion="splat")
    assert "reusing" in messages[-1]  # own MVS is not an input to WP3
    np.save(tmp_path / "a.npy", np.full((16, 16), 0.5, np.float32))
    mono_changed = find_transients(
        solution, tmp_path, [0, 1], config, "cpu", messages.append, fusion="splat"
    )
    assert mono_changed["inputs"] != first["inputs"]
    np.save(tmp_path / "mvsa/a.npy", np.full((16, 16), 4, np.float32))
    changed = find_transients(
        solution, tmp_path, [0, 1], config, "cpu", messages.append, fusion="splat"
    )
    assert changed["inputs"] != mono_changed["inputs"] and "reusing" not in messages[-1]
    assert changed["images"]["b"] > 0 and changed["images"]["a"] == 0
    (tmp_path / "transient/a.npy").unlink()
    find_transients(solution, tmp_path, [0, 1], config, "cpu", messages.append, fusion="splat")
    assert "reusing" not in messages[-1]


def test_missing_files_and_fit(tmp_path):
    (tmp_path / "mvsa").mkdir()
    raw = np.full((8, 8), 3, np.float32)
    raw[0, 0] = np.inf
    np.save(tmp_path / "mvsa/raw.npy", raw)
    result = splat_depth_prior(tmp_path, "raw")
    assert result.report()["unresolved_pixels"] == 1
    assert Priors(tmp_path, [tmp_path / "raw.png"], fusion="splat").get(0, "cpu") is not None
    np.save(tmp_path / "missing.npy", np.full((8, 8), 0.5, np.float32))
    no_fit = splat_depth_prior(tmp_path, "missing", fit={})
    assert no_fit.fallback_activated and no_fit.report()["unresolved_pixels"] == 64
    fitted = splat_depth_prior(tmp_path, "missing", fit={"a": 1, "b": 0})
    assert fitted.fallback_activated and fitted.fallback_mask.all()
    assert splat_depth_prior(tmp_path, "absent") is None


def test_native_float16_and_grid_mismatch(tmp_path):
    (tmp_path / "mvsa").mkdir()
    raw = np.full((8, 8), 2.125, np.float16)
    raw[3, 3] = 0
    np.save(tmp_path / "mvsa/f.npy", raw)
    np.save(tmp_path / "f.npy", np.full((8, 8), 0.4, np.float32))
    result = splat_depth_prior(tmp_path, "f", fit={"a": 1, "b": 0})
    assert result.depth.dtype == np.float32
    np.testing.assert_array_equal(
        result.depth[raw > 0].astype(np.float16).view(np.uint16), raw[raw > 0].view(np.uint16)
    )
    assert result.depth[3, 3] > 0
    np.save(tmp_path / "f.npy", np.ones((4, 4), np.float32))
    with pytest.raises(ValueError, match="grid"):
        splat_depth_prior(tmp_path, "f")


def test_normal_stencil_and_config(tmp_path):
    (tmp_path / "mvsa").mkdir()
    depth = np.ones((10, 10), np.float32)
    depth[:, 5:] = 3
    depth[2, 2] = 0
    np.save(tmp_path / "mvsa/f.npy", depth)
    prior = Priors(tmp_path, [tmp_path / "f.png"], fusion="splat").get(0, "cpu")
    _, _, weight, _ = prior_weights(prior, torch.ones((10, 10)))
    assert weight[2, 3] == 0 and weight[4, 4] == 0 and weight[4, 5] == 0
    assert weight[6, 2] > 0
    for config in (
        SplatConfig(depth_fusion=False),
        SplatConfig(stereo_source="mvs"),
        SplatConfig(planar_prior=True),
    ):
        with pytest.raises(ValueError):
            fusion_settings(config)
