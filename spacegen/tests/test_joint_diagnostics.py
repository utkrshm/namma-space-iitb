import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from spacegen.config import SplatConfig
from spacegen.contracts import Camera
from spacegen.partition import _block_splat_config, _joint_splat_config
from spacegen.splat.model import GaussianModel, render
from spacegen.splat.train import (
    Corrections,
    Priors,
    RefinementStrategy,
    _prune_screen_size,
    record_wall_diagnostics,
    reset_diagnostic_logs,
    train_splat,
    wall_mask,
    wall_metric_errors,
    wall_normal_metrics,
    wall_primitive_selection,
    wall_regions,
)


def test_diagnostic_log_restart_and_resume(tmp_path):
    names = ("wall_metrics.jsonl", "refinement.jsonl", "screen_size.jsonl")
    for name in names:
        (tmp_path / name).write_text("".join(json.dumps({"step": s}) + "\n" for s in (0, 4, 6)))
    reset_diagnostic_logs(tmp_path, 5)
    for name in names:
        assert [
            json.loads(line)["step"] for line in (tmp_path / name).read_text().splitlines()
        ] == [0, 4]
    reset_diagnostic_logs(tmp_path, 0)
    assert not (tmp_path / "wall_metrics.jsonl").exists()
    assert not (tmp_path / "refinement.jsonl").exists()
    assert not (tmp_path / "screen_size.jsonl").exists()


def test_screen_size_counts_new_and_already_dead_after_prior_protection():
    model = GaussianModel(
        {
            "means": torch.zeros(4, 3),
            "scales": torch.zeros(4, 3),
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4),
            "opacities": torch.tensor([0.0, -10.0, 0.0, 0.0]),
            "sh0": torch.zeros(4, 1, 3),
            "shn": torch.zeros(4, 0, 3),
        },
        0,
    )
    config = SplatConfig(
        joint_diagnostics=True, min_opacity=0.1, refine_start=2, refine_stop=5, refine_every=1
    )
    info = {
        "radii": torch.tensor([[100.0, 100.0, 100.0, 1.0]]),
        "means2d": torch.tensor([[[-100.0, -100.0], [-100.0, -100.0], [50.0, 50.0], [0.0, 0.0]]]),
        "depths": torch.tensor([[2.0, 2.0, 2.0, 2.0]]),
    }
    prior = [None, torch.full((2, 2), 0.5)]
    # Screen pruning is inclusive at refine_start, unlike MCMC's strict start boundary.
    event = _prune_screen_size(model, config, info, 2, 100, 100, prior)
    assert event["selected_for_opacity_reset"] == 2
    assert event["newly_below_min_opacity"] == 1
    assert event["already_at_or_below_min_opacity"] == 1
    assert event["nonfinite_opacity_before"] == 0
    assert (model.params["opacities"].sigmoid() < 0.1).tolist() == [True, True, False, False]
    assert _prune_screen_size(model, config, info, 5, 100, 100, prior) is None


def test_joint_controls_do_not_affect_block_training():
    config = SplatConfig(
        joint_diagnostics=True,
        disable_refinement_relocation=True,
        wall_depth_weight=0.06,
        wall_normal_weight=0.05,
    )
    block = _block_splat_config(config)
    joint = _joint_splat_config(config, 10_000)
    assert not block.joint_diagnostics
    assert not block.disable_refinement_relocation
    assert block.depth_prior_weight == config.depth_prior_weight
    assert block.normal_prior_weight == config.normal_prior_weight
    assert joint.joint_diagnostics and joint.disable_refinement_relocation
    assert (joint.depth_prior_weight, joint.depth_prior_weight_final) == (0.06, 0.06)
    assert joint.normal_prior_weight == 0.05
    baseline = _joint_splat_config(SplatConfig(), 10_000)
    assert (baseline.depth_prior_weight, baseline.depth_prior_weight_final) == (0.03, 0.03)


@pytest.fixture(scope="module")
def real_cuda_gsplat():
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("real MCMC tests require CUDA")
    from gsplat.cuda import _backend

    if _backend._C is None:
        cuda_version = torch.version.cuda.replace(".", "")
        version = f"py{sys.version_info.major}{sys.version_info.minor}_cu{cuda_version}"
        path = Path.home() / ".cache/torch_extensions" / version / "gsplat_cuda/gsplat_cuda.so"
        if not path.is_file():
            pytest.skip("no matching cached gsplat CUDA extension")
        spec = importlib.util.spec_from_file_location("gsplat_cuda", path)
        try:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except (ImportError, OSError) as error:
            pytest.skip(f"cached gsplat extension is incompatible: {error}")
        _backend._C = module
    from gsplat.strategy import MCMCStrategy

    return MCMCStrategy


def real_mcmc_inputs():
    values = {
        "means": torch.arange(60, device="cuda", dtype=torch.float32).reshape(20, 3) / 100,
        "scales": torch.full((20, 3), -2.0, device="cuda"),
        "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 20, device="cuda"),
        "opacities": torch.tensor([-12.0] + [0.0] * 19, device="cuda"),
    }
    params = {key: torch.nn.Parameter(value) for key, value in values.items()}
    optimizers = {key: torch.optim.Adam([param], lr=0.01) for key, param in params.items()}
    # Populate real Adam moments so relocation/addition must update their bindings and shapes.
    for optimizer in optimizers.values():
        optimizer.param_groups[0]["params"][0].grad = torch.ones_like(
            optimizer.param_groups[0]["params"][0]
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return params, optimizers


def assert_mcmc_equal(left, right):
    params, optimizers = left
    expected, expected_optimizers = right
    for key in params:
        torch.testing.assert_close(params[key], expected[key], rtol=0, atol=0)
        assert optimizers[key].param_groups[0]["params"][0] is params[key]
        for name in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                optimizers[key].state[params[key]][name],
                expected_optimizers[key].state[expected[key]][name],
                rtol=0,
                atol=0,
            )


@pytest.mark.parametrize("step", [2, 3, 4, 6])
def test_real_mcmc_enabled_matches_seeded_original_at_boundaries(real_cuda_gsplat, step):
    options = dict(
        cap_max=21,
        noise_lr=1.0,
        refine_start_iter=2,
        refine_stop_iter=6,
        refine_every=2,
        min_opacity=0.1,
    )
    actual, reference = real_mcmc_inputs(), real_mcmc_inputs()
    wrapped = RefinementStrategy(real_cuda_gsplat(**options), relocation_enabled=True)
    original = real_cuda_gsplat(**options)
    torch.manual_seed(91)
    wrapped.step_post_backward(*actual, wrapped.initialize_state(), step, {}, lr=0.1)
    torch.manual_seed(91)
    original.step_post_backward(*reference, original.initialize_state(), step, {}, lr=0.1)
    assert_mcmc_equal(actual, reference)
    assert wrapped.last == (
        {"relocated": 1, "added": 1} if step == 4 else {"relocated": 0, "added": 0}
    )


def test_real_mcmc_disabled_retains_add_noise_and_optimizer_bindings(real_cuda_gsplat):
    options = dict(
        cap_max=21, noise_lr=1.0, refine_start_iter=2, refine_stop_iter=6, refine_every=2
    )
    actual, reference = real_mcmc_inputs(), real_mcmc_inputs()
    initial = actual[0]["means"].detach().clone()
    wrapped = RefinementStrategy(real_cuda_gsplat(**options, min_opacity=0.1), False)
    # With min_opacity=0 the real strategy naturally performs no relocation.
    original = real_cuda_gsplat(**options, min_opacity=0.0)
    torch.manual_seed(91)
    wrapped.step_post_backward(*actual, wrapped.initialize_state(), 4, {}, lr=0.1)
    torch.manual_seed(91)
    original.step_post_backward(*reference, original.initialize_state(), 4, {}, lr=0.1)
    assert_mcmc_equal(actual, reference)
    assert wrapped.last == {"relocated": 0, "added": 1}
    assert len(actual[0]["means"]) == 21
    assert not torch.equal(actual[0]["means"][:20], initial)
    assert actual[0]["opacities"][0].sigmoid() < 0.1


def test_cached_cuda_real_render_and_backward(real_cuda_gsplat):
    model = GaussianModel(
        {
            "means": torch.tensor([[0.0, 0.0, 2.0]], device="cuda"),
            "scales": torch.full((1, 3), -1.0, device="cuda"),
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda"),
            "opacities": torch.tensor([2.0], device="cuda"),
            "sh0": torch.zeros(1, 1, 3, device="cuda"),
            "shn": torch.zeros(1, 0, 3, device="cuda"),
        },
        0,
    )
    k = torch.tensor([[10.0, 0.0, 7.5], [0.0, 10.0, 7.5], [0.0, 0.0, 1.0]], device="cuda")
    rgb, depth, alpha, _ = render(model, torch.eye(4, device="cuda"), k, 16, 16)
    (rgb.mean() + depth.mean() + alpha.mean()).backward()
    assert alpha.max() > 0
    assert torch.isfinite(model.params["means"].grad).all()


def test_wall_metric_errors_excludes_invalid_and_unrendered_pixels():
    report = wall_metric_errors(
        torch.tensor([[2.0, 9.0], [float("nan"), 4.0]]),
        torch.tensor([[0.8, 0.2], [0.9, 0.2]]),
        torch.tensor([[1.0, 1.0], [1.0, 0.0]]),
        torch.ones((2, 2), dtype=torch.bool),
    )
    assert report["mask_pixels"] == 4
    assert report["valid_pixels"] == 1
    assert report["coverage"] == 0.25
    assert report["depth_mae_sfm_units"] == 1.0


def test_wall_metric_errors_empty_mask_has_no_fabricated_values():
    empty = torch.zeros((2, 2), dtype=torch.bool)
    report = wall_metric_errors(torch.ones((2, 2)), torch.ones((2, 2)), torch.ones((2, 2)), empty)
    assert report["coverage"] is None
    assert report["depth_mae_sfm_units"] is None


def test_normal_stencil_and_depth_occlusion():
    k = torch.tensor([[4.0, 0, 2], [0, 4, 2], [0, 0, 1]])
    depth = torch.ones((5, 5)) * 2
    mask = torch.ones_like(depth, dtype=torch.bool)
    metrics = wall_normal_metrics(depth, depth, torch.ones_like(depth), mask, k)
    assert metrics == {"normal_valid_pixels": 9, "normal_mae_components": 0.0}
    depth[2, 2] = 0
    assert (
        wall_normal_metrics(depth, torch.ones_like(depth), torch.ones_like(depth), mask, k)[
            "normal_valid_pixels"
        ]
        == 4
    )
    means = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 3.0], [5.0, 0.0, 2.0]])
    result = wall_primitive_selection(
        means,
        torch.eye(4),
        k,
        mask,
        torch.full((5, 5), 2.0),
        torch.full((5, 5), 2.0),
        torch.ones((5, 5)),
    )
    assert result.tolist() == [True, False, False]


def test_mask_resizing_and_associations(tmp_path):
    associations = tmp_path / "associations.json"
    associations.write_text(
        json.dumps(
            {"frames": [{"stem": "00118", "wall_roi_xyxy_normalized": [0.25, 0.25, 0.75, 0.75]}]}
        )
    )
    config = SplatConfig(wall_roi_associations=str(associations))
    regions = wall_regions(config, [tmp_path / "00118.jpg", tmp_path / "00119.jpg"])
    assert list(regions) == [0]
    assert int(wall_mask(regions[0], 4, 8, "cpu").sum()) == 8
    path = tmp_path / "mask.npy"
    np.save(path, np.array([[1, 0], [0, 0]], dtype=bool))
    assert int(wall_mask(path, 4, 8, "cpu").sum()) == 8


def test_real_render_records_all_views_and_aggregates_unique_primitives(tmp_path):
    paths = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    for path in paths:
        np.save(tmp_path / (path.stem + ".npy"), np.full((8, 8), 0.5, np.float32))
    (tmp_path / "alignment.json").write_text(
        json.dumps({p.stem: {"a": 1.0, "b": 0.0} for p in paths})
    )
    camera = Camera("a", 16, 16, np.array([[8.0, 0, 7.5], [0, 8.0, 7.5], [0, 0, 1.0]]), np.eye(4))
    model = GaussianModel(
        {
            "means": torch.tensor([[0.0, 0.0, 2.0]]),
            "scales": torch.zeros(1, 3),
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            "opacities": torch.tensor([5.0]),
            "sh0": torch.zeros(1, 1, 3),
            "shn": torch.zeros(1, 0, 3),
        },
        0,
    )
    priors = Priors(tmp_path, paths)
    record_wall_diagnostics(
        0,
        model,
        [camera, camera],
        paths,
        priors,
        {0: [0.0, 0.0, 1.0, 1.0], 1: [0.0, 0.0, 1.0, 1.0]},
        Corrections(2),
        {0},
        SplatConfig(),
        tmp_path,
    )
    report = json.loads((tmp_path / "wall_metrics.jsonl").read_text())
    assert len(report["views"]) == 2
    assert report["views"][0]["width"] == 8
    assert report["views"][0]["mask_pixels"] == 64
    assert report["unique_associated_primitives"] == 1
    assert report["pixel_weighted_depth_mae_sfm"]["samples"] == sum(
        view["valid_pixels"] for view in report["views"]
    )
    assert report["pixel_weighted_alpha"]["samples"] == 128

    missing = tmp_path / "missing.jpg"
    record_wall_diagnostics(
        1,
        model,
        [camera],
        [missing],
        Priors(tmp_path, [missing]),
        {0: [0.0, 0.0, 1.0, 1.0]},
        Corrections(1),
        {0},
        SplatConfig(),
        tmp_path,
    )
    row = json.loads((tmp_path / "wall_metrics.jsonl").read_text().splitlines()[1])["views"][0]
    assert row["status"] == "missing_metric_prior"
    assert row["rendered_alpha_mean"] is not None
    assert row["depth_mae_sfm_units"] is None
    assert row["associated_primitives"] is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_training_loop_emits_wall_jsonl(tmp_path, monkeypatch, request, device):
    import cv2
    import gsplat.strategy.mcmc

    # At zero noise the MCMC injection is a no-op, but gsplat still calls a CUDA kernel.
    if device == "cpu":
        monkeypatch.setattr(gsplat.strategy.mcmc, "inject_noise_to_position", lambda **kwargs: None)
    else:
        request.getfixturevalue("real_cuda_gsplat")

    paths = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    cameras = []
    for i, path in enumerate(paths):
        cv2.imwrite(str(path), np.full((32, 32, 3), 128, np.uint8))
        np.save(tmp_path / (path.stem + ".npy"), np.full((16, 16), 0.5, np.float32))
        transform = np.eye(4)
        transform[0, 3] = i * 0.1
        cameras.append(
            Camera(
                path.name,
                32,
                32,
                np.array([[30.0, 0, 15.5], [0, 30.0, 15.5], [0, 0, 1.0]]),
                transform,
            )
        )
    (tmp_path / "alignment.json").write_text(json.dumps({p.stem: {"a": 1, "b": 0} for p in paths}))
    associations = tmp_path / "rois.json"
    associations.write_text(
        json.dumps(
            {
                "frames": [
                    {"stem": p.stem, "wall_roi_xyxy_normalized": [0.1, 0.1, 0.9, 0.9]}
                    for p in paths
                ]
            }
        )
    )
    config = SplatConfig(
        steps=2,
        joint_diagnostics=True,
        wall_roi_associations=str(associations),
        wall_diagnostics_every=1,
        depth_prior_weight=0,
        normal_prior_weight=0,
        resolution_schedule=((0, 1),),
        log_every=1,
        sh_degree=0,
        pose_refinement=False,
        appearance=False,
        noise_lr=0,
        refine_start=0,
        refine_stop=2,
        refine_every=1,
        max_gaussians=0,
    )
    points = np.array([[x, y, 2.0] for x in (-0.3, 0, 0.3) for y in (-0.3, 0, 0.3)], np.float32)

    def stop_before_final_evaluation(message):
        if message.startswith("step 1 "):
            raise RuntimeError("stop after real training steps")

    output = tmp_path / "run"
    output.mkdir()
    (output / "refinement.jsonl").write_text('{"step": 999}\n')
    with pytest.raises(RuntimeError, match="stop after real training steps"):
        train_splat(
            cameras,
            paths,
            points,
            np.full_like(points, 0.5),
            output,
            config,
            depth_dir=tmp_path,
            train_indices=[0],
            val_indices=[1],
            device=device,
            log=stop_before_final_evaluation,
        )
    rows = [
        json.loads(line)
        for line in (tmp_path / "run" / "wall_metrics.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in rows] == [0, 1]
    assert all(len(row["views"]) == 2 for row in rows)
    refinements = [
        json.loads(line) for line in (output / "refinement.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in refinements] == [1]
    screen = [json.loads(line) for line in (output / "screen_size.jsonl").read_text().splitlines()]
    assert [row["step"] for row in screen] == [0, 1]
    assert screen[0]["camera"] == "a.jpg"
    assert "before carving and MCMC" in screen[0]["timing"]
