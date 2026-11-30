import numpy as np
import pytest
import torch

from src.training.train import (
    _initial_model,
    depth_prior_loss,
    load_selected_prior,
    train_splat,
    validate_config,
)


def test_initial_model_respects_configured_count_and_rgb_range():
    points = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=np.float32)
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)

    model = _initial_model(points, colors, 5, 1, "cpu")

    assert model.count == 3  # The configured count is a cap, not duplicate initialization.
    assert model.params["shn"].shape == (3, 3, 3)
    assert np.isfinite(model.params["means"].detach().numpy()).all()
    assert model.params["sh0"].abs().max() > 1


def test_selected_prior_uses_explicit_provider_and_zeros_invalid_pixels(tmp_path):
    selected = tmp_path / "selected"
    selected.mkdir()
    depth = np.array([[2.5, np.nan], [0, 4]], dtype=np.float32)
    confidence = np.array([[0.8, 1], [1, 0]], dtype=np.float32)
    np.savez(
        selected / "frame-01.npz",
        depth=depth,
        confidence=confidence,
        stereo_mask=np.ones((2, 2), bool),
        fallback_mask=np.zeros((2, 2), bool),
        reflective_mask=np.zeros((2, 2), bool),
    )

    result = load_selected_prior(tmp_path, tmp_path / "frame-01.jpg")

    assert result is not None
    prior, weights = result
    np.testing.assert_allclose(prior, [[2.5, 0], [0, 0]])
    np.testing.assert_allclose(weights, [[0.8, 0], [0, 0]])


def test_selected_prior_missing_frame_is_optional(tmp_path):
    assert load_selected_prior(tmp_path, tmp_path / "missing.png") is None


def test_selected_prior_rejects_mismatched_confidence_shape(tmp_path):
    selected = tmp_path / "selected"
    selected.mkdir()
    np.savez(
        selected / "wrong.npz",
        depth=np.ones((2, 3), np.float32),
        confidence=np.ones((3, 2), np.float32),
    )

    try:
        load_selected_prior(tmp_path, tmp_path / "wrong.png")
    except ValueError as error:
        assert "matching 2D arrays" in str(error)
    else:
        raise AssertionError("mismatched prior arrays must fail")


def test_nonzero_normal_weight_is_rejected_not_ignored():
    with pytest.raises(ValueError, match="normal_weight"):
        validate_config({"normal_weight": 0.1})


def test_depth_loss_is_scale_invariant_and_has_depth_and_alpha_gradients():
    depth = torch.full((8, 8), 3.0, requires_grad=True)
    alpha = torch.full((8, 8), 0.8, requires_grad=True)
    reference = torch.full((4, 4), 2.0)
    confidence = torch.ones_like(reference)
    loss = depth_prior_loss(depth, alpha, reference, confidence)
    scaled = depth_prior_loss(depth * 7, alpha, reference * 7, confidence)
    torch.testing.assert_close(loss, scaled)
    loss.backward()
    assert depth.grad.abs().sum() > 0
    assert alpha.grad.abs().sum() > 0
    assert torch.isfinite(depth.grad).all()


def test_depth_loss_uses_alpha_normalized_expected_depth():
    reference = torch.full((4, 4), 2.0)
    confidence = torch.ones_like(reference)
    correct_depth = torch.full((8, 8), 2.0, requires_grad=True)
    wrong_depth = torch.full((8, 8), 1.0, requires_grad=True)
    alpha = torch.full((8, 8), 0.5)

    correct = depth_prior_loss(correct_depth, alpha, reference, confidence)
    wrong = depth_prior_loss(wrong_depth, alpha, reference, confidence)

    assert correct < wrong


def test_required_depth_fails_before_cuda_allocation(tmp_path):
    with pytest.raises(ValueError, match="selected depth provider is required"):
        train_splat([object()], [tmp_path / "view.png"], [], [], tmp_path, {}, None)


def test_required_missing_depth_file_fails_before_cuda_allocation(tmp_path):
    with pytest.raises(ValueError, match="missing or empty selected depth prior"):
        train_splat([object()], [tmp_path / "view.png"], [], [], tmp_path, {}, tmp_path)


def test_initial_model_subsamples_without_exceeding_cap():
    points = np.arange(60, dtype=np.float32).reshape(20, 3)
    colors = np.ones_like(points) * 0.5
    model = _initial_model(points, colors, 7, 0, "cpu")
    assert model.count == 7
    assert len(torch.unique(model.params["means"], dim=0)) == 7
