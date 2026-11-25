"""Experiment-only override applied after the frozen trainer's plane targets."""

import numpy as np
import torch


def apply_wp2_prior(prior, depth, confidence, stereo):
    """Install frozen WP2 targets except where frozen WP3a selected a plane."""
    if prior is None:
        raise ValueError("frozen prior unavailable")
    device, dtype = prior.mono.device, prior.mono.dtype
    depth = torch.as_tensor(depth, device=device, dtype=dtype)
    confidence = torch.as_tensor(confidence, device=device, dtype=dtype)
    stereo = torch.as_tensor(stereo, device=device)
    if (
        depth.shape != prior.mono.shape
        or confidence.shape != depth.shape
        or stereo.shape != depth.shape
        or stereo.dtype != torch.bool
    ):
        raise ValueError("WP2 grids or stereo mask do not match prior")
    if not torch.isfinite(confidence).all() or (confidence < 0).any() or (confidence > 1).any():
        raise ValueError("invalid WP2 confidence")
    valid = torch.isfinite(depth) & (depth > 0) & (confidence > 0)
    inverse = torch.zeros_like(depth)
    inverse[valid] = depth[valid].reciprocal()
    planar = torch.zeros_like(stereo) if prior.planar is None else prior.planar
    if prior.metric is None and planar.any():
        raise ValueError("plane mask without plane depth")
    metric = inverse if prior.metric is None else torch.where(planar, prior.metric, inverse)
    measured = stereo & valid & ~planar
    old_confidence = torch.ones_like(depth) if prior.confidence is None else prior.confidence
    combined_confidence = torch.where(planar, old_confidence, torch.where(valid, confidence, 0))
    normal = (
        metric
        if prior.normal_inverse is None
        else torch.where(planar, prior.normal_inverse, inverse)
    )
    return prior._replace(
        metric=metric, measured=measured, confidence=combined_confidence, normal_inverse=normal
    )


def apply_reflective_prior(prior, mask, depth):
    """Replace reflective inverse-depth targets; invalid targets receive zero weight.

    Arrays must already be on the original prior's grid. No resizing or inference is
    performed here. ``mask`` includes predicted glass and mirror visibility.
    """
    if prior is None:
        raise ValueError("frozen prior unavailable; cannot safely fall back to mono loss")
    mask = torch.as_tensor(mask, device=prior.mono.device)
    depth = torch.as_tensor(depth, device=prior.mono.device, dtype=prior.mono.dtype)
    if mask.dtype != torch.bool or mask.shape != prior.mono.shape or depth.shape != mask.shape:
        raise ValueError("mask and depth must match the frozen prior grid")
    valid = mask & torch.isfinite(depth) & (depth > 0)
    inverse = torch.zeros_like(depth)
    inverse[valid] = depth[valid].reciprocal()

    metric = torch.zeros_like(depth) if prior.metric is None else prior.metric.clone()
    metric[mask] = inverse[mask]
    measured = None if prior.measured is None else prior.measured & ~mask
    planar = None if prior.planar is None else prior.planar & ~mask
    confidence = prior.confidence
    if confidence is None:
        # The non-fused frozen branch uses its own mask/smoothness weighting.
        # Reflective targets are marked measured so valid ones retain full weight.
        measured = valid if measured is None else measured | valid
    else:
        confidence = confidence.clone()
        confidence[mask] = valid[mask].to(confidence.dtype)
    normal_inverse = prior.normal_inverse
    if normal_inverse is not None:
        normal_inverse = normal_inverse.clone()
        normal_inverse[mask] = inverse[mask]
    return prior._replace(
        metric=metric,
        measured=measured,
        planar=planar,
        confidence=confidence,
        normal_inverse=normal_inverse,
    )


def prior_class(base_class, folder):
    """Create a Priors subclass; each stem requires an experiment .npz file."""

    class ReflectivePriors(base_class):
        def get(self, index, device):
            prior = super().get(index, device)
            path = folder / (self.image_paths[index].stem + ".npz")
            with np.load(path, allow_pickle=False) as data:
                prior = apply_wp2_prior(
                    prior, data["wp2_depth"], data["wp2_confidence"], data["wp2_stereo"]
                )
                return apply_reflective_prior(prior, data["mask"], data["depth"])

    return ReflectivePriors
