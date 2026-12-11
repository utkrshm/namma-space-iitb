"""`spacegen.splat.train.reflector_depths`: depth targets on window and mirror planes."""

import torch

from spacegen.splat.reflect import make_reflectors
from spacegen.splat.train import Prior, reflector_depths

SIZE = 20
WINDOW_Z = 2.0
OUTSIDE_Z = 5.0
CURTAIN_Z = 1.5


def _scene():
    """Camera at the origin looking down +z; a 2 × 2 window at z = 2 (normal towards the
    camera), seen from x in [-1, 1]; a floor plane that must be ignored."""
    window = [0.0, 0.0, -1.0, WINDOW_Z]
    floor = [0.0, -1.0, 0.0, 10.0]
    axes = [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]
    bounds = [[-1.0, 1.0, -1.0, 1.0], [-1e30, 1e30, -1e30, 1e30]]
    reflectors = make_reflectors(
        [window, floor], 0.1, "cpu", axes, bounds, ["unknown", "floor"], [False, True]
    )

    # Through the glass the prior sees the outside (z = 5); a curtain strip in front of the
    # window (rows 8-11) is at z = 1.5.
    z = torch.full((SIZE, SIZE), OUTSIDE_Z)
    z[8:12] = CURTAIN_Z
    metric = 1 / z
    prior = Prior(
        mono=metric.clone(),
        metric=metric,
        measured=torch.ones(SIZE, SIZE, dtype=torch.bool),
        planar=None,
        confidence=torch.full((SIZE, SIZE), 0.5),
        normal_inverse=metric.clone(),
        splat_depth=True,
    )
    k = torch.tensor([[10.0, 0.0, 10.0], [0.0, 10.0, 10.0], [0.0, 0.0, 1.0]])
    glass = torch.zeros(SIZE, SIZE, dtype=torch.bool)
    glass[:, :10] = True  # the mask finds only the left half of the window
    return prior, k, reflectors, glass


def _x_at_window(column: int) -> float:
    return (column - 10) / 10 * WINDOW_Z


def test_off_leaves_the_prior_unchanged():
    prior, k, reflectors, glass = _scene()
    out = reflector_depths(prior, torch.eye(4), k, SIZE, reflectors, glass, "off", 0.0)
    assert out is prior


def test_plane_replaces_masked_glass_but_keeps_what_is_in_front():
    prior, k, reflectors, glass = _scene()
    out = reflector_depths(prior, torch.eye(4), k, SIZE, reflectors, glass, "plane", 0.0)

    row = 6  # above the curtain, y = -0.8 at the window: inside the bounds
    for column in range(SIZE):
        inside = abs(_x_at_window(column)) <= 1
        if column < 10 and inside:
            assert torch.isclose(out.metric[row, column], torch.tensor(1 / WINDOW_Z))
            assert out.planar[row, column] and out.confidence[row, column] == 1.0
            assert not out.measured[row, column]
        else:  # unmasked, or the ray misses the window: the prior stays
            assert torch.isclose(out.metric[row, column], torch.tensor(1 / OUTSIDE_Z))
    # The curtain in front of the glass keeps its own depth.
    assert torch.allclose(out.metric[8:12], torch.tensor(1 / CURTAIN_Z))


def test_margin_lets_masked_pixels_reach_past_the_bounds():
    prior, k, reflectors, glass = _scene()
    out = reflector_depths(prior, torch.eye(4), k, SIZE, reflectors, glass, "plane", 1.0)
    # Column 2: x = -1.6 at the window, outside the bounds but within the 1.0 margin.
    assert torch.isclose(out.metric[2, 2], torch.tensor(1 / WINDOW_Z))


def test_plane_unsupervised_drops_what_the_mask_missed():
    prior, k, reflectors, glass = _scene()
    out = reflector_depths(
        prior, torch.eye(4), k, SIZE, reflectors, glass, "plane_unsupervised", 0.0
    )

    row = 6
    for column in range(10, SIZE):
        if abs(_x_at_window(column)) <= 1:
            # Missed by the mask, the prior lies behind the window: no target.
            assert out.metric[row, column] == 0 and out.confidence[row, column] == 0
            assert not out.measured[row, column]
        else:
            assert torch.isclose(out.metric[row, column], torch.tensor(1 / OUTSIDE_Z))
    # Masked pixels still get the plane; the curtain is in front, so it is kept.
    assert torch.isclose(out.metric[row, 5], torch.tensor(1 / WINDOW_Z))
    assert torch.allclose(out.metric[8:12], torch.tensor(1 / CURTAIN_Z))


def test_no_mask_means_only_misses():
    prior, k, reflectors, _ = _scene()
    out = reflector_depths(
        prior, torch.eye(4), k, SIZE, reflectors, None, "plane_unsupervised", 0.0
    )
    assert out.metric[6, 5] == 0  # behind the window, nothing replaced it
    assert torch.allclose(out.metric[8:12], torch.tensor(1 / CURTAIN_Z))
