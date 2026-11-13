"""CPU tests of the tilted monocular fit (`spacegen.depth`) and the depth fusion
(`spacegen.depth_fusion`), on synthetic scenes with known depth."""

import json

import numpy as np
import torch

from spacegen.contracts import Camera, look_at
from spacegen.depth import (
    align_depth_maps,
    depth_normals,
    fit_tilted_inverse_depth,
    near_inverse_depth,
    pixel_tilt,
    tilted_inverse_depth,
)
from spacegen.depth_fusion import (
    STEREO_DETAIL,
    FusionSettings,
    fuse,
    stereo_file,
)
from spacegen.sfm import Solution
from spacegen.splat.train import Prior, Priors, prior_weights

HEIGHT, WIDTH = 96, 128
FOCAL = 100.0


def wall_inverse():
    """True inverse depth of a slanted wall: a plane, so linear in the pixel."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    return 0.25 + 0.0006 * xs + 0.0003 * ys


def scene():
    """True inverse depth of the wall with a box in front (columns 50–79, rows 30–69),
    on the grid; the box is a depth edge."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    inverse = wall_inverse()
    box = (xs >= 50) & (xs < 80) & (ys >= 30) & (ys < 70)
    inverse[box] = 0.5 + 0.0004 * xs[box]
    return inverse, box


def monocular(inverse):
    """A monocular-like map: an unknown affine map of the truth plus a tilt and a gentle
    bend, smooth everywhere (no noise)."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    u, v = pixel_tilt(xs, ys, WIDTH, HEIGHT)
    bent = inverse * (1 + 0.04 * np.sin(np.pi * xs / WIDTH)) + 0.02 * u - 0.015 * v
    return ((bent - 0.1) / 0.02).astype(np.float32)


def normal_spread(depth, mask):
    k = torch.tensor([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]])
    normals = depth_normals(torch.from_numpy(depth).float(), k)
    mean = torch.nn.functional.avg_pool2d(
        normals.permute(2, 0, 1)[None], 7, stride=1, padding=3, count_include_pad=False
    )[0].permute(1, 2, 0)
    cosine = (normals * torch.nn.functional.normalize(mean, dim=-1)).sum(-1).clamp(-1, 1)
    return float(torch.rad2deg(torch.acos(cosine))[torch.from_numpy(mask)].median())


def test_tilted_fit_recovers_scale_shift_and_tilt_despite_outliers():
    rng = np.random.default_rng(3)
    mono = rng.uniform(1, 10, 400)
    x, y = rng.uniform(0, WIDTH - 1, 400), rng.uniform(0, HEIGHT - 1, 400)
    u, v = pixel_tilt(x, y, WIDTH, HEIGHT)
    inverse = 0.05 * mono + 0.2 + 0.03 * u - 0.02 * v
    inverse[:30] *= 1.5  # 7.5% gross outliers (object edges)

    (a, b, c, d), error = fit_tilted_inverse_depth(mono, u, v, inverse)

    assert np.allclose((a, b, c, d), (0.05, 0.2, 0.03, -0.02), atol=1e-6)
    assert error < 1e-6


def test_tilted_inverse_depth_reads_old_entries_as_plain_fits():
    mono = np.random.default_rng(0).uniform(1, 2, (4, 6)).astype(np.float32)

    assert np.allclose(tilted_inverse_depth(mono, {"a": 2.0, "b": 0.5}), 2 * mono + 0.5)
    assert np.allclose(
        tilted_inverse_depth(mono, {"a": 2.0, "b": 0.5, "tilt": None}), 2 * mono + 0.5
    )
    tilt = {"a": 1.0, "b": 0.0, "c": 0.6, "d": 0.0}
    fitted = tilted_inverse_depth(torch.from_numpy(mono), {"a": 9, "b": 9, "tilt": tilt})
    # u = x / width − 0.5 at integer pixel centres.
    assert torch.allclose(fitted[:, 3] - torch.from_numpy(mono[:, 3]), torch.tensor(0.6 * 0.0))
    assert torch.allclose(fitted[:, 0] - torch.from_numpy(mono[:, 0]), torch.tensor(-0.3))


def curved_inverse():
    """True inverse depth of a curved surface (a plane would make the monocular map
    itself linear in the pixel, and the tilt terms redundant)."""
    xs = np.arange(WIDTH, dtype=np.float64)[None]
    return wall_inverse() + 0.03 * np.sin(np.pi * xs / WIDTH)


def _surface_solution(tmp_path, mono):
    """One camera looking at `curved_inverse` and SfM points on it (not on the box)."""
    k = np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]])
    camera = Camera("a", WIDTH, HEIGHT, k, look_at(np.zeros(3), np.array([0.0, 1.0, 0.0])))
    _, box = scene()
    ys, xs = np.mgrid[0:HEIGHT:3, 0:WIDTH:3]
    keep = ~box[0:HEIGHT:3, 0:WIDTH:3]
    ys, xs = ys[keep], xs[keep]
    z = 1 / curved_inverse()[ys, xs]
    local = np.stack(((xs - k[0, 2]) / FOCAL * z, (ys - k[1, 2]) / FOCAL * z, z), -1)
    points = local @ camera.camera_to_world[:3, :3].T + camera.camera_to_world[:3, 3]
    np.save(tmp_path / "a.npy", mono.astype(np.float16))
    return Solution(
        [camera],
        [tmp_path / "a.jpg"],
        points,
        np.zeros_like(points),
        [np.array([0])] * len(points),
        [{"name": "a.jpg", "index": 0, "position": 0}],
    )


def test_alignment_adds_tilt_fits_and_upgrades_old_files_without_changing_them(tmp_path):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    u, _ = pixel_tilt(xs, ys, WIDTH, HEIGHT)
    mono = (curved_inverse() - 0.1 - 0.02 * u) / 0.02  # affine + tilt of the truth
    solution = _surface_solution(tmp_path, mono)

    fits = align_depth_maps(solution, tmp_path)

    tilt = fits["a"]["tilt"]
    assert tilt["heldout_error"] < fits["a"]["heldout_error"]
    assert tilt["heldout_error"] < 0.005 and fits["a"]["nonpositive"] == 0

    old = {"a": {"a": 1.0, "b": 2.0, "points": 5, "error": 0.1}}
    (tmp_path / "alignment.json").write_text(json.dumps(old))
    upgraded = align_depth_maps(solution, tmp_path)
    assert upgraded["a"]["a"] == 1.0 and upgraded["a"]["b"] == 2.0
    assert upgraded["a"]["tilt"]["heldout_error"] < 0.005
    assert json.loads((tmp_path / "alignment.json").read_text()) == upgraded


def test_alignment_rejects_a_fit_that_puts_pixels_behind_infinity(tmp_path):
    # The SfM points see only part of the depth range; the fit extrapolated over the rest
    # of the image goes negative (as at the end of the m-block walk).
    _, box = scene()
    mono = np.where(box, -40.0, (curved_inverse() - 0.1) / 0.02)
    solution = _surface_solution(tmp_path, mono)

    fits = align_depth_maps(solution, tmp_path)

    assert fits == {}


def synthetic_inputs(seed=0):
    rng = np.random.default_rng(seed)
    inverse, box = scene()
    truth = 1 / inverse
    textureless = np.ones((HEIGHT, WIDTH), np.float32)
    textureless[:, :20] = 0.0  # a textured strip on the left; the rest is blank
    # Stereo: accurate where textured, rippled (±3%) on blank pixels, and the box
    # fattened by 2 pixels to the right (window stereo at a depth edge).
    ripple = (
        1 + 0.03 * np.sin(np.arange(WIDTH) / 2.0)[None] * np.cos(np.arange(HEIGHT) / 3.0)[:, None]
    )
    stereo = truth * np.where(
        textureless > 0.5, ripple, 1 + 0.002 * rng.standard_normal(truth.shape)
    )
    stereo[30:70, 80:82] = truth[30:70, 79:80]
    mono = monocular(inverse)
    fitted = 0.02 * mono + 0.1  # globally fitted, still bent by 4%
    return truth, box, textureless, stereo.astype(np.float32), mono, fitted


def test_fusion_keeps_stereo_accuracy_with_monocular_smoothness():
    truth, box, textureless, stereo, mono, fitted = synthetic_inputs()

    fused = fuse(
        mono, fitted, stereo, textureless=textureless, settings=FusionSettings(window_sigma=5.0)
    )

    blank_wall = (textureless > 0.5) & ~box
    blank_wall[:, 45:85] = False  # away from the box edges
    error = np.abs(fused.depth / truth - 1)
    mono_error = np.abs(1 / fitted / truth - 1)
    stereo_spread = normal_spread(stereo, blank_wall)
    fused_spread = normal_spread(fused.normals_source_depth, blank_wall)
    assert np.median(error[blank_wall]) < 0.5 * np.median(mono_error[blank_wall])
    assert np.median(error[blank_wall]) < 0.01
    assert fused_spread < 0.3 * stereo_spread
    # Textured pixels take the raw stereo value.
    assert (fused.source_map[:, 2:18] == STEREO_DETAIL).all()
    assert np.allclose(fused.depth[:, 2:18], stereo[:, 2:18], rtol=1e-4)
    # The fattened foreground at the box edge is not kept as stereo.
    assert not fused.stereo_mask[30:70, 80:82].any()
    assert ((fused.confidence >= 0) & (fused.confidence <= 1)).all()


def test_fusion_degrades_to_the_fitted_monocular_depth_without_stereo():
    truth, _, textureless, stereo, mono, fitted = synthetic_inputs()

    alone = fuse(mono, fitted, None, textureless=textureless)
    without_fit = fuse(mono, None, stereo, textureless=textureless)

    assert np.allclose(alone.depth, 1 / fitted, rtol=1e-5)
    assert not alone.stereo_mask.any() and alone.stereo is None
    assert np.median(np.abs(without_fit.depth / truth - 1)) < 0.01
    assert fuse(mono, None, None) is None


def test_metric_near_surfaces_are_feathered_not_swapped():
    _, box, _, _, mono, fitted = synthetic_inputs()
    metric_inverse = fitted * 1.05  # metric depth: the same shape, 5% nearer
    near = float(np.percentile(fitted[~box], 70))  # the wall's nearest part is "near"
    entry = {"scale": 1.0, "near": near}
    wall = ~box
    wall[25:75, 45:85] = False  # away from the box edges

    fused = fuse(mono, fitted, None, metric_inverse=metric_inverse, near=near)
    swapped = near_inverse_depth(fitted, 1 / metric_inverse, entry)

    def largest_step(inverse):
        step = np.abs(np.diff(inverse, axis=1)) / inverse[:, 1:]
        return step[wall[:, 1:] & wall[:, :-1]].max()

    smooth = 1 / fused.normals_source_depth
    assert largest_step(swapped) > 0.04  # the old swap: a 5% step inside the wall
    assert largest_step(smooth) < 0.01
    # Deep in the near part the fused depth follows the metric depth.
    corner = (slice(85, 96), slice(110, 128))
    assert np.median(smooth[corner] / fitted[corner]) > 1.03


def test_priors_load_the_fused_prior_and_keep_the_normal_prior_on_stereo(tmp_path):
    _, _, _, stereo, mono, _ = synthetic_inputs()
    np.save(tmp_path / "a.npy", mono.astype(np.float16))
    (tmp_path / "alignment.json").write_text(json.dumps({"a": {"a": 0.02, "b": 0.1}}))
    (tmp_path / "mvs").mkdir()
    np.save(tmp_path / "mvs" / "a.npy", stereo.astype(np.float16))
    image = tmp_path / "a.jpg"

    old = Priors(tmp_path, [image]).get(0, "cpu")
    new = Priors(tmp_path, [image], fusion=FusionSettings()).get(0, "cpu")

    assert isinstance(new, Prior) and new.confidence is not None
    assert stereo_file(tmp_path, "a", "auto")[1] == "mvs"
    assert stereo_file(tmp_path, "a", "mvsanywhere") == (None, None)
    blank = torch.ones(HEIGHT, WIDTH)
    _, _, old_normal, _ = prior_weights(old, blank)
    new_valid, new_depth, new_normal, source = prior_weights(new, blank)
    assert old.confidence is None and (old_normal[old.measured] == 0).all()
    assert (new_normal[new.measured] > 0).all()
    assert torch.equal(source, new.normal_inverse)
    assert (new_depth[new_valid] <= 1).all() and (new_depth[new_valid] > 0).all()
