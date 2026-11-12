"""The scoreboard (`scripts/scoreboard.py`): flatness, mirror shares, paired comparison and
the reference file, on small rendered scenes (real gsplat renders, no mocks)."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import scoreboard  # noqa: E402
from test_carve import BOUNDS, camera_at, discs, mirror_room, reflectors  # noqa: E402

from spacegen.depth import depth_normals  # noqa: E402
from spacegen.splat.model import GaussianModel  # noqa: E402
from spacegen.splat.reflect import mirror  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def wall(ripple: float, seed=0) -> GaussianModel:
    """A wall of discs facing −y at y = 0 (x ∈ [−2, 2], z ∈ [0, 2]), rippled along y."""
    spacing = 0.04
    xs, zs = np.meshgrid(np.arange(-2, 2, spacing), np.arange(0, 2, spacing))
    means = np.stack(
        (xs.ravel(), ripple * np.sin(9 * xs.ravel()) * np.cos(7 * zs.ravel()), zs.ravel()), 1
    )
    colours = np.random.default_rng(seed).uniform(0.2, 0.8, (len(means), 3))
    return GaussianModel(discs(means, colours, spacing * 0.8, normal_axis=1), 0).cuda()


def wall_flatness(model) -> float:
    camera = camera_at((0.0, -3.0, 1.0), (0.0, 0.0, 1.0), size=(200, 150))
    blank = torch.zeros((model.count, 3), device="cuda")
    with torch.no_grad():
        depth, alpha = scoreboard.render_depth(model, camera, blank)
        normals = depth_normals(
            depth, torch.tensor(camera.intrinsics, dtype=torch.float32, device="cuda")
        )
    labels = np.zeros(depth.shape, np.int16)
    records = scoreboard.region_flatness(
        depth.cpu().numpy(),
        alpha.cpu().numpy(),
        labels,
        {0: "wall"},
        camera.intrinsics,
        normals.cpu().numpy(),
        camera.camera_to_world[:3, :3],
        np.array([0.0, 0.0, 1.0]),
        np.random.default_rng(0),
    )
    assert records and not records[0]["dropped"], records
    return records[0]["rms"], records[0]["normal_deg"]


@cuda
def test_flat_wall_scores_near_zero_and_ripples_more():
    flat_rms, flat_angle = wall_flatness(wall(0.0))
    ripple_rms, ripple_angle = wall_flatness(wall(0.02))
    assert flat_rms < 0.002, flat_rms
    assert ripple_rms > 3 * flat_rms, (flat_rms, ripple_rms)
    assert ripple_angle > flat_angle + 2, (flat_angle, ripple_angle)


def reference_dict() -> dict:
    from spacegen.splat.reflect import make_reflectors

    value = reflectors()
    ref = make_reflectors(
        value["planes"], value["tau"], "cuda", value["axes"], value["bounds"], ["mirror"], [True]
    )
    ref["entries"] = [{"index": 0, "kind": "mirror", "label": "checked", "note": ""}]
    return ref


def mirror_shares(model, camera) -> tuple[float, float, float]:
    blank = torch.zeros((model.count, 3), device="cuda")
    with torch.no_grad():
        depth, alpha = scoreboard.render_depth(model, camera, blank)
    found = scoreboard.mirror_classes(camera, depth, alpha, reference_dict(), "cuda")
    assert len(found) == 1
    total = found[0]["at"] + found[0]["nearer"] + found[0]["beyond"]
    return tuple(found[0][k] / total for k in ("at", "nearer", "beyond"))


@cuda
def test_virtual_room_behind_the_mirror_is_beyond_and_a_carved_one_is_not():
    model, in_mirror = mirror_room()
    camera = camera_at((0.0, -2.6, 1.0), (0.0, 0.0, 1.0), size=(160, 120))
    means = model.params["means"].detach()
    keep = torch.from_numpy(~in_mirror).cuda()

    # Carved: the mirror is a surface on its plane.
    at, nearer, beyond = mirror_shares(model, camera)
    assert at > 0.9 and beyond < 0.05, (at, nearer, beyond)
    assert abs(at + nearer + beyond - 1) < 1e-9

    # Virtual room: the mirror's surface is replaced by the floor copied behind the plane.
    plane = torch.tensor([0.0, -1.0, 0.0, 0.0], device="cuda")
    floor = means[:, 2] == 0
    copy = {k: v.detach()[floor].clone() for k, v in model.params.items() if k != "reflect"}
    copy["means"] = mirror(copy["means"], plane)
    room = {
        k: torch.cat((v.detach()[keep], copy[k])) for k, v in model.params.items() if k != "reflect"
    }
    virtual = GaussianModel(room, 0).cuda()
    at, nearer, beyond = mirror_shares(virtual, camera)
    assert beyond > 0.8, (at, nearer, beyond)


@cuda
def test_consistent_geometry_agrees_across_views_and_a_shifted_copy_does_not():
    model = wall(0.0)
    blank = torch.zeros((model.count, 3), device="cuda")
    near = camera_at((-0.1, -3.0, 1.0), (0.0, 0.0, 1.0), size=(160, 120))
    other = camera_at((0.15, -3.0, 1.0), (0.0, 0.0, 1.0), size=(160, 120))
    with torch.no_grad():
        depth, alpha = scoreboard.render_depth(model, near, blank)
        depth_j, alpha_j = scoreboard.render_depth(model, other, blank)
        agree = scoreboard.view_consistency(depth, alpha, near, depth_j, alpha_j, other)
        wrong = scoreboard.view_consistency(depth, alpha, near, depth_j * 1.1, alpha_j, other)
    assert len(agree) > 1000
    assert agree.median() < 0.005, agree.median()
    assert wrong.median() > 0.08, wrong.median()


def test_paired_comparison_says_within_noise_for_noisy_copies_and_better_for_a_shift():
    rng = np.random.default_rng(5)
    base = rng.uniform(18, 28, 40)
    copy = base + rng.normal(0, 0.8, 40)
    assert scoreboard.paired_bootstrap(base, copy, 1, 0.1)["verdict"] == "within noise"
    shifted = base + 0.6 + rng.normal(0, 0.3, 40)
    assert scoreboard.paired_bootstrap(base, shifted, 1, 0.1)["verdict"] == "better"
    assert scoreboard.paired_bootstrap(base, shifted, -1, 0.1)["verdict"] == "worse"
    # A real but tiny difference below the noise floor is still noise.
    tiny = base + 0.03 + rng.normal(0, 0.005, 40)
    assert scoreboard.paired_bootstrap(base, tiny, 1, 0.1)["verdict"] == "within noise"
    assert scoreboard.paired_bootstrap([1, np.nan], [2, np.nan])["verdict"] == "no data"


def test_make_reference_copies_planes_and_relabels(tmp_path):
    folder = tmp_path / "run" / "exp" / "arm" / "splat"
    folder.mkdir(parents=True)
    value = reflectors()
    value["planes"].append([1.0, 0.0, 0.0, 2.0])
    value["axes"].append([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    value["bounds"].append([0.0, 1.0, 0.0, 1.0])
    value["kinds"].append("windowpane")
    value["opaque"].append(False)
    (folder / "scene.reflectors.json").write_text(json.dumps(value))
    out = tmp_path / "ref.json"

    made = scoreboard.make_reference(tmp_path / "run", "arm", out, [1, 0], {1: "doorway"}, {0})

    assert made["kinds"] == ["doorway", "mirror"]
    assert made["labels"] == ["unchecked", "checked"]
    assert made["planes"][1] == value["planes"][0] and made["bounds"][1] == BOUNDS
    loaded = scoreboard.load_reference(out, "cpu")
    assert loaded["opaque"].tolist() == [False, True]
    assert math.isclose(loaded["tau"], value["tau"])
    assert scoreboard.load_reference(tmp_path / "missing.json", "cpu") is None
