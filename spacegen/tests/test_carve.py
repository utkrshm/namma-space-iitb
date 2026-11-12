"""Mirrors as surfaces: the mirror check, carving the room behind a mirror, the viewer
bake, and a training run on a rendered mirror scene (`spacegen.splat.carve`)."""

import math

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from spacegen.config import SplatConfig
from spacegen.contracts import Camera, look_at
from spacegen.reflectors import mirror_match
from spacegen.splat.model import SH_C0, GaussianModel, load_ply, render_camera

# The mirror: plane y = 0 facing −y (n · x + d = −y), rectangle x ∈ [−0.8, 0.8],
# z ∈ [0.3, 1.7]; the room (a textured floor and the rest of the wall) is at y < 0.
PLANE = [0.0, -1.0, 0.0, 0.0]
AXES = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
BOUNDS = [-0.8, 0.8, 0.3, 1.7]


def reflectors(kind="mirror", opaque=True) -> dict:
    return {
        "planes": [PLANE],
        "tau": 0.03,
        "axes": [AXES],
        "bounds": [BOUNDS],
        "kinds": [kind],
        "opaque": [opaque],
    }


def room_points(rng, count=4000) -> np.ndarray:
    """Points on a cluttered room in front of the mirror: floor, side walls, boxes."""
    floor = np.c_[rng.uniform(-1.5, 1.5, count), rng.uniform(-3, 0, count), np.zeros(count)]
    side = np.c_[
        np.full(count // 2, -1.5), rng.uniform(-3, 0, count // 2), rng.uniform(0, 2, count // 2)
    ]
    boxes = rng.uniform([-1, -2.5, 0], [1, -0.5, 0.8], (count // 2, 3))
    return np.concatenate([floor, side, boxes])


def test_mirror_check_tells_a_mirror_from_a_window():
    rng = np.random.default_rng(3)
    room = room_points(rng)

    # Through a mirror, depth finds the room reflected: points behind the plane at
    # mirrored positions (with some depth noise).
    seen = room[rng.choice(len(room), 400, replace=False)]
    behind_mirror = seen * [1, -1, 1] + rng.normal(0, 0.01, seen.shape)
    mirror_score = mirror_match(behind_mirror, PLANE, room, height_unit=1.4)

    # Through a window, depth finds the street outside: unrelated points behind it.
    outside = np.c_[rng.uniform(-3, 3, 400), rng.uniform(1, 8, 400), rng.uniform(0, 3, 400)]
    window_score = mirror_match(outside, PLANE, room, height_unit=1.4)

    assert mirror_score > 0.5, mirror_score
    assert abs(window_score) < 0.05, window_score
    assert mirror_match(outside[:10], PLANE, room, 1.4) is None


def discs(means, colours, size, normal_axis=2) -> dict:
    """Flat discs (thin along ``normal_axis``) with fixed colours."""
    count = len(means)
    scales = np.full((count, 3), math.log(size))
    scales[:, normal_axis] = math.log(size / 30)
    quats = np.tile([1.0, 0, 0, 0], (count, 1))
    return {
        "means": torch.tensor(means, dtype=torch.float32),
        "scales": torch.tensor(scales, dtype=torch.float32),
        "quats": torch.tensor(quats, dtype=torch.float32),
        "opacities": torch.full((count,), 5.0),
        "sh0": torch.tensor((np.asarray(colours) - 0.5) / SH_C0, dtype=torch.float32)[:, None],
        "shn": torch.zeros((count, 0, 3)),
    }


def mirror_room(f0_logit=12.0, reflect_logit=12.0):
    """A textured floor and wall with a mirror in the wall (a perfect one by default:
    f0 = strength = 1): (model, mirror mask)."""
    from spacegen.splat.reflect import reflectors_from_dict

    rng = np.random.default_rng(0)
    spacing = 0.05
    xs, ys = np.meshgrid(np.arange(-1.5, 1.5, spacing), np.arange(-3, 0, spacing))
    floor_means = np.stack((xs.ravel(), ys.ravel(), np.zeros(xs.size)), 1)
    floor_colours = rng.uniform(0.1, 0.9, (xs.size, 3))
    xs, zs = np.meshgrid(np.arange(-1.5, 1.5, spacing), np.arange(0, 2, spacing))
    wall_means = np.stack((xs.ravel(), np.zeros(xs.size), zs.ravel()), 1)
    in_mirror = (
        (wall_means[:, 0] >= BOUNDS[0])
        & (wall_means[:, 0] <= BOUNDS[1])
        & (wall_means[:, 2] >= BOUNDS[2])
        & (wall_means[:, 2] <= BOUNDS[3])
    )
    checker = ((np.floor(xs * 3) + np.floor(zs * 3)) % 2).ravel()
    wall_colours = np.stack((0.3 + 0.5 * checker, 0.6 - 0.3 * checker, 0.4 * np.ones(xs.size)), 1)
    wall_colours[in_mirror] = 0.02
    floor = discs(floor_means, floor_colours, spacing * 0.7, normal_axis=2)
    wall = discs(wall_means, wall_colours, spacing * 0.7, normal_axis=1)
    tensors = {k: torch.cat((floor[k], wall[k])) for k in floor}
    model = GaussianModel(tensors, 0).cuda()
    model.reflectors = reflectors_from_dict(reflectors(), "cuda")
    model.reflectors["f0"] = torch.full((1,), f0_logit, device="cuda")
    mirror_mask = np.concatenate((np.zeros(len(floor_means), bool), in_mirror))
    logits = torch.where(torch.from_numpy(mirror_mask), reflect_logit, -12.0)[:, None]
    model.params["reflect"] = torch.nn.Parameter(logits.float().cuda())
    return model, mirror_mask


def camera_at(eye, target, size=(160, 120), name="c") -> Camera:
    width, height = size
    focal = 0.8 * width
    k = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    return Camera(
        name, width, height, k, look_at(np.asarray(eye, float), np.asarray(target, float))
    )


def front_cameras(count=30) -> list[Camera]:
    cameras = []
    for number in range(count):
        t = number / (count - 1)
        eye = (-0.9 + 1.8 * t, -2.6 + 0.4 * math.sin(5 * t), 1.1 + 0.2 * math.cos(4 * t))
        target = (0.5 - 1.0 * t, 0.0, 0.8)
        cameras.append(camera_at(eye, target, name=f"{number:03d}"))
    return cameras


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_carver_flags_only_what_is_seen_through_the_mirror():
    from spacegen.splat.carve import Carver
    from spacegen.splat.reflect import reflectors_from_dict

    cameras = front_cameras(10)
    planes = reflectors_from_dict(reflectors(), "cuda")
    carver = Carver(planes, cameras, list(range(10)), "cuda")
    points = torch.tensor(
        [
            [0.0, 1.0, 1.0],  # behind the mirror, straight through it: a reflection
            [0.0, -1.0, 1.0],  # in the room
            [5.0, 1.0, 1.0],  # behind the wall, far to the side: never seen through it
            [0.0, 0.01, 1.0],  # on the mirror (within tau): its surface
        ],
        device="cuda",
    )
    tensors = discs(points.cpu().numpy(), np.full((4, 3), 0.5), 0.05)
    found = carver.virtual(GaussianModel(tensors, 0).cuda())
    assert found.tolist() == [True, False, False, False]

    # A camera in the room behind the wall that looks at the point keeps it.
    behind = camera_at((0.0, 3.0, 1.0), (0.0, 0.0, 1.0), name="far")
    carver = Carver(planes, [*cameras, behind], list(range(11)), "cuda")
    assert carver.virtual(GaussianModel(tensors, 0).cuda()).tolist() == [False] * 4

    # ... but not when a wall between them hides it from that camera.
    wall = discs(np.array([[0.0, 2.0, 1.0]]), np.full((1, 3), 0.5), 1.0, normal_axis=1)
    walled = GaussianModel({k: torch.cat((tensors[k], wall[k])) for k in tensors}, 0).cuda()
    assert carver.virtual(walled).tolist() == [True, False, False, False, False]

    # A camera behind another mirror's plane does not keep what this mirror shows.
    other = reflectors()
    other["planes"].append([-1.0, 0.0, 0.0, 2.0])  # x = 2, facing the room
    other["axes"].append([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    other["bounds"].append([-1.0, 1.0, 0.0, 2.0])
    other["kinds"].append("mirror")
    other["opaque"].append(True)
    two = reflectors_from_dict(other, "cuda")
    side = camera_at((3.0, -1.0, 1.0), (0.0, 1.0, 1.0), name="side")  # behind x = 2 only
    carver = Carver(two, [*cameras, side], list(range(11)), "cuda")
    assert carver.virtual(GaussianModel(tensors, 0).cuda()).tolist()[:2] == [True, False]

    # A see-through window is never carved.
    window = reflectors_from_dict(reflectors("windowpane", opaque=False), "cuda")
    assert (
        not Carver(window, cameras, list(range(10)), "cuda")
        .virtual(GaussianModel(tensors, 0).cuda())
        .any()
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_viewer_bake_matches_the_reflection_layer(tmp_path):
    from spacegen.splat.carve import bake_reflections
    from spacegen.splat.model import save_ply

    # A partial mirror (f0 = 0.5, strength ≈ 0.88): f0 applied twice would show as a
    # reflection half as bright; with f0 = strength = 1 that error is invisible.
    model, _ = mirror_room(f0_logit=0.0, reflect_logit=2.0)
    cameras = front_cameras(6)
    eyes = torch.tensor(np.stack([c.centre for c in cameras]), dtype=torch.float32, device="cuda")
    baked = bake_reflections(model, eyes)
    assert "reflect" not in baked.params and baked.reflectors is None
    assert int(baked.extras["virtual"].sum()) > 0
    save_ply(tmp_path / "viewer.ply", baked)
    loaded = load_ply(tmp_path / "viewer.ply")
    assert torch.equal(loaded.extras["virtual"], baked.extras["virtual"])

    def soft(image):  # the reflection pass renders at half resolution
        return F.avg_pool2d(image.permute(2, 0, 1)[None], 4)[0]

    errors, without = [], []
    plain = GaussianModel({k: v for k, v in model.params.items() if k != "reflect"}, 0)
    for camera in cameras[1::2]:
        with torch.no_grad():
            layer = soft(render_camera(model, camera)[0])
            dark = soft(render_camera(plain, camera)[0])
            bake = soft(render_camera(baked, camera)[0])
        # Only where the reflection shows (elsewhere both models are the same).
        shows = (layer - dark).abs().amax(0) > 0.05
        errors.append(float((bake - layer).abs()[:, shows].mean()))
        without.append(float((dark - layer).abs()[:, shows].mean()))
    # The bake drops view-dependent colour and renders at full resolution where the
    # layer renders at half; without it the mirror is black.
    assert max(errors) < 0.3 * min(without), (errors, without)


def write_images(model, cameras, folder) -> list:
    paths = []
    for camera in cameras:
        with torch.no_grad():
            rgb = render_camera(model, camera)[0]
        path = folder / f"{camera.name}.png"
        cv2.imwrite(str(path), (rgb.clamp(0, 1) * 255).round().byte().cpu().numpy()[..., ::-1])
        paths.append(path)
    return paths


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_carving_puts_the_mirror_at_its_wall(tmp_path):
    """Images of a room with a mirror; trained with carving, the mirror renders at the
    wall's depth and nothing is left behind it. Without carving, the room behind it grows."""
    from spacegen.splat.carve import Carver
    from spacegen.splat.reflect import reflectors_from_dict
    from spacegen.splat.train import train_splat

    truth, _ = mirror_room()
    cameras = front_cameras(30)
    paths = write_images(truth, cameras, tmp_path)
    rng = np.random.default_rng(1)
    # Sparse "SfM" points: the room, plus reflections triangulated behind the mirror.
    means = truth.params["means"].detach().cpu().numpy()
    room = means[rng.choice(len(means), 600, replace=False)]
    floor = means[means[:, 2] < 0.01]
    ghosts = floor[rng.choice(len(floor), 200, replace=False)] * [1, -1, 1]
    points = np.concatenate((room, ghosts)).astype(np.float32)
    colours = np.full((len(points), 3), 0.5, np.float32)
    train = [i for i in range(30) if i % 5]
    val = [i for i in range(30) if i % 5 == 0]

    results = {}
    for carve in (False, True):
        config = SplatConfig(
            steps=2000,
            sh_degree=0,
            max_gaussians=30_000,
            resolution_schedule=((0, 1),),
            holdout_every=0,
            pose_refinement=False,
            appearance=False,
            depth_prior_weight=0.0,
            refine_stop=1600,
            evaluate_every=10**9,
            checkpoint_every=10**9,
            log_every=1000,
            carve_reflections=carve,
            mirror_seeds=1500,
        )
        output = tmp_path / f"carve_{carve}"
        metrics = train_splat(
            cameras,
            paths,
            points,
            colours,
            output,
            config,
            train_indices=train,
            val_indices=val,
            reflectors=reflectors(),
            log=lambda _: None,
        )
        model = load_ply(output / "scene.ply")
        carver = Carver(model.reflectors, cameras, train, "cuda")
        # Rendered depth over the mirror, against the wall's depth (plane y = 0).
        errors = []
        for index in val:
            camera = cameras[index]
            with torch.no_grad():
                _, depth, _, _ = render_camera(model, camera)
                wall_only = GaussianModel(
                    {k: v for k, v in truth.params.items() if k != "reflect"}, 0
                )
                truth_depth = render_camera(wall_only, camera)[1]
            plane = reflectors_from_dict(reflectors(), "cuda")
            mask = _mirror_pixels(camera, plane)
            errors.append(((depth - truth_depth).abs() / truth_depth)[mask])
        error = torch.cat(errors)
        results[carve] = {
            "psnr": metrics["val"]["psnr"],
            "behind": int(carver.virtual(model).sum()),
            "on_wall": float((error < 0.05).float().mean()),
        }
    plain, carved = results[False], results[True]
    # Without carving the mirror is a window onto a room behind the wall.
    assert plain["on_wall"] < 0.5, results
    # With it, the mirror is a surface at the wall and nothing lies behind it...
    assert carved["on_wall"] > 0.9, results
    assert carved["behind"] == 0, results
    # ...and the images are still reproduced.
    assert carved["psnr"] > 24 and carved["psnr"] > plain["psnr"] - 1.0, results
    assert (tmp_path / "carve_True" / "scene_viewer.ply").exists()


def _mirror_pixels(camera: Camera, planes: dict) -> torch.Tensor:
    """[H,W] bool: pixels whose ray hits the mirror rectangle."""
    k = torch.tensor(camera.intrinsics, dtype=torch.float32, device="cuda")
    to_world = torch.tensor(camera.camera_to_world, dtype=torch.float32, device="cuda")
    ys, xs = torch.meshgrid(
        torch.arange(camera.height, device="cuda", dtype=torch.float32),
        torch.arange(camera.width, device="cuda", dtype=torch.float32),
        indexing="ij",
    )
    rays = torch.stack(
        ((xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], torch.ones_like(xs)), -1
    )
    rays = rays @ to_world[:3, :3].T
    centre = to_world[:3, 3]
    plane = planes["planes"][0]
    t = -(centre @ plane[:3] + plane[3]) / (rays @ plane[:3])
    hit = centre + t[..., None] * rays
    u, v = hit @ planes["axes"][0, 0], hit @ planes["axes"][0, 1]
    bounds = planes["bounds"][0]
    # Stay a little inside the rectangle: its edge pixels blend wall and mirror.
    margin = 0.05
    return (
        (t > 0)
        & (u > bounds[0] + margin)
        & (u < bounds[1] - margin)
        & (v > bounds[2] + margin)
        & (v < bounds[3] - margin)
    )


def test_only_a_confirmed_mirror_starts_as_a_strong_reflector():
    from spacegen.splat.carve import start_mirror_f0
    from spacegen.splat.reflect import INITIAL_F0, make_reflectors

    reflectors = make_reflectors(
        [PLANE, PLANE], 0.03, "cpu", kinds=["mirror", "mirror"], opaque=[True, False]
    )
    start_mirror_f0(reflectors, 0.8)
    f0 = torch.sigmoid(reflectors["f0"]).tolist()
    assert f0[0] == pytest.approx(0.8) and f0[1] == pytest.approx(INITIAL_F0)
