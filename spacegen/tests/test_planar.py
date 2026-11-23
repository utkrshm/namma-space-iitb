"""CPU tests of the wall, floor and ceiling planes (`spacegen.planar`) on a synthetic room."""

import json

import cv2
import numpy as np
import torch

from spacegen.contracts import Camera, look_at
from spacegen.depth import depth_normals
from spacegen.planar import (
    MONO,
    STEREO,
    Evidence,
    Extent,
    FramePlane,
    WorldPlane,
    WorldSettings,
    planar_priors,
    render_target,
    robust_plane,
    world_surfaces,
)
from spacegen.sfm import Solution

# A 4 × 3 room, 2.5 high, floor at z = 0 (z up). (label code, inward normal, offset).
ROOM = [
    (1, (1.0, 0, 0), 0.0),
    (1, (-1.0, 0, 0), 4.0),
    (1, (0, 1.0, 0), 0.0),
    (1, (0, -1.0, 0), 3.0),
    (2, (0, 0, 1.0), 0.0),
    (3, (0, 0, -1.0), 2.5),
]
# A cupboard against the wall y = 3, labelled as wall: its front is 0.4 nearer.
# (Its front may become a plane of its own; it must not be flattened into the wall.)
BOX = (np.array([1.6, 2.6, 0.0]), np.array([2.4, 3.0, 1.2]))
ROWS, COLUMNS = 60, 80
K = np.array([[50.0, 0, 39.5], [0, 50.0, 29.5], [0, 0, 1]])


def render(camera: Camera):
    """Exact z-depth, label code and room-plane index (−1: cupboard) per pixel."""
    ys, xs = np.mgrid[0:ROWS, 0:COLUMNS]
    rays = np.stack(((xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones(xs.shape)), -1)
    rotation, centre = camera.camera_to_world[:3, :3], camera.camera_to_world[:3, 3]
    directions = rays @ rotation.T
    depth = np.full((ROWS, COLUMNS), np.inf)
    labels = np.zeros((ROWS, COLUMNS), np.uint8)
    which = np.full((ROWS, COLUMNS), -2)
    for k, (code, normal, offset) in enumerate(ROOM):
        normal = np.array(normal)
        with np.errstate(divide="ignore"):
            t = -(centre @ normal + offset) / (directions @ normal)
        hit = (t > 0) & (t < depth)
        depth[hit], labels[hit], which[hit] = t[hit], code, k
    # Cupboard: slab method on the axis-aligned box.
    with np.errstate(divide="ignore", invalid="ignore"):
        low = (BOX[0] - centre) / directions
        high = (BOX[1] - centre) / directions
    near = np.minimum(low, high).max(-1)
    far = np.maximum(low, high).min(-1)
    hit = (near < far) & (near > 0) & (near < depth)
    depth[hit], labels[hit], which[hit] = near[hit], 1, -1
    return depth, labels, which


def make_capture(tmp_path, frames: int = 36):
    """A loop of cameras inside the room, with exact stereo on a third of the frames
    (right half of the image), monocular depth that is off by a per-frame scale and
    bends towards the image sides, and SfM points on the room surfaces."""
    rng = np.random.default_rng(3)
    depth_dir, labels_dir = tmp_path / "depth", tmp_path / "labels"
    (depth_dir / "mvs").mkdir(parents=True)
    labels_dir.mkdir()
    cameras, paths, truth = [], [], {}
    fits = {}
    for f in range(frames):
        angle = 2 * np.pi * f / frames
        eye = np.array([2.0 + 0.5 * np.cos(angle), 1.5 + 0.4 * np.sin(angle), 1.5])
        pitch = -0.35 if f % 2 else 0.45  # alternately towards the floor and the ceiling
        target = eye + np.array([np.cos(angle + 0.3), np.sin(angle + 0.3), pitch])
        camera = Camera(f"{f:05d}.jpg", COLUMNS, ROWS, K, look_at(eye, target))
        depth, labels, which = render(camera)
        stem = f"{f:05d}"
        bend = 1 + 0.03 * ((np.arange(COLUMNS) - K[0, 2]) / K[0, 2]) ** 2
        mono = depth * (1 + 0.04 * np.sin(1.7 * f)) * bend[None]
        np.save(depth_dir / f"{stem}.npy", (1 / mono).astype(np.float32))
        fits[stem] = {"a": 1.0, "b": 0.0}
        if f % 3 == 0:
            stereo = depth * (1 + 0.001 * rng.standard_normal(depth.shape))
            stereo[:, : COLUMNS // 2] = 0
            np.save(depth_dir / "mvs" / f"{stem}.npy", stereo.astype(np.float32))
        cv2.imwrite(str(labels_dir / f"{stem}.png"), labels)
        cameras.append(camera)
        paths.append(tmp_path / "images" / camera.name)
        truth[stem] = (depth, labels, which)
    (depth_dir / "alignment.json").write_text(json.dumps(fits))

    # SfM points on the walls, floor and ceiling (none on the cupboard's side).
    points = []
    for _, normal, offset in ROOM:
        normal = np.array(normal)
        sample = rng.uniform([0, 0, 0], [4, 3, 2.5], (150, 3))
        sample -= np.outer(sample @ normal + offset, normal)
        points.append(sample)
    points = np.concatenate(points)
    views = [np.arange(frames)] * len(points)
    solution = Solution(cameras, paths, points, np.zeros_like(points), views, [{}] * frames)
    return solution, depth_dir, labels_dir, truth


def match(normal, offset):
    """Index of the room plane this plane is (normal within 1°), with its offset error."""
    for k, (_, true_normal, true_offset) in enumerate(ROOM):
        if np.dot(normal, true_normal) > np.cos(np.radians(1)):
            return k, abs(offset - true_offset)
    return None, None


def test_world_planes_recover_the_room_and_render_one_consistent_target(tmp_path):
    solution, depth_dir, labels_dir, truth = make_capture(tmp_path)
    train = list(range(len(solution.cameras)))
    output = tmp_path / "planar"

    summary = planar_priors(
        solution,
        train,
        depth_dir,
        "cpu",
        log=lambda _: None,
        settings=WorldSettings(keep_stereo=0.005),
        output=output,
        labels_dir=labels_dir,
    )
    document = json.loads((output / "planes.json").read_text())

    # One plane per surface, each where the surface is.
    assert summary["mode"] == "world"
    assert summary["planes"] == {"wall": 4, "floor": 1, "ceiling": 1}
    found = sorted(match(p["normal"], p["offset"]) for p in document["planes"])
    assert [k for k, _ in found] == list(range(6))
    assert max(error for _, error in found) < 0.01
    assert np.dot(document["up"], [0, 0, 1]) > np.cos(np.radians(0.5))
    assert summary["rules"]["level"]["fired"] >= 1 and summary["rules"]["vertical"]["fired"] >= 1
    wall = next(p for p in document["planes"] if p["kind"] == "wall")
    assert len(wall["segment"]) == 2 and len(wall["polygon"]) >= 3

    # Every frame's target lies on the room's planes (one target for all frames), the
    # cupboard keeps its own depth, and stereo within 0.5 % of the plane is kept.
    on_plane, cupboard, flattened, kept = [], [], [], 0
    for stem, (depth, _, which) in truth.items():
        with np.load(output / f"{stem}.npz") as target:
            inverse, planar, plane = target["inverse"], target["planar"], target["plane"]
        assert inverse.dtype == np.float32 and plane.dtype == np.int16
        stereo_path = depth_dir / "mvs" / f"{stem}.npy"
        stereo = np.load(stereo_path) if stereo_path.exists() else np.zeros_like(depth)
        exact = planar & (which >= 0) & ~((stereo > 0) & (np.abs(stereo * inverse - 1) < 1e-6))
        kept += int((planar & (stereo > 0)).sum() - (exact & (stereo > 0)).sum())
        on_plane.append(np.abs(depth[exact] * inverse[exact] - 1))
        # The cupboard's pixels keep their own depth, except next to the wall, within the
        # agreement tolerance (4 % for monocular depth).
        front = (which == -1) & planar
        cupboard.append((which == -1).sum())
        flattened.append(np.abs(depth[front] * inverse[front] - 1))
    on_plane = np.concatenate(on_plane)
    assert np.percentile(on_plane, 99) < 0.01 and np.median(on_plane) < 0.002
    flattened = np.concatenate(flattened)
    assert len(flattened) < 0.05 * sum(cupboard) and flattened.max() < 0.06
    assert kept > 0

    # Normals of the stored target are clean (no float16 steps) on a frame without stereo
    # (kept stereo values carry the stereo noise).
    stem = "00001"
    with np.load(output / f"{stem}.npz") as target:
        inverse, planar = target["inverse"], target["planar"]
    camera = solution.cameras[1]
    normals = depth_normals(
        torch.from_numpy(np.where(planar, 1 / np.maximum(inverse, 1e-9), 1).astype(np.float32)),
        torch.tensor(K, dtype=torch.float32),
    ).numpy()
    inner = cv2.erode(planar.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    inner &= truth[stem][2] >= 0
    true_normals = (
        np.array([ROOM[k][1] for k in truth[stem][2][inner]]) @ camera.world_to_camera[:3, :3].T
    )
    angles = np.degrees(np.arccos(np.clip(np.abs((normals[inner] * true_normals).sum(-1)), 0, 1)))
    assert np.median(angles) < 0.5


def test_switching_modes_rewrites_the_folder(tmp_path):
    solution, depth_dir, labels_dir, _ = make_capture(tmp_path, frames=12)
    train = list(range(len(solution.cameras)))
    output = tmp_path / "planar"
    quiet = {"log": lambda _: None, "output": output, "labels_dir": labels_dir}

    planar_priors(solution, train, depth_dir, "cpu", world=True, **quiet)
    summary = planar_priors(solution, train, depth_dir, "cpu", world=False, **quiet)

    assert summary["mode"] == "frame" and not (output / "planes.json").exists()
    with np.load(output / "00000.npz") as target:
        assert target["inverse"].dtype == np.float16 and "plane" not in target


def patch(normal, offset, centre, size, count, rng, noise=0.0, scale=2.0, source=STEREO):
    """Evidence on a square patch of the plane n·x + d = 0 around ``centre``."""
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    u = np.cross(normal, [0, 0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    a, b = rng.uniform(-size / 2, size / 2, (2, count))
    points = np.asarray(centre, float) + np.outer(a, u) + np.outer(b, v)
    points -= np.outer(points @ normal + offset, normal)
    points += np.outer(noise * scale * rng.standard_normal(count), normal)
    return Evidence(
        points.astype(np.float32),
        np.full(count, scale, np.float32),
        np.full(count, source, np.uint8),
        np.full(count, -1, np.int64),
    )


def hypotheses_of(surfaces, rng, frames=4, noise=0.002, source=STEREO):
    """``frames`` hypotheses per surface ``(kind, normal, offset, centre)``, each fitted
    to its own noisy evidence patch; frame numbers ``frames`` × surface + k."""
    hypotheses = []
    for s, (kind, normal, offset, centre) in enumerate(surfaces):
        for f in range(frames):
            evidence = patch(normal, offset, centre, 2.0, 400, rng, noise=noise, source=source)
            fitted, fitted_offset = robust_plane(evidence, np.array(normal, float))
            hypotheses.append(
                FramePlane(kind, frames * s + f, frames * s + f, fitted, fitted_offset, evidence)
            )
    return hypotheses


def test_clustering_keeps_thick_wall_faces_and_separate_rooms_apart():
    rng = np.random.default_rng(5)
    surfaces = [
        (1, (-1.0, 0, 0), 0.0, (0, 1, 1.2)),  # face of a wall at x = 0, seen from x < 0
        (1, (1.0, 0, 0), -0.12, (0.12, 1, 1.2)),  # its other face at x = 0.12, from x > 0
        (1, (-1.0, 0, 0), -3.0, (3, 1, 1.2)),  # a parallel wall of the next room, x = 3
        (1, (-1.0, 0, 0), 0.0, (0, 12, 1.2)),  # same plane as the first, 11 units away
        (2, (0, 0, 1.0), 0.0, (1, 1, 0)),  # the floor
    ]
    hypotheses = hypotheses_of(surfaces, rng)

    planes, _ = world_surfaces(hypotheses, np.array([0, 0, 1.0]), 0.0, WorldSettings())

    groups = sorted(sorted({hypotheses[m].frame // 4 for m in p.members}) for p in planes)
    assert groups == [[0], [1], [2], [3], [4]]


def test_one_wall_from_anchored_and_monocular_fits():
    # Stereo-supported fits of a wall anchor it; monocular fits of the same wall, 4 %
    # off and turned 6°, attach to it instead of making a second wall.
    rng = np.random.default_rng(9)
    anchored = hypotheses_of([(1, (0, -1.0, 0), 3.0, (2, 3, 1.2))], rng, frames=4)
    turned = np.array([np.sin(np.radians(6)), -np.cos(np.radians(6)), 0])
    centre = np.array([2, 3.08, 1.2])
    mono = hypotheses_of(
        [(1, turned, -float(turned @ centre), centre)], rng, frames=6, noise=0.01, source=MONO
    )
    for k, h in enumerate(mono):
        h.frame = h.position = 10 + k

    planes, _ = world_surfaces(anchored + mono, np.array([0, 0, 1.0]), None, WorldSettings())

    assert len(planes) == 1
    assert abs(planes[0].offset - 3.0) < 0.01


def test_regularities_fire_only_when_the_evidence_allows():
    rng = np.random.default_rng(7)
    up = np.array([0, 0, 1.0])

    def wall(yaw_deg, tilt_deg=0.0, distance=2.0):
        yaw, tilt = np.radians(yaw_deg), np.radians(tilt_deg)
        normal = np.array([np.cos(yaw) * np.cos(tilt), np.sin(yaw) * np.cos(tilt), np.sin(tilt)])
        centre = -distance * np.array([np.cos(yaw), np.sin(yaw), 0]) + np.array([0, 0, 1.25])
        return (1, normal, -float(normal @ centre), centre)

    # A rectilinear room: walls within 0.3° of the axes become exactly perpendicular; a
    # wall sloped by 4° stays sloped.
    room = [wall(0, 0.3), wall(90.3), wall(180, -0.2), wall(269.7), wall(45, 4.0, 1.0)]
    hypotheses = hypotheses_of(room, rng, noise=0.003)
    planes, counts = world_surfaces(hypotheses, up, None, WorldSettings())

    walls = sorted((p for p in planes if p.kind == 1), key=lambda p: p.members[0])
    assert len(walls) == 5
    assert counts["manhattan"]["fired"] == 4
    assert abs(walls[1].normal @ walls[0].normal) < 1e-9
    assert "vertical" not in walls[4].rules and abs(walls[4].normal @ up) > np.sin(np.radians(3))

    # Walls at 0°, 60° and 120°: not a Manhattan room, so no wall is turned.
    hypotheses = hypotheses_of([wall(yaw) for yaw in (0, 60, 120)], rng, noise=0.003)
    _, counts = world_surfaces(hypotheses, up, None, WorldSettings())
    assert counts["manhattan"]["tried"] == 0


def test_monocular_points_only_break_ties():
    rng = np.random.default_rng(11)
    trusted = patch((0, 1.0, 0), -2.0, (0, 2, 1.2), 2.0, 300, rng, noise=0.001)
    # Monocular points of the same wall, 3 % too far: they must not move the plane.
    biased = patch((0, 1.0, 0), -2.06, (0, 2.06, 1.2), 2.0, 3000, rng, source=MONO)
    biased.scale[:] = 2.0

    normal, offset = robust_plane(Evidence.join([trusted, biased]), np.array([0, 1.0, 0]))

    assert abs(offset + 2.0) < 0.005
    assert normal @ np.array([0, 1.0, 0]) > np.cos(np.radians(0.5))


def test_agreement_is_strict_on_stereo_and_textured_depth_and_loose_on_blank_walls():
    # One wall at z = 2 straight ahead. The frame's depth is 6 % too far as a whole (a
    # per-frame scale error), and bumps stand out: 8 % on stereo-backed depth and on
    # textured monocular depth (furniture), 6 % on blank monocular depth (a bent wall).
    normal, offset = np.array([0, 0, -1.0]), 2.0
    plane = WorldPlane(
        1,
        normal,
        offset,
        [0],
        patch(normal, offset, (0, 0, 2), 4.0, 8000, np.random.default_rng(1)),
    )
    plane.id = 0
    extent = Extent(plane, np.array([0, -1.0, 0]), WorldSettings())
    rows, columns = ROWS, COLUMNS
    xs = (np.arange(columns) - K[0, 2]) / K[0, 0]
    ys = (np.arange(rows) - K[1, 2]) / K[1, 1]
    rays = np.stack([*np.meshgrid(xs, ys), np.ones((rows, columns))], -1)
    depth = np.full((rows, columns), 2.0 * 1.06, np.float32)
    bump = np.zeros((rows, columns), bool)
    bump[25:35, 10:20] = bump[25:35, 35:45] = bump[25:35, 60:70] = True
    depth[bump] /= np.where(np.arange(columns) >= 53, 1.06, 1.08)[None].repeat(rows, 0)[bump]
    stereo = np.where(np.arange(columns) < 27, depth, 0).astype(np.float32)
    mono = np.where(np.arange(columns) >= 27, depth, 0).astype(np.float32)
    textureless = np.where(np.arange(columns) >= 53, 1.0, 0.0) * np.ones((rows, 1), np.float32)
    labels = np.ones((rows, columns), np.uint8)

    _, planar, _, refused = render_target(
        [plane],
        [extent],
        [0],
        stereo,
        mono,
        labels,
        rays,
        np.eye(4),
        WorldSettings(),
        textureless,
    )

    assert not planar[27:33, 12:18].any() and refused[27:33, 12:18].all()  # stereo relief
    assert not planar[27:33, 37:43].any()  # textured monocular relief
    assert planar[27:33, 62:68].all()  # blank wall (limit 3 % + 5 %): the plane wins
    assert planar[5:20, 5:75].all()  # the rest of the wall, despite the 6 % scale error
