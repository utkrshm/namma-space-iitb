"""Tests of `spacegen.mesh` on synthetic scenes with known geometry (CPU, seeded)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import trimesh

from spacegen.contracts import Camera
from spacegen.mesh import (
    FloorTransform,
    View,
    VolumeBox,
    ceiling_check,
    cluster_vertices,
    compare_grids,
    decimate_to,
    depth_agreement,
    extract_surface,
    floor_check,
    floor_layers,
    fuse_tsdf,
    mesh_evidence,
    mesh_navgrid,
    rasterize_depth,
    volume_box,
    wall_layers,
)
from spacegen.mesh.checks import split_layers
from spacegen.mesh.volume import observed_cubes

IDENTITY = FloorTransform(np.eye(3), np.zeros(3), 1.0)


def plane_mesh(size_x: float, size_y: float, step: float, z: float = 0.0):
    """Grid triangulation of the rectangle [0, size_x] × [0, size_y] at height z, facing up."""
    xs = np.arange(0, size_x + 1e-9, step)
    ys = np.arange(0, size_y + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    vertices = np.stack((gx.ravel(), gy.ravel(), np.full(gx.size, z)), 1)
    ny = len(ys)
    faces = []
    for i in range(len(xs) - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            faces += [(a, b, c), (a, c, d)]
    normals = np.tile([0.0, 0.0, 1.0], (len(vertices), 1))
    return vertices, np.array(faces, np.int64), normals


def looking_down_x(width=64, height=48, focal=40.0, centre=(0.0, 0.5, 0.5)) -> Camera:
    """A camera at ``centre`` looking along +x (camera z = world x, camera x = −world y,
    camera y = −world z)."""
    rotation = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    w2c = np.eye(4)
    w2c[:3, :3] = rotation
    w2c[:3, 3] = -rotation @ np.asarray(centre)
    k = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    return Camera("c", width, height, k, w2c)


# ------------------------------------------------------------------------------ volume


def test_marching_cubes_skips_the_unobserved_side():
    voxel, trunc, n = 0.02, 0.06, 32
    box = VolumeBox(np.zeros(3), (n, n, n), voxel)
    x = box.centres(0)
    sdf = 0.305 - x  # a wall at x = 0.305, free space at smaller x
    tsdf = np.broadcast_to(np.clip(sdf, -trunc, trunc)[:, None, None], (n, n, n)).astype(np.float32)
    weight = np.broadcast_to((sdf > -trunc)[:, None, None], (n, n, n)).astype(np.float32)

    vertices, faces, normals = extract_surface(tsdf.copy(), weight.copy(), box)

    assert len(faces) > 0
    assert np.allclose(vertices[:, 0], 0.305, atol=1e-6)  # no ghost sheet behind the wall
    assert np.allclose(normals.mean(0), [-1, 0, 0], atol=1e-6)
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    assert (np.cross(b - a, c - a)[:, 0] < 0).all()  # winding agrees with the normals


def test_observed_cubes_needs_all_corners():
    weight = np.ones((4, 4, 4), np.float32)
    weight[2, 2, 2] = 0
    cubes = observed_cubes(weight)
    assert not cubes[1, 1, 1] and not cubes[2, 2, 2] and cubes[0, 0, 0]
    assert not cubes[-1].any() and not cubes[:, -1].any() and not cubes[:, :, -1].any()


def test_volume_box_ignores_floaters_and_keeps_the_camera_margin():
    rng = np.random.default_rng(0)
    cameras = rng.uniform([-1, -1, 1.4], [1, 1, 1.6], (50, 3))
    room = rng.uniform([-3, -2.5, 0], [3, 2.5, 2.8], (20000, 3))
    floaters = rng.uniform(-40, 40, (30, 3))
    box, info = volume_box(cameras, np.concatenate((room, floaters)), voxel=0.05, margin=2.5)

    assert np.all(box.low[:2] > -3.5) and np.all(box.high[:2] < 3.5)  # floaters ignored
    assert box.low[0] < -2.9 and box.high[0] > 2.9  # the room fits
    assert box.low[2] == pytest.approx(-0.25) and box.high[2] < 3.3
    assert info["gaussians_inside_share"] > 0.99
    assert np.allclose(np.round(box.low / 0.05), box.low / 0.05)


def test_fusion_places_a_seen_wall_where_it_is():
    camera = looking_down_x()
    wall_x = 2.0
    depth = torch.full((camera.height, camera.width), wall_x)  # z-depth of a plane x = 2
    box = VolumeBox(np.array([1.0, -0.5, -0.3]), (75, 50, 40), 0.02)

    tsdf, weight = fuse_tsdf([View(camera, depth)], IDENTITY, box, trunc=0.06, device="cpu")
    vertices, faces, _ = extract_surface(tsdf, weight, box)

    assert len(faces) > 100
    assert np.abs(vertices[:, 0] - wall_x).max() < 0.011
    assert weight[box.shape[0] - 1].max() == 0  # far behind the wall: never updated


# ------------------------------------------------------------------------------ raster


def test_rasterized_depth_of_a_tilted_plane_matches_the_ray_cast():
    camera = looking_down_x()
    square, faces, _ = plane_mesh(4.0, 4.0, 0.1)
    # The plane X = 1.5 + 0.25 Y, Y and Z in [−1.5, 2.5], seen by a camera at (0, .5, .5).
    y, z = square[:, 0] - 1.5, square[:, 1] - 1.5
    points = np.stack((1.5 + 0.25 * y, y, z), 1)
    w2c = camera.world_to_camera
    local = points @ w2c[:3, :3].T + w2c[:3, 3]
    depth = rasterize_depth(
        torch.tensor(local),
        torch.tensor(faces),
        torch.tensor(camera.intrinsics),
        camera.width,
        camera.height,
    ).numpy()

    assert (depth > 0).all()
    # Pixel u looks along camera x = d·z with d = (u − cx) / f; world X = z, Y = 0.5 − d·z,
    # so z = 1.5 + 0.25 (0.5 − d·z), i.e. z = 1.625 / (1 + 0.25 d).
    k = camera.intrinsics
    d = (np.arange(camera.width) - k[0, 2]) / k[0, 0]
    expected = np.broadcast_to(1.625 / (1 + 0.25 * d), depth.shape)
    assert np.allclose(depth, expected, rtol=1e-4)


def test_rasterizer_keeps_the_nearest_surface():
    camera = looking_down_x()
    near_v, near_f, _ = plane_mesh(0.4, 0.4, 0.1)
    far_v, far_f, _ = plane_mesh(8.0, 8.0, 0.5)
    near = np.stack((np.full(len(near_v), 1.0), near_v[:, 0] + 0.3, near_v[:, 1] + 0.3), 1)
    far = np.stack((np.full(len(far_v), 3.0), far_v[:, 0] - 3.5, far_v[:, 1] - 3.5), 1)
    points = np.concatenate((far, near))
    faces = np.concatenate((far_f, near_f + len(far)))
    w2c = camera.world_to_camera
    local = points @ w2c[:3, :3].T + w2c[:3, 3]
    depth = rasterize_depth(
        torch.tensor(local),
        torch.tensor(faces),
        torch.tensor(camera.intrinsics),
        64,
        48,
        budget=500,
    ).numpy()

    assert set(np.unique(np.round(depth, 6))) == {1.0, 3.0}
    assert depth[24, 32] == pytest.approx(1.0)  # the centre ray (Y = Z = 0.5) hits the near square
    assert depth[0, 0] == pytest.approx(3.0)


# ------------------------------------------------------------------------------ checks


def test_depth_agreement_counts():
    splat = np.array([[1.0, 2.0], [4.0, 0.0]])
    mesh = np.array([[1.02, 2.4], [0.0, 3.0]])
    result = depth_agreement(mesh, splat)
    assert result["pixels"] == 2 and result["coverage"] == pytest.approx(2 / 3)
    assert result["within"] == pytest.approx(0.5)
    assert result["median_rel"] == pytest.approx((0.02 + 0.2) / 2)


def test_floor_and_ceiling_checks():
    rng = np.random.default_rng(1)
    floor_v, floor_f, floor_n = plane_mesh(3.0, 3.0, 0.05)
    floor_v[:, 2] = rng.normal(0, 0.005, len(floor_v))
    ceil_v, ceil_f, ceil_n = plane_mesh(3.0, 3.0, 0.05, z=2.7)
    ceil_f = ceil_f[:, ::-1]
    vertices = np.concatenate((floor_v, ceil_v))
    faces = np.concatenate((floor_f, ceil_f + len(floor_v)))
    normals = np.concatenate((floor_n, -ceil_n))

    floor = floor_check(vertices, normals, faces)
    ceiling = ceiling_check(vertices, normals, faces)

    assert floor["vertex_share_within"] > 0.99 and abs(floor["median_z_m"]) < 0.002
    assert floor["area_m2"] == pytest.approx(9.0, rel=0.02)  # the 5 mm noise tilts the faces
    assert ceiling["height_m"] == pytest.approx(2.7, abs=0.03)
    assert ceiling["area_share_within_10cm"] == pytest.approx(1.0)


def test_split_layers_one_or_two():
    rng = np.random.default_rng(2)
    one = rng.normal(0.0, 0.004, 400)
    two = np.concatenate((rng.normal(0.0, 0.004, 300), rng.normal(0.07, 0.004, 200)))
    assert split_layers(one) is None
    _, low, high = split_layers(two)
    assert low == pytest.approx(0.0, abs=0.003) and high == pytest.approx(0.07, abs=0.003)


def test_wall_layers_measures_a_doubled_wall():
    rng = np.random.default_rng(3)

    def wall(normal_axis, offset, along, facing, count=6000):
        t = rng.uniform(*along, count)
        z = rng.uniform(1.9, 2.5, count)
        o = offset + rng.normal(0, 0.003, count)
        p = np.stack((o, t, z), 1) if normal_axis == 0 else np.stack((t, o, z), 1)
        n = np.zeros((count, 3))
        n[:, normal_axis] = facing
        return p, n

    parts = [
        wall(0, 0.0, (0, 3), 1.0),  # x = 0 wall facing +x ...
        wall(0, 0.08, (0, 3), 1.0),  # ... and a copy 8 cm in front, same facing
        wall(1, 3.0, (0, 4), -1.0),  # a single wall y = 3 facing −y
    ]
    vertices = np.concatenate([p for p, _ in parts])
    normals = np.concatenate([n for _, n in parts])

    result = wall_layers(vertices, normals, (1.9, 2.5))

    assert sorted(result["directions_deg"]) == pytest.approx([0.0, 90.0], abs=0.2)
    doubled = [w for w in result["walls"] if w["strips_two_layers"] > 0]
    single = [w for w in result["walls"] if w["strips_two_layers"] == 0]
    assert len(doubled) == 1 and len(single) == 1
    assert doubled[0]["separation_median_m"] == pytest.approx(0.08, abs=0.005)
    assert result["facing_same"] == result["strips_two_layers"] and result["facing_opposite"] == 0
    assert result["single_layer_tilt_median_deg"] < 1.0  # the walls are vertical


# ------------------------------------------------------------------------------ simplify


def test_clustering_keeps_a_plane_flat_and_reaches_the_target():
    vertices, faces, normals = plane_mesh(2.0, 2.0, 0.02)
    colours = np.full((len(vertices), 3), 100, np.uint8)
    v, f, n, c = cluster_vertices(vertices, faces, 0.07, normals, colours)
    assert len(f) < len(faces) / 5
    assert np.allclose(v[:, 2], 0) and np.allclose(n, [0, 0, 1]) and (c == 100).all()
    assert (f[:, 0] != f[:, 1]).all() and (f[:, 1] != f[:, 2]).all() and (f[:, 0] != f[:, 2]).all()
    assert f.max() == len(v) - 1

    target = 3000
    _, f2, _, _, cell = decimate_to(vertices, faces, target, normals, colours)
    assert 0.8 * target <= len(f2) <= target and cell > 0.02


# ------------------------------------------------------------------------------ nav


def test_mesh_navgrid_blocks_a_box_and_matches_itself():
    floor_v, floor_f, floor_n = plane_mesh(4.0, 4.0, 0.025)
    block = trimesh.creation.box(extents=(0.6, 0.6, 1.0))
    block.apply_translation((2.0, 2.0, 0.5))
    vb, fb = trimesh.remesh.subdivide_to_size(block.vertices, block.faces, 0.03)
    block = trimesh.Trimesh(vb, fb, process=True)
    vertices = np.concatenate((floor_v, block.vertices))
    faces = np.concatenate((floor_f, block.faces + len(floor_v)))
    normals = np.concatenate((floor_n, block.vertex_normals))
    path = np.stack((np.linspace(0.5, 3.5, 30), np.full(30, 0.5)), 1)

    evidence = mesh_evidence(vertices, faces, normals, (0.0, 0.0), (80, 80), 0.05)
    grid = mesh_navgrid(vertices, faces, normals, path, IDENTITY)

    assert evidence["floor_seen"].mean() > 0.95
    assert evidence["obstacle"][40, 40] or evidence["obstacle"][34, 34]  # the block's walls
    assert grid.walkable[grid.cell_of((1.0, 3.0))]  # open floor, away from the block
    assert not grid.walkable[grid.cell_of((2.0, 1.75))]  # inside the inflated block
    assert not grid.walkable[grid.cell_of((2.0, 2.0))]
    same = compare_grids(grid, grid)
    assert same["walkable"]["iou"] == 1.0 and same["walkable"]["mesh_only_m2"] == 0.0


def test_local_floor_follows_a_raised_room():
    low_v, low_f, low_n = plane_mesh(2.0, 2.0, 0.025)
    high_v, high_f, high_n = plane_mesh(2.0, 2.0, 0.025, z=0.12)
    high_v[:, 0] += 2.0  # a second room, its floor 12 cm higher, to the east
    vertices = np.concatenate((low_v, high_v))
    faces = np.concatenate((low_f, high_f + len(low_v)))
    normals = np.concatenate((low_n, high_n))

    local = mesh_evidence(vertices, faces, normals, (0.0, 0.0), (40, 80), 0.05, floor="local")
    frame = mesh_evidence(vertices, faces, normals, (0.0, 0.0), (40, 80), 0.05, floor="frame")

    assert local["floor_seen"][5:35, 5:75].all() and not local["obstacle"].any()
    assert local["floor_height"][20, 60] == pytest.approx(0.12, abs=0.005)
    assert local["floor_height"][20, 20] == pytest.approx(0.0, abs=0.005)
    assert frame["obstacle"][5:35, 45:75].all()  # against z = 0 the raised floor blocks


def test_floor_layers_finds_a_doubled_floor():
    rng = np.random.default_rng(4)
    xy = rng.uniform(0, 2, (8000, 2))
    single = np.c_[xy[:4000], rng.normal(0, 0.003, 4000)]  # x < 2, one layer
    double = np.c_[xy[4000:] + np.array([2.0, 0.0]), np.where(np.arange(4000) % 2, 0.0, 0.04)]
    vertices = np.concatenate((single, double))
    normals = np.tile([0.0, 0.0, 1.0], (len(vertices), 1))

    result = floor_layers(vertices, normals, square=1.0)

    assert result["squares"] == 8 and result["two_layer_share"] == pytest.approx(0.5)
    assert result["separation_median_m"] == pytest.approx(0.04, abs=0.002)
