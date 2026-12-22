"""Local floor heights, walk grid, outline, collider and start view (src/bundle/navigation.py).

Real computations on synthetic meshes in the floor frame (metres, z up). The main scene is a
20 m x 3 m corridor whose floor rises 0.8 m from x = 0 to x = 20 (vertical capture drift), walked
along its centre line with the phone 1.5 m above the local floor.
"""

import base64

import numpy as np
import pytest
from scipy import ndimage

from src.bundle.navigation import (
    NavigationSettings,
    collider_mesh,
    floor_at,
    floor_record,
    navigation,
    outline,
    start_view,
    triangle_normals_z,
)

RISE = 0.04  # metres of floor height per metre along x


def floor_z(x):
    return RISE * np.asarray(x, float)


def plane(x0, x1, y0, y1, step=0.1, height=floor_z, skip=None):
    """Up-facing triangulated floor over a rectangle; ``skip(x, y)`` leaves out cells (holes)."""
    xs = np.arange(x0, x1 + 1e-9, step)
    ys = np.arange(y0, y1 + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys)
    vertices = np.column_stack([gx.ravel(), gy.ravel(), height(gx.ravel())])
    faces = []
    n = len(xs)
    for j in range(len(ys) - 1):
        for i in range(n - 1):
            if skip is not None and skip(xs[i] + step / 2, ys[j] + step / 2):
                continue
            a = j * n + i
            faces += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    return vertices, np.asarray(faces, np.int64)


def wall(x0, y0, x1, y1, bottom, top, step=0.1):
    """Vertical wall from (x0, y0) to (x1, y1), between heights bottom and top above the floor."""
    length = np.hypot(x1 - x0, y1 - y0)
    s = np.linspace(0, 1, max(2, int(np.ceil(length / step)) + 1))
    h = np.linspace(0, 1, max(2, int(np.ceil((top - bottom) / step)) + 1))
    gs, gh = np.meshgrid(s, h)
    x = x0 + gs * (x1 - x0)
    y = y0 + gs * (y1 - y0)
    z = floor_z(x) + bottom + gh * (top - bottom)
    vertices = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    n = len(s)
    faces = []
    for j in range(len(h) - 1):
        for i in range(n - 1):
            a = j * n + i
            faces += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    return vertices, np.asarray(faces, np.int64)


def merge(*parts):
    vertices, faces, offset = [], [], 0
    for v, f in parts:
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.concatenate(vertices), np.concatenate(faces)


def corridor_walk(x0=0.5, x1=19.5, y=1.5, step=0.3, eye=1.5):
    x = np.arange(x0, x1 + 1e-9, step)
    return np.column_stack([x, np.full_like(x, y), floor_z(x) + eye])


def cell_of(grid, xy):
    ix, iy = np.floor((np.asarray(xy)[:2] - grid["origin"]) / grid["cell"]).astype(int)
    return iy, ix


def corridor_scene(skip=None):
    return merge(
        plane(0, 20, 0, 3, skip=skip),
        wall(0, 0, 20, 0, 0, 2.6),
        wall(0, 3, 20, 3, 0, 2.6),
    )


def test_local_floor_follows_drift_and_supports_the_whole_corridor():
    vertices, faces = corridor_scene()
    cameras = corridor_walk()
    grid = navigation(vertices, faces, cameras, 0.1)

    # The camera floors and the grid's floor heights follow the rising floor.
    np.testing.assert_allclose(grid["camera_floor"], floor_z(cameras[:, 0]), atol=0.05)
    np.testing.assert_allclose(floor_at(grid, cameras), floor_z(cameras[:, 0]), atol=0.05)
    assert grid["eye_height"] == pytest.approx(1.5, abs=0.05)

    # Floor support is measured from the local floor: the far end (0.8 m up) is walkable too,
    # which a single plane with a +/-0.3 m band would lose. Walls keep the body radius off.
    for x in (1.0, 10.0, 19.0):
        iy, ix = cell_of(grid, [x, 1.5])
        assert grid["walk"][iy, ix]
    rows = [cell_of(grid, [10.0, y])[0] for y in (0.1, 2.9)]
    _, ix = cell_of(grid, [10.0, 0])
    assert not grid["walk"][rows[0], ix] and not grid["walk"][rows[1], ix]
    _, count = ndimage.label(grid["walk"], structure=np.ones((3, 3)))
    assert count == 1


def test_obstacle_is_measured_from_the_local_floor():
    # A 0.6 m high box sitting on the raised end of the floor (absolute z 0.7 to 1.3).
    box = wall(15.0, 0.8, 15.0, 2.2, 0.0, 0.6)
    vertices, faces = merge(corridor_scene(), box)
    cameras = corridor_walk(x1=14.0)
    grid = navigation(vertices, faces, cameras, 0.1)
    iy, ix = cell_of(grid, [15.0, 1.0])
    assert not grid["walk"][iy, ix]


def test_walk_grid_joins_the_path_across_holes_and_drops_specks():
    # A 1 m strip of missing floor across the corridor, and a separate floor patch nearby.
    hole = lambda x, y: 9.0 < x < 10.0  # noqa: E731
    vertices, faces = merge(corridor_scene(skip=hole), plane(0, 3, 6, 9))
    cameras = corridor_walk()
    grid = navigation(vertices, faces, cameras, 0.1)
    _, count = ndimage.label(grid["walk"], structure=np.ones((3, 3)))
    assert count == 1
    for camera in cameras:
        assert grid["walk"][cell_of(grid, camera)]
    iy, ix = cell_of(grid, [1.5, 7.5])
    assert not grid["walk"][iy, ix], "the separate patch is not part of the walk grid"


def test_separate_capture_pieces_are_bridged_into_one_component():
    # Two floors 3 m apart; the capture jumps between them (a tracking jump, not walked).
    vertices, faces = merge(plane(0, 4, 0, 3), plane(7, 11, 0, 3))
    cameras = np.array([[1.0, 1.5, 1.5 + floor_z(1.0)], [9.0, 1.5, 1.5 + floor_z(9.0)]])
    grid = navigation(vertices, faces, cameras, 0.1)
    _, count = ndimage.label(grid["walk"], structure=np.ones((3, 3)))
    assert count == 1 and int(grid["bridges"]) == 1


def test_camera_height_gives_the_floor_where_the_mesh_has_none():
    # Floor mesh only for x < 10; the walk carries on to x = 19.5 over no mesh at all.
    vertices, faces = merge(plane(0, 10, 0, 3), wall(0, 0, 20, 0, 0, 2.6))
    cameras = corridor_walk()
    grid = navigation(vertices, faces, cameras, 0.1)
    beyond = cameras[:, 0] > 11
    assert np.isnan(grid["camera_floor"][beyond]).all()
    np.testing.assert_allclose(
        floor_at(grid, cameras[beyond]), floor_z(cameras[beyond, 0]), atol=0.1
    )
    for camera in cameras[beyond]:
        assert grid["walk"][cell_of(grid, camera)]


def test_outline_fills_holes_and_grows_by_the_margin():
    walk = np.zeros((60, 60), bool)
    walk[20:40, 20:40] = True
    walk[28:32, 28:32] = False
    area = outline(walk, 0.1, 1.2)
    assert area[28:32, 28:32].all()
    assert area[30, 20 - 12] and not area[30, 20 - 13]


def test_floor_record_round_trips_centimetres():
    grid = {"floor": np.array([[0.0, 0.123], [-0.5, 1.07]], np.float32), "floor_smoothing_m": 1.5}
    record = floor_record(grid)
    decoded = np.frombuffer(base64.b64decode(record["b64"]), "<i2").reshape(2, 2) / 100
    np.testing.assert_allclose(decoded, grid["floor"], atol=0.006)
    assert record["encoding"] == "int16-le-base64" and record["smoothing_m"] == 1.5


def test_collider_clears_the_path_fills_floor_holes_and_respects_the_budget():
    hole = lambda x, y: 9.0 < x < 10.0  # noqa: E731
    ghost = wall(5.0, 0.5, 5.0, 2.5, 0.2, 2.2)  # a spurious surface across the walked path
    side = wall(12.0, 0.2, 12.0, 0.9, 0.2, 2.2)  # a real cabinet 0.6 m from the path
    vertices, faces = merge(corridor_scene(skip=hole), ghost, side)
    cameras = corridor_walk()
    settings = NavigationSettings(collider_max_triangles=12_000)
    grid = navigation(vertices, faces, cameras, 0.1, settings)
    out_vertices, out_faces, stats = collider_mesh(vertices, faces, grid, cameras, settings)

    assert len(out_faces) <= 12_000 and stats["triangles"] == len(out_faces)
    assert stats["corridor_removed"] > 0 and stats["floor_quad_cells"] > 0
    triangles = out_vertices[out_faces]
    centre = triangles.mean(axis=1)
    height = centre[:, 2] - floor_z(centre[:, 0])
    # Nothing at body height within 0.25 m of the path; the cabinet beside it is kept.
    on_path = (np.abs(centre[:, 1] - 1.5) < 0.2) & (height > 0.35) & (height < 1.9)
    assert not on_path.any()
    assert ((np.abs(centre[:, 0] - 12.0) < 0.1) & (centre[:, 1] < 0.9) & (height > 0.5)).any()
    # The floor hole is covered by up-facing quads at the local floor.
    in_hole = (centre[:, 0] > 9.05) & (centre[:, 0] < 9.95) & (np.abs(height) < 0.05)
    in_hole &= (centre[:, 1] > 0.3) & (centre[:, 1] < 2.7)  # not the walls' bottom rows
    assert in_hole.sum() > 0
    assert (triangle_normals_z(triangles[in_hole]) > 0.99).all()


def test_start_view_is_on_the_grid_facing_along_the_path():
    vertices, faces = corridor_scene()
    cameras = corridor_walk()
    grid = navigation(vertices, faces, cameras, 0.1)
    # Viewer frame: (x, z, -y) / 1.5, as geometry.estimate_frame writes it.
    viewer_from_floor = np.eye(4)
    viewer_from_floor[:3, :3] = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) / 1.5
    start = start_view(grid, cameras, viewer_from_floor.reshape(-1).tolist())
    assert grid["walk"][cell_of(grid, start["xy_m"])]
    assert grid["clear"][cell_of(grid, start["xy_m"])] * 0.1 >= 0.3
    x = start["xy_m"][0]
    assert start["position"][1] * 1.5 == pytest.approx(floor_z(x) + start["eye_height_m"], abs=0.05)
    np.testing.assert_allclose(start["look"], [1, 0, 0], atol=1e-6)


def test_settings_reject_unknown_and_invalid_values():
    with pytest.raises(ValueError, match="Unknown"):
        NavigationSettings.from_config({"path_width": 1})
    with pytest.raises(ValueError, match="positive"):
        NavigationSettings.from_config({"path_radius_m": -1})
    with pytest.raises(ValueError, match="integer"):
        NavigationSettings.from_config({"collider_max_triangles": 1.5})
    assert NavigationSettings.from_config({"path_radius_m": 0.5}).path_radius_m == 0.5
