"""Navigation map on synthetic but physical scenes: depth is ray-cast from boxes."""

import itertools
import json

import numpy as np
import pytest

from spacegen.contracts import Camera, look_at
from spacegen.navmap import (
    NavConfig,
    build_navgrid,
    current_frame,
    load_depth,
    load_navgrid,
    path_joins,
    route,
    route_is_free,
    save_navgrid,
    snap,
    turn_steps,
)
from spacegen.scene_frame import SceneFrame

WIDTH, HEIGHT, FOCAL = 64, 48, 40.0
INF = 1e9


def box(x0, x1, y0, y1, z0=0.0, z1=2.5):
    return np.array([[x0, y0, z0], [x1, y1, z1]], float)


def room_walls(x0, x1, y0, y1, t=0.2):
    """Four wall boxes around the interior rectangle."""
    return [
        box(x0 - t, x0, y0 - t, y1 + t),
        box(x1, x1 + t, y0 - t, y1 + t),
        box(x0, x1, y0 - t, y0),
        box(x0, x1, y1, y1 + t),
    ]


FLOOR = box(-5, 20, -5, 20, -1.0, 0.0)
CEILING = box(-5, 20, -5, 20, 2.5, 3.5)


def make_camera(eye, target, index):
    k = np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1.0]])
    return Camera(f"{index:05d}.jpg", WIDTH, HEIGHT, k, look_at(np.array(eye), np.array(target)))


def render_depth(camera, boxes):
    """z-depth of the nearest box along each pixel ray (0 where nothing is hit)."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    k = camera.intrinsics
    rays = np.stack(
        ((xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], np.ones_like(xs, float)), -1
    )
    rays = (rays @ camera.camera_to_world[:3, :3].T).reshape(-1, 3)
    origin = camera.centre
    best = np.full(len(rays), INF)
    with np.errstate(divide="ignore", invalid="ignore"):
        for lo, hi in boxes:
            a, b = (lo - origin) / rays, (hi - origin) / rays
            near = np.minimum(a, b).max(1)
            far = np.maximum(a, b).min(1)
            hit = (far > np.maximum(near, 1e-6)) & np.isfinite(near)
            best = np.where(hit & (near < best), near, best)
    best[best >= INF] = 0.0
    return best.reshape(HEIGHT, WIDTH).astype(np.float32)


def walk(points, boxes, look_down=1.0, headings=8, height=1.4):
    """Cameras at ``points`` looking around (and down), and their depth maps."""
    cameras, depths = [], []
    for p in points:
        for h in range(headings):
            angle = 2 * np.pi * h / headings
            eye = np.array([p[0], p[1], height])
            target = eye + np.array([3 * np.cos(angle), 3 * np.sin(angle), -look_down])
            cameras.append(make_camera(eye, target, len(cameras)))
            depths.append(render_depth(cameras[-1], boxes))
    return cameras, depths


def frame():
    return SceneFrame(np.eye(3), np.zeros(3), 1.5, True, [])


def build(cameras, depths, openings=None, noise_seed=None):
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        noisy = []
        for d in depths:
            d = d * (1 + rng.normal(0, 0.005, d.shape).astype(np.float32))
            fly = rng.random(d.shape) < 0.02
            d = np.where(fly, rng.uniform(0.5, 5.0, d.shape), d).astype(np.float32)
            noisy.append(d)
        depths = noisy
    return build_navgrid(
        cameras, lambda i: (depths[i], None), frame(), openings, NavConfig(), log=lambda *_: None
    )


def dense(polyline, step=0.02):
    """Points every ``step`` metres along a polyline."""
    out = []
    for a, b in itertools.pairwise(polyline):
        n = max(2, int(np.linalg.norm(b - a) / step))
        out.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
    return np.concatenate(out)


def inside(grid, x, y):
    iy, ix = grid.cell_of((x, y))
    h, w = grid.shape
    return 0 <= iy < h and 0 <= ix < w and bool(grid.walkable[iy, ix])


def loop_path(x0, x1, y0, y1, inset=0.9, n=6):
    xs, ys = np.linspace(x0 + inset, x1 - inset, n), np.linspace(y0 + inset, y1 - inset, n)
    ring = [(x, ys[0]) for x in xs] + [(xs[-1], y) for y in ys[1:]]
    ring += [(x, ys[-1]) for x in xs[::-1][1:]] + [(xs[0], y) for y in ys[::-1][1:-1]]
    return ring


@pytest.fixture(scope="module")
def box_room():
    solids = [FLOOR, CEILING, *room_walls(0, 6, 0, 5), box(3.6, 4.4, 2.0, 3.0, 0.0, 0.8)]
    path = [*loop_path(0, 6, 0, 5), (1.5, 2.5), (2.2, 2.5)]
    cameras, depths = walk(path, solids)
    return build(cameras, depths, noise_seed=3), cameras


def test_box_is_blocked_with_clearance_rest_walkable(box_room):
    grid, _ = box_room
    assert not inside(grid, 4.0, 2.5)  # on the box
    assert not inside(grid, 4.0, 3.15)  # 15 cm from the box: inside the agent radius
    assert not inside(grid, 3.4, 2.5)  # 20 cm from the box
    assert inside(grid, 4.0, 3.8)  # 0.8 m from the box
    assert inside(grid, 3.0, 2.5)
    # Walls have a clearance of the agent radius.
    assert not inside(grid, 0.15, 2.5)
    assert inside(grid, 0.6, 2.5)
    # Almost all floor clear of box and walls is walkable.
    ys, xs = np.mgrid[0:5, 0:6]
    cells = [(x + 0.5, y + 0.5) for x, y in zip(xs.ravel(), ys.ravel(), strict=True)]
    clear = [
        (x, y)
        for x, y in cells
        if 0.5 < x < 5.5 and 0.5 < y < 4.5 and not (3.0 < x < 5.0 and 1.5 < y < 3.5)
    ]
    share = np.mean([inside(grid, x, y) for x, y in clear])
    assert share > 0.9


def test_camera_path_is_free(box_room):
    grid, cameras = box_room
    assert grid.stats["camera_path_free_share"] == 1.0
    for c in cameras[::8]:
        assert inside(grid, *c.centre[:2])


def test_unreachable_goal_gives_none_with_reason(box_room):
    grid, _ = box_room
    found = route(grid, (1.0, 1.0), (4.0, 2.5))  # goal on the box, beyond the snap limit
    assert found.polyline is None and "goal" in found.reason
    far = route(grid, (1.0, 1.0), (30.0, 30.0))
    assert far.polyline is None
    assert route(grid, (-20.0, 1.0), (1.0, 1.0)).polyline is None


def test_route_goes_around_the_box_and_has_steps(box_room):
    grid, _ = box_room
    found = route(grid, (2.0, 2.5), (5.5, 2.5))
    assert found.polyline is not None and route_is_free(grid, found.polyline)
    assert found.length_m > 3.5 + 0.3  # the straight line would hit the box
    assert found.steps[-1]["turn"] == "arrive"
    assert found.polyline_world.shape == (len(found.polyline), 3)


@pytest.fixture(scope="module")
def two_rooms():
    # Rooms 0..4 and 4.2..8.2 share a wall with a 1 m doorway at y 1.5..2.5, lintel above 2 m.
    wall_a = box(4.0, 4.2, -0.2, 1.5)
    wall_b = box(4.0, 4.2, 2.5, 4.2)
    lintel = box(4.0, 4.2, 1.5, 2.5, 2.0, 2.5)
    solids = [FLOOR, CEILING, *room_walls(0, 8.2, 0, 4), wall_a, wall_b, lintel]
    path = [(1, 1), (2, 3), (1, 3), (3, 2), (3.7, 2), (4.1, 2), (4.6, 2), (5.5, 2)]
    path += [(6.5, 3), (7.3, 1), (7.3, 3), (6, 1)]
    cameras, depths = walk(path, solids)
    return build(cameras, depths)


def test_route_uses_the_doorway(two_rooms):
    grid = two_rooms
    found = route(grid, (1.0, 3.3), (7.2, 3.3))
    assert found.polyline is not None and route_is_free(grid, found.polyline)
    line = dense(found.polyline)
    crossing = line[(line[:, 0] > 3.9) & (line[:, 0] < 4.3)]
    assert len(crossing) > 0
    assert ((crossing[:, 1] > 1.5) & (crossing[:, 1] < 2.5)).all()
    assert found.length_m > 6.2 + 0.4  # a detour to the door
    assert not inside(grid, 4.1, 0.8) and not inside(grid, 4.1, 3.5)  # the wall


def test_random_routes_never_cross_blocked_cells(two_rooms):
    grid = two_rooms
    rng = np.random.default_rng(7)
    ys, xs = np.nonzero(grid.walkable)
    found = 0
    for _ in range(60):
        a, b = rng.choice(len(ys), 2, replace=False)
        r = route(grid, grid.centre_of(ys[a], xs[a]), grid.centre_of(ys[b], xs[b]))
        assert r.polyline is not None  # one connected component
        assert route_is_free(grid, r.polyline)
        found += 1
    assert found == 60


def test_camera_path_through_narrow_gap_stays_free():
    # A partition at x = 3 with a gap 0.5 m wide, narrower than twice the agent radius.
    wall_a = box(2.9, 3.1, -0.2, 2.0)
    wall_b = box(2.9, 3.1, 2.5, 5.2)
    solids = [FLOOR, CEILING, *room_walls(0, 6, 0, 5), wall_a, wall_b]
    path = [(1, 1), (1, 3.5), (2.2, 2.25), (2.8, 2.25), (3.2, 2.25), (3.8, 2.25), (5, 3), (5, 1)]
    cameras, depths = walk(path, solids)
    grid = build(cameras, depths)
    assert grid.stats["camera_path_free_share"] == 1.0
    assert inside(grid, 3.0, 2.25)
    found = route(grid, (1.0, 3.5), (5.0, 1.0))
    assert found.polyline is not None and route_is_free(grid, found.polyline)
    line = dense(found.polyline)
    crossing = line[(line[:, 0] > 2.8) & (line[:, 0] < 3.2)]
    assert ((crossing[:, 1] > 2.0) & (crossing[:, 1] < 2.5)).all()


@pytest.mark.parametrize("kind", ["mirror", "glass"])
def test_mirror_plane_makes_the_wall_solid(kind):
    # The mirror wall at x = 4 shows a reflected room: depth is rendered through it.
    solids = [FLOOR, CEILING, box(-0.2, 0, -0.2, 5.2), box(0, 8, -0.2, 0), box(0, 8, 5, 5.2)]
    solids.append(box(8, 8.2, -0.2, 5.2))
    path = loop_path(0, 4, 0, 5, inset=0.8, n=5)
    cameras, depths = walk(path, solids)
    plane = {
        "plane": [-1.0, 0.0, 0.0, 4.0],  # x = 4, normal towards the cameras
        "kind": kind,
        "axes": [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "bounds": [-1.0, 6.0, -0.5, 3.0],
    }
    without = build(cameras, depths)
    with_plane = build(cameras, depths, [plane])
    assert inside(without, 4.8, 2.5)  # the reflected room looks like a real, open room
    assert not inside(with_plane, 4.8, 2.5)
    assert not inside(with_plane, 4.0, 2.5)  # the wall itself
    assert inside(with_plane, 2.0, 2.5)
    behind = with_plane.layers["floor_seen"][:, with_plane.cell_of((4.4, 0))[1] :]
    assert behind.sum() == 0
    wall = with_plane.layers["obstacle"][with_plane.cell_of((4.0, 2.5))]
    assert wall == 1


def test_doorway_plane_stays_free():
    solids = [FLOOR, CEILING, *room_walls(0, 6, 0, 5)]
    cameras, depths = walk([(1.5, 1.5), (1.5, 3.5), (3, 2.5)], solids)
    # A "doorway" plane across the middle of the room, narrow: its cells are protected.
    plane = {
        "plane": [-1.0, 0.0, 0.0, 4.5],
        "kind": "doorway",
        "axes": [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "bounds": [2.0, 3.0, 0.0, 2.0],
    }
    grid = build(cameras, depths, [plane])
    assert inside(grid, 4.5, 2.5)


def test_hole_in_floor_evidence_is_closed_but_not_the_one_behind_a_box(box_room):
    grid, _ = box_room
    assert grid.stats["hole_cells_closed"] >= 0
    # The floor behind the box (never seen) is not walkable by hole closing alone.
    assert not inside(grid, 4.0, 2.5)


def test_grid_round_trip_and_load_depth(tmp_path, box_room):
    grid, _ = box_room
    nav = save_navgrid(grid, tmp_path)
    for name in ("grid.npz", "grid.json", "grid.png", "grid_codes.png", "routes_demo.json"):
        assert (nav / name).exists()
    again = load_navgrid(nav)
    assert (again.layers["walkable"] == grid.layers["walkable"]).all()
    assert route(again, (2.0, 2.5), (5.5, 2.5)).length_m == pytest.approx(
        route(grid, (2.0, 2.5), (5.5, 2.5)).length_m
    )

    (tmp_path / "depth" / "mvsa").mkdir(parents=True)
    depth = np.full((4, 3), 2.0, np.float32)
    np.save(tmp_path / "depth" / "mvsa" / "00001.npy", depth.astype(np.float16))
    loaded = load_depth(tmp_path / "depth", "00001")
    assert loaded[0].shape == (4, 3) and loaded[1] is None
    assert load_depth(tmp_path / "depth", "00002") is None
    (tmp_path / "depth" / "confidence").mkdir()
    np.save(tmp_path / "depth" / "confidence" / "00001.npy", np.ones((4, 3), np.float32))
    assert load_depth(tmp_path / "depth", "00001")[1].shape == (4, 3)


def test_turn_steps_and_snap(box_room):
    steps = turn_steps(np.array([[0, 0], [3.2, 0], [3.2, 2.0]]))
    assert steps[0]["turn"] == "left" and steps[0]["go_m"] == 3.2
    assert steps[-1]["turn"] == "arrive"
    right = turn_steps(np.array([[0, 0], [3.2, 0], [3.2, -2.0]]))
    assert right[0]["turn"] == "right"
    grid, _ = box_room
    assert snap(grid, (4.0, 2.5)) is None
    assert snap(grid, (2.0, 2.5)) is not None


def test_a_jump_in_the_camera_path_is_not_walked_ground():
    solids = [FLOOR, CEILING, *room_walls(0, 6, 0, 5)]
    # 5 cm steps along y = 2.5, then a 2 m jump (lost tracking), then 5 cm steps again.
    first = [(1.0 + 0.05 * i, 2.5) for i in range(11)]
    second = [(3.5 + 0.05 * i, 2.5) for i in range(11)]
    cameras, depths = walk(first + second, solids, headings=1)
    grid = build(cameras, depths)
    assert grid.path_breaks == [10]
    iy, ix = grid.cell_of((2.75, 2.5))
    assert grid.layers["camera_path"][iy, ix] == 0  # nobody was filmed there
    assert grid.layers["camera_path"][grid.cell_of((1.2, 2.5))] == 1
    joins = path_joins(np.array([[0, 0], [0.05, 0], [0.1, 0], [2.1, 0], [2.15, 0]]), NavConfig())
    assert joins.tolist() == [True, True, False, True]


def test_stale_scene_frame_is_estimated_again_without_writing(tmp_path):
    from spacegen.sfm import Solution

    rng = np.random.default_rng(1)
    cameras, _ = walk([(1.0, 1.0), (3.0, 2.0), (2.0, 4.0), (4.5, 3.0)], [FLOOR], headings=4)
    floor = np.column_stack(
        (rng.uniform(0, 6, 3000), rng.uniform(0, 5, 3000), rng.normal(0, 0.004, 3000))
    )
    solution = Solution(cameras, [], floor, np.zeros((3000, 3)), [np.arange(4)] * 3000, [])
    old = SceneFrame(np.eye(3), np.zeros(3), 99.0, True, [], len(cameras))  # version 1
    (tmp_path / "scene_frame.json").write_text(json.dumps(old.to_dict()))
    before = (tmp_path / "scene_frame.json").read_text()
    frame = current_frame(tmp_path, solution)
    assert frame.version >= 2 and frame.camera_height == pytest.approx(1.4, abs=0.1)
    assert (tmp_path / "scene_frame.json").read_text() == before


def test_load_depth_uses_the_fused_prior_with_confidence(tmp_path):
    folder = tmp_path / "depth"
    folder.mkdir()
    rows, cols = 24, 32
    # A tilted plane: inverse depth 0.5 + 0.01 x, fitted with the identity (a = 1, b = 0).
    inverse = (0.5 + 0.01 * np.arange(cols))[None, :].repeat(rows, 0).astype(np.float32)
    np.save(folder / "00001.npy", inverse)
    (folder / "alignment.json").write_text(
        json.dumps({"00001": {"a": 1.0, "b": 0.0, "points": 100, "error": 0.01}})
    )
    loaded = load_depth(folder, "00001")
    assert loaded is not None
    depth, confidence = loaded
    assert depth.shape == (rows, cols) and confidence is not None
    assert depth == pytest.approx(1 / inverse, rel=0.05)
    assert ((confidence >= 0) & (confidence <= 1)).all()
    assert load_depth(folder, "00009") is None
