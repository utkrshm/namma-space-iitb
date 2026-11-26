"""Generic room ids, doorways between rooms and per-room frames on a small synthetic grid
(two rooms joined by one doorway; the real room split code, no mocks; seeded)."""

import json
import math

import numpy as np
import pytest

from spacegen.config import PoiConfig
from spacegen.navmap import NavGrid
from spacegen.pois_rooms import find_doorways, finish_rooms, room_images, room_name, split_rooms

CELL = 0.05
CFG = PoiConfig()


def two_rooms():
    """Floor 12 x 7 m, outer wall, wall at x = 7 with a 1 m doorway at y 3..4. Room on the
    left is 6.7 x 6.4 m, on the right 4.5 x 6.4 m."""
    ny, nx = 140, 240
    xs = (np.arange(nx) + 0.5) * CELL
    ys = (np.arange(ny) + 0.5) * CELL
    gx, gy = np.meshgrid(xs, ys)
    walk = np.ones((ny, nx), bool)
    walk[(gx < 0.3) | (gx > 11.7) | (gy < 0.3) | (gy > 6.7)] = False
    walk[(abs(gx - 7.0) < 0.15) & ~((gy > 3.0) & (gy < 4.0))] = False
    zeros = np.zeros((ny, nx), np.uint8)
    layers = {
        "walkable": walk.astype(np.uint8),
        "floor_seen": walk.astype(np.uint8),
        "obstacle": zeros,
        "camera_path": zeros,
        "clearance": walk.astype(np.uint8),
    }
    return NavGrid(
        layers, (0.0, 0.0), CELL, np.eye(3), np.zeros(3), 1.0,
        np.array([[1.0, 1.0]]), {"agent_radius": 0.25},
    )  # fmt: skip


@pytest.fixture(scope="module")
def split():
    grid = two_rooms()
    room_map = split_rooms(grid, CFG)
    finish_rooms(grid, room_map)
    return grid, room_map


def test_room_names_are_generic_letters():
    assert [room_name(i) for i in (0, 1, 25, 26, 27, 701, 702)] == [
        "Room A", "Room B", "Room Z", "Room AA", "Room AB", "Room ZZ", "Room AAA",
    ]  # fmt: skip


def test_rooms_get_ids_by_area_largest_first(split):
    grid, room_map = split
    assert [r["id"] for r in room_map.rooms] == ["Room A", "Room B"]
    assert [r["label"] for r in room_map.rooms] == ["Room A", "Room B"]
    assert room_map.rooms[0]["area_m2"] > room_map.rooms[1]["area_m2"]
    assert room_map.room_index_at(grid, (3.0, 3.0)) == 1  # the larger, left room is room 1
    assert room_map.room_index_at(grid, (9.5, 3.0)) == 2
    assert all(r["aliases"] == [] and "contents" not in r for r in room_map.rooms)


def test_one_doorway_at_the_gap(split):
    grid, room_map = split
    doors = find_doorways(grid, room_map)
    assert len(doors) == 1
    door = doors[0]
    assert door["id"] == "door-A-B" and door["rooms"] == ["Room A", "Room B"]
    x, y, z = door["centre_m"]
    assert abs(x - 7.0) < 0.3 and abs(y - 3.5) < 0.25 and z == 0.0
    assert 0.8 <= door["width_m"] <= 1.3 and door["source"] == "watershed"
    json.dumps(doors)


def test_doorway_plane_replaces_the_boundary_centre(split):
    grid, room_map = split
    # a doorway plane x = 7.0 (world = floor here) spanning y 3.0..4.0, z 0..2
    plane = {
        "plane": [1.0, 0.0, 0.0, -7.0], "kind": "doorway",
        "axes": [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "bounds": [3.0, 4.0, 0.0, 2.0],
    }  # fmt: skip
    door = find_doorways(grid, room_map, [plane])[0]
    assert door["source"] == "reflector"
    assert door["centre_m"][:2] == pytest.approx([7.0, 3.5], abs=1e-6)
    assert door["width_m"] == pytest.approx(1.0)  # horizontal extent of the plane on the floor


def test_room_images_inside_polygon_spread_along_walk(split):
    _grid, room_map = split
    rng = np.random.default_rng(7)
    left = np.column_stack((rng.uniform(1.0, 6.0, 60), rng.uniform(1.0, 6.0, 60)))
    right = np.column_stack((rng.uniform(8.0, 11.0, 5), rng.uniform(1.0, 6.0, 5)))
    points = np.vstack((left, right))
    frames = [
        {"name": f"{i:05d}.jpg", "t_s": i * 0.7, "centre_m": [float(x), float(y), 1.5]}
        for i, (x, y) in enumerate(points)
    ]
    images = room_images(room_map.rooms, frames, limit=12)
    assert len(images["Room A"]) == 12 and len(images["Room B"]) == 5
    names = [i["frame"] for i in images["Room A"]]
    assert names == sorted(names)  # capture order
    assert names[0] == "00000.jpg" and names[-1] == "00059.jpg"  # spread over the whole walk
    for item in images["Room A"]:
        assert 0.3 < item["centre_m"][0] < 7.0 and math.isfinite(item["t_s"])
