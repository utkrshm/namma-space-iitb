"""Tests of the viewer kit (``viewer_kit/navkit.js``, ``spacegen.viewer_export``).

The JavaScript runs under Node on (1) a synthetic scene and (2) the real bundles of the three
Round 2 captures when their outputs exist (skipped otherwise), and is compared with
``spacegen.navmap`` and ``spacegen.pois_search``. Positions that the JavaScript reports
(roaming, guided walk) are checked against the Python grid, not against its own.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from spacegen.navmap import NavGrid, load_navgrid, route
from spacegen.pois_search import build_index, search
from spacegen.viewer_export import (
    build_bundle,
    grid_record,
    rle_decode,
    rle_encode,
    viewer_from_world_builder,
    write_bundle,
)

KIT = Path(__file__).resolve().parent.parent / "viewer_kit"
DRIVER = Path(__file__).parent / "viewer_kit_driver.mjs"
EXPORTS = Path(__file__).parent / "viewer_kit_exports.mjs"
NODE = shutil.which("node") or "/home/utkarsh/.local/bin/node"
needs_node = pytest.mark.skipif(not Path(NODE).exists(), reason="node is not installed")

R2 = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/r2")
RUNS = ["new_home_r2", "vyas_room_r2", "room_m_block_v4"]
REAL = [pytest.param(r, id=r) for r in RUNS]


def run_node(tmp_path: Path, spec: dict) -> dict:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    done = subprocess.run(
        [NODE, str(DRIVER), str(path)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def walkable_at(grid: NavGrid, xy) -> bool:
    iy, ix = grid.cell_of(xy)
    h, w = grid.shape
    return 0 <= iy < h and 0 <= ix < w and bool(grid.layers["walkable"][iy, ix])


# ------------------------------------------------------------------------- synthetic scene


def synthetic():
    """12 x 8 m floor: outer wall, wall at x = 6 with a door (y 3..4), a table, a sealed pocket."""
    cell, ny, nx = 0.05, 160, 240
    walk = np.ones((ny, nx), bool)
    xs = (np.arange(nx) + 0.5) * cell
    ys = (np.arange(ny) + 0.5) * cell
    gx, gy = np.meshgrid(xs, ys)
    walk[(gx < 0.3) | (gx > 11.7) | (gy < 0.3) | (gy > 7.7)] = False
    wall = (abs(gx - 6.0) < 0.15) & ~((gy > 3.0) & (gy < 4.0))
    walk[wall] = False
    walk[(abs(gx - 3.0) < 0.5) & (abs(gy - 2.0) < 0.4)] = False
    pocket = (gx > 9.0) & (gx < 11.0) & (gy > 5.0) & (gy < 7.0)
    ring = ndimage.binary_dilation(pocket, iterations=8) & ~pocket
    walk[ring] = False  # sealed island of walkable cells, unreachable from the rest
    clearance = np.minimum(ndimage.distance_transform_edt(walk), 255).astype(np.uint8)
    ang = math.radians(30)
    rotation = np.array(
        [[math.cos(ang), math.sin(ang), 0], [0, 0, 1], [math.sin(ang), -math.cos(ang), 0]]
    )
    layers = {"walkable": walk.astype(np.uint8), "clearance": clearance}
    grid = NavGrid(
        layers, (-1.0, -0.5), cell, rotation, np.array([2.0, -1.0, 0.5]), 0.9,
        np.array([[1.0, 1.0], [2.0, 3.5]]),
        {"snap_limit": 0.5, "clearance_weight": 2.0, "clearance_preferred": 0.5},
    )  # fmt: skip
    grid.origin_xy = (0.0, 0.0)

    def room(rid, label, x0, x1, pois):
        poly = [[x0, 0.3], [x1, 0.3], [x1, 7.7], [x0, 7.7]]
        return {"id": rid, "label": label, "aliases": [], "confidence": 0.8, "polygon_m": poly,
                "area_m2": (x1 - x0) * 7.4, "centre_m": [(x0 + x1) / 2, 4.0],
                "standing_point": {"xy_m": [(x0 + x1) / 2, 3.5]}, "route_from_start": None,
                "pois": pois}  # fmt: skip

    def poi(pid, label, cat, x, y, w, d, room_id, stand):
        foot = [
            [x - w / 2, y - d / 2],
            [x + w / 2, y - d / 2],
            [x + w / 2, y + d / 2],
            [x - w / 2, y + d / 2],
        ]
        return {"id": pid, "label": label, "category": cat, "aliases": [], "hints": [],
                "kind": "object",
                "confidence": 0.9, "room": room_id, "centre_m": [x, y, 0.4],
                "box": {"centre_m": [x, y, 0.4], "size_m": [w, d, 0.8], "yaw_rad": 0.0,
                        "footprint_m": foot},
                "standing_point": None if stand is None else {"xy_m": stand, "distance_m": 1.0},
                "view": None if stand is None else {"position_m": [*stand, 1.5],
                                                    "look_at_m": [x, y, 0.4]},
                "thumbnail": None, "route_from_start": None}  # fmt: skip

    pois = [
        poi("table-1", "table", "table", 3.0, 2.0, 1.0, 0.8, "room-a", [3.0, 3.0]),
        poi("sofa-1", "sofa", "sofa", 9.0, 2.0, 1.8, 0.9, "room-b", [9.0, 3.0]),
        poi("lamp-1", "lamp", "lamp", 10.0, 6.0, 0.3, 0.3, "room-b", [10.0, 6.0]),
        poi("ghost-1", "ghost", "ghost", 1.0, 6.0, 0.3, 0.3, "room-a", None),
    ]
    rooms = [room("room-a", "kitchen", 0.3, 6.0, ["table-1", "ghost-1"]),
             room("room-b", "bedroom", 6.0, 11.7, ["sofa-1", "lamp-1"])]  # fmt: skip
    for r in rooms:
        r["polygon"] = r["polygon_m"]
    contract = {"pois": pois, "rooms": rooms, "start_xy_m": [1.0, 1.0],
                "search": {"docs": build_index(pois, rooms)}}  # fmt: skip
    return grid, contract


def viewer_matrix(frame_rotation: np.ndarray, origin: np.ndarray, height: float, spin: float):
    """A viewer_from_world like the web viewer's: spin about up, y up, camera-height units."""
    a = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    c, s = math.cos(spin), math.sin(spin)
    spin_m = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    lin = a @ spin_m @ frame_rotation / height
    m = np.eye(4)
    m[:3, :3] = lin
    m[:3, 3] = -lin @ origin
    return m


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    grid, contract = synthetic()
    m = viewer_matrix(grid.rotation, grid.origin, 1.6, 0.7)
    bundle = build_bundle("synthetic", grid, contract, m.flatten().tolist(), "test", 1.6 * 0.9)
    folder = tmp_path_factory.mktemp("synth")
    write_bundle(folder, bundle)
    return grid, contract, bundle, folder / "nav_bundle.json", m


@needs_node
def test_synthetic_routes_match_python(synth, tmp_path):
    grid, _, _, path, _ = synth
    pairs = [
        [[1.0, 1.0], [9.0, 3.0]],  # through the door
        [[1.0, 7.0], [8.0, 7.0]],  # bends to the door at y 3..4
        [[1.0, 1.0], [3.0, 3.0]],
        [[9.0, 3.0], [1.0, 6.0]],
        [[1.0, 1.0], [10.0, 6.0]],  # sealed island: unreachable
        [[1.0, 1.0], [50.0, 50.0]],  # goal far off the grid
        [[-5.0, 1.0], [1.0, 1.0]],  # start off the grid
        [[1.0, 1.0], [1.0, 1.0]],
        [[3.0, 2.0], [9.0, 2.0]],  # start inside the table: snaps out
    ]
    got = run_node(tmp_path, {"bundle": str(path), "routes": pairs})["routes"]
    codes = []
    for (a, b), js in zip(pairs, got, strict=True):
        py = route(grid, a, b)
        assert js["found"] == (py.polyline is not None)
        if py.polyline is None:
            assert js["reason"] == py.reason
            codes.append(js["code"])
            continue
        assert js["length"] == pytest.approx(py.length_m, abs=1e-6)
        assert np.allclose(js["poly"], py.polyline, atol=1e-6)
        assert js["steps"] == [s["text"] for s in py.steps]
    assert codes == ["disconnected", "goal_unwalkable", "start_unwalkable"]
    assert got[1]["length"] > math.dist(pairs[1][0], pairs[1][1]) + 1.0


@needs_node
def test_synthetic_search_pick_nearest(synth, tmp_path):
    grid, contract, _, path, _ = synth
    queries = [
        "sofa",
        "sofaa",
        "kitchen",
        "table in kitchen",
        "lamp near sofa",
        "where is the bed",
        "xyzzy",
    ]
    picks = [
        [3.0, 2.0],
        [3.4, 2.0],
        [3.9, 2.0],
        [9.0, 2.0],
        [2.0, 5.0],
        [8.0, 5.0],
        [20.0, 20.0],
        [3.0, 1.55],
    ]
    nearest = [[3.0, 2.0], [3.0, 1.6], [0.0, 0.0], [5.0, 5.0], [-3.0, 3.0]]
    got = run_node(
        tmp_path, {"bundle": str(path), "searches": queries, "picks": picks, "nearest": nearest}
    )
    index = contract["search"]["docs"]
    for q, js in zip(queries, got["searches"], strict=True):
        py = search(index, q, 5)
        assert [(h[0], h[1], h[2], h[3]) for h in js] == [
            (r["id"], r["type"], r["score"], r["unmatched"]) for r in py
        ]
        assert all(h[0] == h[4] for h in js)  # `item` is the hit's own record
    assert got["picks"][0][:2] == ["poi", "table-1"]
    assert got["picks"][3][:2] == ["poi", "sofa-1"]
    assert got["picks"][4] == ["room", "room-a", "room-a"]
    assert got["picks"][5] == ["room", "room-b", "room-b"]
    assert got["picks"][6] is None
    assert got["picks"][2][:2] == ["room", "room-a"]  # 0.9 m from the table: outside tolerance
    for p, js in zip(nearest, got["nearest"], strict=True):
        from spacegen.navmap import snap

        cell = snap(grid, p)
        assert (js is None) == (cell is None)
        if cell is not None:
            assert js[1] == list(cell)
            assert np.allclose(js[0], grid.centre_of(*cell))


@needs_node
def test_synthetic_frames_match_numpy(synth, tmp_path):
    grid, _, _, path, m = synth
    pts = [[0.0, 0.0, 0.0], [3.2, 1.1, 0.0], [5.0, 2.5, 1.4], [-1.0, 7.0, 0.3]]
    rays = [
        [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
        [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    ]
    got = run_node(tmp_path, {"bundle": str(path), "frames": pts, "rays": rays})
    assert got["exact"] is True
    for p, f in zip(pts, got["frames"], strict=True):
        world = grid.to_world(np.array(p))
        viewer = m[:3, :3] @ world + m[:3, 3]
        assert np.allclose(f["world"], world, atol=1e-9)
        assert np.allclose(f["viewer"], viewer, atol=1e-9)
        assert np.allclose(f["backFloor"], p, atol=1e-9)
        assert np.allclose(f["backWorld"], world, atol=1e-9)
        assert np.allclose(grid.to_floor(np.array(f["world"])), p, atol=1e-9)
    # viewer y is the height above the floor in camera heights (1.6 camera height = 1.44 m)
    assert got["frames"][2]["viewer"][1] == pytest.approx(1.4 / (0.9 * 1.6), rel=1e-9)
    assert got["eye"] == pytest.approx(1.5 / (0.9 * 1.6), rel=1e-9)
    # planAffine maps floor (x, y) to viewer (x, z)
    a, b, c, d, e, f = got["plan"]
    for p, fr in zip(pts, got["frames"], strict=True):
        assert a * p[0] + c * p[1] + e == pytest.approx(fr["viewer"][0], abs=1e-9)
        assert b * p[0] + d * p[1] + f == pytest.approx(fr["viewer"][2], abs=1e-9)
    # a ray straight down from 1 viewer unit above (3 m, 2 m) hits the floor under it
    down = got["rays"][0]
    base = got["frames"][1]["viewer"]
    assert down is not None and got["rays"][1] is None and got["rays"][2] is None
    origin = [base[0], 1.0, base[2]]
    again = run_node(tmp_path, {"bundle": str(path), "rays": [[origin, [0.0, -1.0, 0.0]]]})["rays"][
        0
    ]
    assert np.allclose(again, [3.2, 1.1], atol=1e-9)


@needs_node
def test_without_viewer_matrix_uses_fallback(synth, tmp_path):
    grid, contract, _, _, _ = synth
    bundle = build_bundle("nomatrix", grid, contract, None, "none", 1.5)
    write_bundle(tmp_path, bundle)
    got = run_node(
        tmp_path, {"bundle": str(tmp_path / "nav_bundle.json"), "frames": [[3.0, 2.0, 1.5]]}
    )
    assert got["exact"] is False
    assert got["frames"][0]["viewer"] == pytest.approx([2.0, 1.0, -1.3333333333333333])


@needs_node
def test_clamp_move_and_walk_stay_on_walkable_cells(synth, tmp_path):
    grid, _, _, path, _ = synth
    outside = [[0.1, 0.1], [3.0, 2.0], [50.0, 50.0]]
    pairs = [
        [[1.0, 1.0], [9.0, 3.0], None],
        [[9.0, 3.0], [3.0, 3.0], {"speed": 2.0, "cornerRadius": 1.0}],
        [[1.0, 1.0], [3.0, 3.0], {"startHeading": 3.0}],
        [[1.0, 1.0], [1.0, 1.0], None],
    ]
    got = run_node(
        tmp_path,
        {
            "bundle": str(path),
            "clamp": {"seed": 3, "steps": 4000, "outside": outside},
            "walks": pairs,
        },
    )
    check_clamp_and_walks(grid, got, outside)


def check_clamp_and_walks(grid, got, outside):
    for xy in got["clamp"]["positions"]:
        assert walkable_at(grid, xy), xy
    from spacegen.navmap import route_is_free

    for a, b in got["clamp"]["straight"]:
        assert route_is_free(grid, np.array([a, b]), 0.01)
    snapped = [r["snapped"] for r in got["clampOutside"]]
    assert snapped == [True, True, False]  # (0.1, 0.1) is inside the wall ring, within 1 m of floor
    for r in got["clampOutside"][:2]:
        assert walkable_at(grid, r["xy"])
    assert got["clampOutside"][2]["xy"] == [50.0, 50.0] and got["clampOutside"][2]["blocked"]
    assert got["clampViewer"]["height"] == pytest.approx(1.4, abs=1e-6)
    for w in got["walks"]:
        assert w["found"]
        for xy in w["samples"]:
            assert walkable_at(grid, xy), xy
        assert np.allclose(w["start"], w["routeStart"], atol=1e-9)
        assert np.allclose(w["end"], w["routeEnd"], atol=1e-9) and w["endDone"]
        assert w["maxSpeed"] <= 2.0 + 0.05
        assert w["maxTurn"] <= 2.2 * 1.5  # the heading table is interpolated between steps
        # corner rounding only shortens the route
        assert w["length"] <= w["routeLength"] + 1e-6
        assert abs(w["pathLength"] - w["length"]) < 1e-6
        if w["length"] > 0:
            assert w["duration"] >= w["length"] / 2.0


@needs_node
def test_clamp_slides_along_wall(synth, tmp_path):
    spec = {"bundle": str(synth[3])}
    # Reuse the driver's route/walk-free API through a one-off script.
    script = tmp_path / "slide.mjs"
    script.write_text(
        f"""import fs from 'node:fs';
import {{createNavKit}} from '{KIT}/navkit.js';
const kit = createNavKit(JSON.parse(fs.readFileSync('{spec["bundle"]}', 'utf8')));
const a = kit.clampMove([5.6, 1.0], [6.5, 1.5]);
const b = kit.clampMove([5.6, 1.0], [5.6, 1.0]);
const c = kit.clampMove([5.6, 1.0], [5.65, 1.0]);
console.log(JSON.stringify([a, b, c]));
"""
    )
    done = subprocess.run([NODE, str(script)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    a, b, c = json.loads(done.stdout)
    assert (
        a["blocked"] and a["xy"][0] < 5.86 and a["xy"][1] > 1.0
    )  # wall edge at x = 5.85 + radius: slid up
    assert not b["blocked"] and b["xy"] == [5.6, 1.0]
    assert not c["blocked"]


# ---------------------------------------------------------------------------- real bundles


def real_paths(run: str):
    nav = R2 / "wp5" / "round2" / run / "nav"
    pois = R2 / "wp6" / run / "pois"
    if not (nav / "grid.json").exists() or not (pois / "pois.json").exists():
        pytest.skip(f"outputs of {run} are not available")
    return nav, pois


@pytest.fixture(scope="module")
def real_cache(tmp_path_factory):
    cache = {}

    def get(run):
        if run not in cache:
            nav, pois = real_paths(run)
            grid = load_navgrid(nav)
            contract = json.loads((pois / "pois.json").read_text())
            out = tmp_path_factory.mktemp(run)
            bundle = build_bundle(run, grid, contract, None, "none", 1.5)
            sizes = write_bundle(out, bundle, pois)
            cache[run] = (grid, contract, bundle, out / "nav_bundle.json", sizes)
        return cache[run]

    return get


def python_pick(contract, xy, tol=0.3):
    best = None
    from spacegen.pois_search import _distance_to_polygon as dist

    for p in contract["pois"]:
        foot = p["box"].get("footprint_m")
        d = dist(xy, foot) if foot and len(foot) >= 3 else math.dist(xy, p["centre_m"][:2])
        if d > tol:
            continue
        c = math.dist(xy, p["centre_m"][:2])
        if best is None or (d, c) < best[:2]:
            best = (d, c, p)
    inside = [r for r in contract["rooms"] if dist(xy, r["polygon_m"]) == 0]
    room = min(inside, key=lambda r: r["area_m2"]) if inside else None
    if best:
        return ["poi", best[2]["id"], (room or {"id": best[2]["room"]})["id"]]
    return ["room", room["id"], room["id"]] if room else None


@needs_node
@pytest.mark.parametrize("run", REAL)
def test_real_bundle_matches_python(run, real_cache, tmp_path):
    grid, contract, _, path, _ = real_cache(run)
    rng = np.random.default_rng(11)
    stands = [p["standing_point"]["xy_m"] for p in contract["pois"] if p["standing_point"]]
    pairs = [[contract["start_xy_m"], s] for s in stands]
    pairs += [[stands[i], stands[j]] for i, j in rng.integers(0, len(stands), (25, 2))]
    ys, xs = np.nonzero(grid.walkable)
    for i, j in rng.integers(0, len(ys), (25, 2)):
        pairs.append([list(grid.centre_of(ys[i], xs[i])), list(grid.centre_of(ys[j], xs[j]))])
    pairs.append([contract["start_xy_m"], [grid.origin_xy[0] - 5, grid.origin_xy[1] - 5]])
    labels = [p["label"] for p in contract["pois"]] + [r["label"] for r in contract["rooms"]]
    queries = [
        *dict.fromkeys(labels),
        "sofa", "couch", "3 seater sofa", "bed", "where can I sit", "refridgerator", "quantum",
        "chair in " + contract["rooms"][0]["label"], "table near " + labels[0], "tv", "mirror",
        "windo", "toilet", "kitchen", "",
    ]  # fmt: skip
    low = np.array(grid.origin_xy)
    high = low + np.array([grid.shape[1], grid.shape[0]]) * grid.cell
    pts = [list(rng.uniform(low, high)) for _ in range(200)]
    pts += [[p["centre_m"][0], p["centre_m"][1]] for p in contract["pois"]]
    spec = {"bundle": str(path), "routes": pairs, "searches": queries, "picks": pts}
    got = run_node(tmp_path, spec)

    found = 0
    for (a, b), js in zip(pairs, got["routes"], strict=True):
        py = route(grid, a, b)
        assert js["found"] == (py.polyline is not None), (a, b)
        if py.polyline is None:
            assert js["reason"] == py.reason
            continue
        found += 1
        assert js["length"] == pytest.approx(py.length_m, abs=1e-6)
        assert np.allclose(js["poly"], py.polyline, atol=1e-6)
        assert js["steps"] == [s["text"] for s in py.steps]
        assert [t[1] for t in js["turns"]] == [s["turn"] for s in py.steps]
        assert [t[0] for t in js["turns"]] == [s["go_m"] for s in py.steps]
        assert [t[2] for t in js["turns"]] == [s["turn_deg"] for s in py.steps]
    assert found >= len(stands) // 2
    index = contract["search"]["docs"]
    for q, js in zip(queries, got["searches"], strict=True):
        assert [(h[0], h[2]) for h in js] == [(r["id"], r["score"]) for r in search(index, q, 5)], q
    for p, js in zip(pts, got["picks"], strict=True):
        assert js == python_pick(contract, p), p


@needs_node
@pytest.mark.parametrize("run", REAL)
def test_real_walk_and_roaming_stay_on_walkable_cells(run, real_cache, tmp_path):
    grid, contract, _, path, _ = real_cache(run)
    stands = [p["standing_point"]["xy_m"] for p in contract["pois"] if p["standing_point"]]
    pairs = [[contract["start_xy_m"], s, None] for s in stands[:12]]
    pairs += [[stands[i], stands[-1 - i], {"cornerRadius": 1.2, "speed": 1.8}] for i in range(6)]
    got = run_node(
        tmp_path,
        {
            "bundle": str(path),
            "walks": pairs,
            "clamp": {"seed": 5, "steps": 3000, "outside": [[0, 0], [1, 1], [50, 50]]},
        },
    )
    from spacegen.navmap import route_is_free

    for xy in got["clamp"]["positions"]:
        assert walkable_at(grid, xy), xy
    for a, b in got["clamp"]["straight"]:
        assert route_is_free(grid, np.array([a, b]), 0.01)
    walked = 0
    for w, (_, _, options) in zip(got["walks"], pairs, strict=True):
        if not w["found"]:
            continue
        walked += 1
        assert all(walkable_at(grid, xy) for xy in w["samples"])
        assert w["maxSpeed"] <= (options or {}).get("speed", 1.2) + 0.05
        assert w["maxTurn"] <= 2.2 * 1.5
        assert w["maxJump"] < 0.1  # camera never jumps between 20 ms samples
        assert w["endDone"] and np.allclose(w["end"], w["routeEnd"], atol=1e-9)
    assert walked >= 6


@needs_node
@pytest.mark.parametrize("run", REAL)
def test_real_bundle_size_and_roundtrip(run, real_cache):
    grid, contract, bundle, path, sizes = real_cache(run)
    record = bundle["grid"]
    raw = rle_decode(
        __import__("base64").b64decode(record["clear_b64"]), record["ny"] * record["nx"]
    )
    assert np.array_equal(raw.reshape(grid.shape), grid.layers["clearance"].astype(np.uint8))
    assert sizes["bundle_bytes"] < 400_000
    assert bundle["search"]["docs"] == contract["search"]["docs"]
    assert len(bundle["pois"]) == len(contract["pois"])
    for p in bundle["pois"]:
        assert p["thumbnail"] is None or (path.parent / p["thumbnail"]).is_file()


# ---------------------------------------------------------------------- export, .d.ts, ruff


def test_rle_roundtrip_with_long_runs():
    rng = np.random.default_rng(0)
    arr = np.concatenate(
        [
            np.zeros(1000, np.uint8),
            rng.integers(0, 4, 300).astype(np.uint8),
            np.full(700, 9, np.uint8),
        ]
    )
    assert np.array_equal(rle_decode(rle_encode(arr), arr.size), arr)
    assert rle_encode(np.zeros(0, np.uint8)) == b""


def test_grid_record_rejects_clearance_that_disagrees_with_walkable():
    grid, _ = synthetic()
    grid.layers["walkable"][10, 10] = 0
    grid.layers["clearance"][10, 10] = 3
    with pytest.raises(ValueError, match="clearance"):
        grid_record(grid)


def test_builder_matrix_maps_floor_up_to_viewer_up_in_camera_heights():
    rng = np.random.default_rng(2)
    rotation = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # world y is down
    xyz = rng.normal(size=(5000, 3)) * [6.0, 1.0, 2.0]
    frame = {"rotation": rotation.tolist(), "origin": [0.0, 1.0, 0.0], "camera_height": 1.3}
    m = viewer_from_world_builder(frame, xyz, np.ones(5000))
    # a point one camera height above the floor along world -y is viewer y = 1
    top = m[:3, :3] @ np.array([0.5, 1.0 - 1.3, 0.5]) + m[:3, 3]
    assert top[1] == pytest.approx(1.0)
    assert np.linalg.det(m[:3, :3]) * 1.3**3 > 0  # no mirroring
    # the long axis of the plan (world x) now runs along viewer x
    spread = (xyz @ m[:3, :3].T)[:, [0, 2]].std(axis=0)
    assert spread[0] > spread[1]


def declared(text: str) -> tuple[set[str], dict[str, set[str]]]:
    values = set(re.findall(r"^export (?:declare )?(?:function|const|class) (\w+)", text, re.M))
    classes = {}
    for match in re.finditer(r"^export class (\w+)[^{]*\{(.*?)^\}", text, re.M | re.S):
        body = match.group(2)
        names = set(re.findall(r"^  (?:get |static )?(\w+)\(", body, re.M)) - {"constructor"}
        names |= set(re.findall(r"^  (\w+)[:?]", body, re.M))
        classes[match.group(1)] = names
    return values, classes


@needs_node
def test_d_ts_files_list_every_export():
    done = subprocess.run([NODE, str(EXPORTS)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    actual = json.loads(done.stdout)
    assert "navkit" in actual
    for name, info in actual.items():
        text = (KIT / f"{name}.d.ts").read_text()
        values, classes = declared(text)
        assert set(info["exports"]) == values, name
        for cls, methods in info["classes"].items():
            assert set(methods) <= classes[cls], (name, cls, set(methods) - classes[cls])


# ------------------------------------------------------------- viewer-space mapping (real)

RUN_DIR = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/room_m_block_v4")
WEB_VIEWER = Path("/home/utkarsh/namma-space-iitb-vyas/web-viewer")


@needs_node
def test_real_capture_floor_to_viewer_chain(real_cache, tmp_path):
    """Splat cameras of room_m_block_v4: floor -> world -> viewer by the kit equals the
    web viewer's own matrix; the cameras sit on the grid's path, 1.5 m high, 1 viewer unit."""
    from spacegen.viewer_export import read_ply_plan_points

    cameras_file, ply = RUN_DIR / "splat" / "cameras.json", RUN_DIR / "splat" / "scene.ply"
    if not (cameras_file.exists() and ply.exists() and (RUN_DIR / "scene_frame.json").exists()):
        pytest.skip("splat of room_m_block_v4 is not available")
    grid, contract, _, _, _ = real_cache("room_m_block_v4")
    cameras = json.loads(cameras_file.read_text())["cameras"]
    frame = json.loads((RUN_DIR / "scene_frame.json").read_text())
    xyz, opacity = read_ply_plan_points(ply)
    matrix = viewer_from_world_builder(frame, xyz, opacity)
    w2c = np.array([c["world_to_camera"] for c in cameras])
    centres = -np.einsum("nji,nj->ni", w2c[:, :3, :3], w2c[:, :3, 3])
    floor = np.array([grid.to_floor(c) for c in centres])
    path = np.asarray(grid.camera_path_xy)
    near = np.array([np.linalg.norm(path - f[:2], axis=1).min() for f in floor])
    assert np.median(near) < 0.01 and near.max() < 0.05  # grid.json's transform places the cameras
    assert np.median(floor[:, 2]) == pytest.approx(1.5, abs=0.05)  # about one phone height

    bundle = build_bundle("room_m_block_v4", grid, contract, matrix.flatten().tolist(), "builder")
    write_bundle(tmp_path, bundle)
    got = run_node(
        tmp_path, {"bundle": str(tmp_path / "nav_bundle.json"), "frames": floor.tolist()}
    )
    viewer = np.array([f["viewer"] for f in got["frames"]])
    expected = centres @ matrix[:3, :3].T + matrix[:3, 3]
    assert np.abs(viewer - expected).max() < 1e-9
    assert np.median(viewer[:, 1]) == pytest.approx(1.0, abs=0.01)  # camera heights

    if not (WEB_VIEWER / "tools" / "build_scene.py").exists():
        return
    import importlib
    import sys

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(WEB_VIEWER))
    try:
        build = importlib.import_module("tools.build_scene")
        points = build.read_splat_points(ply)
        scene = {"scene_frame": "scene_frame.json"}
        theirs = build.viewer_from_world(build.load_scene_frame(scene, RUN_DIR, [], points))
    finally:
        sys.path.remove(str(WEB_VIEWER))
    assert np.abs(theirs - matrix).max() < 1e-9


THREE_CANDIDATES = [
    Path("/home/utkarsh/.hermes/hermes-agent/node_modules/three/build/three.module.js"),
]


@needs_node
def test_three_helpers_build_objects_and_markers_react(real_cache):
    """navkit-three.js against a real three.js build (any version with this API; no WebGL)."""
    three = next((p for p in THREE_CANDIDATES if p.exists()), None)
    if three is None:
        pytest.skip("no three.js build found on this machine")
    _, _, _, path, _ = real_cache("new_home_r2")
    smoke = Path(__file__).parent / "viewer_kit_three_smoke.mjs"
    done = subprocess.run(
        [NODE, str(smoke), str(path), str(three)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    route_info = out["route"]
    assert route_info["vertices"] == 2 * route_info["points"]
    assert route_info["midError"] < 1e-5  # the ribbon runs along the route
    assert route_info["minY"] == pytest.approx(0.01, abs=1e-6) and route_info["maxY"] < 0.02
    assert route_info["hiddenChildren"] == 0 and route_info["rebuilt"] == 1
    assert out["rooms"]["children"] == out["rooms"]["expected"]
    assert out["beacon"]["visible"] and out["beacon"]["hidden"]
    markers = out["markers"]
    assert markers["count"] > 10 and markers["visible"] >= 1
    assert markers["events"]["click"] == [markers["target"]]  # the dragged release is no click
    assert markers["events"]["hover"][:1] == [markers["target"]]


TSC_CANDIDATES = [Path("/home/utkarsh/.hermes/hermes-agent/node_modules/.bin/tsc")]


@needs_node
def test_typescript_accepts_the_declared_api(tmp_path):
    """`tsc --strict` compiles a file that uses the API the way the viewer would. The only
    stand-in is a few lines declaring the `three` names the .d.ts mention (the viewer has
    @types/three; it is not installed here)."""
    tsc = next((p for p in TSC_CANDIDATES if p.exists()), None) or shutil.which("tsc")
    if tsc is None:
        pytest.skip("tsc is not installed")
    stub = tmp_path / "three.d.ts"
    stub.write_text(
        'declare module "three" { export class Object3D { position: any; visible: boolean }'
        " export class Sprite extends Object3D {} export class Texture {}"
        " export class PerspectiveCamera extends Object3D { fov: number; aspect: number } }\n"
    )
    done = subprocess.run(
        [str(tsc), "--noEmit", "--strict", "--target", "ES2022", "--module", "ESNext",
         "--moduleResolution", "bundler", "--lib", "ES2022,DOM",
         str(Path(__file__).parent / "viewer_kit_types.ts"), str(stub)],
        capture_output=True, text=True, check=False,
        env={"PATH": f"{Path(NODE).parent}:/usr/bin:/bin"},
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr


@needs_node
def test_yaw_heading_conversion_and_start_yaw(synth, tmp_path):
    """headingFromYaw / yawFromHeading are inverse and agree with the yaw a walk reports."""
    script = tmp_path / "yaw.mjs"
    script.write_text(
        f"""import fs from 'node:fs';
import {{createNavKit}} from '{KIT}/navkit.js';
const kit = createNavKit(JSON.parse(fs.readFileSync('{synth[3]}', 'utf8')));
const out = [];
for (const yaw of [-3, -1.2, 0, 0.7, 2.9])
  out.push([yaw, kit.yawFromHeading(kit.headingFromYaw(yaw))]);
const r = kit.route([1, 1], [9, 3]);
const walk = kit.walk(r, {{startYaw: 1.0}});
const first = walk.at(0);
console.log(JSON.stringify({{out, firstYaw: first.yaw, firstHeading: first.heading,
  startYawHeading: kit.headingFromYaw(1.0)}}));
"""
    )
    done = subprocess.run([NODE, str(script)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    for yaw, back in got["out"]:
        assert math.cos(back - yaw) == pytest.approx(1.0, abs=1e-9)
    assert got["firstHeading"] == pytest.approx(got["startYawHeading"], abs=1e-9)
    assert math.cos(got["firstYaw"] - 1.0) == pytest.approx(1.0, abs=1e-9)


def test_export_script_uses_the_viewers_meta_matrix(tmp_path):
    """The script's command line, with a viewer meta.json: exact matrix, nav entry, thumbnails."""
    nav, pois = real_paths("new_home_r2")
    matrix = [0.5, 0, 0, 1, 0, 0, 0.5, 2, 0, -0.5, 0, 3, 0, 0, 0, 1]
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"id": "apartment-1", "viewer_from_world": matrix}))
    script = Path(__file__).parent.parent / "scripts" / "export_viewer_bundle.py"
    env = {"PYTHONPATH": str(script.parent.parent / "src"), "PATH": "/usr/bin:/bin"}
    out = tmp_path / "scene"
    done = subprocess.run(
        [sys.executable, str(script), "apartment-1", "--nav", str(nav), "--pois", str(pois),
         "--out", str(out), "--viewer-meta", str(meta), "--add-to-meta"],
        capture_output=True, text=True, check=False, env=env,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    bundle = json.loads((out / "nav_bundle.json").read_text())
    assert bundle["transforms"]["viewer_from_world"] == matrix
    assert json.loads(meta.read_text())["nav"]["url"] == "nav_bundle.json"
    assert len(list((out / "thumbs").glob("*.jpg"))) > 10
    assert bundle["schema"] == "spacegen.nav_bundle" and bundle["version"] == 1
