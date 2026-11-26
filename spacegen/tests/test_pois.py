"""POIs, rooms and search on synthetic but physical scenes: depth and labels are ray-cast
from boxes (no segmenter, no mocks of the code under test), noise is seeded."""

import json
import math
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from spacegen.config import PoiConfig
from spacegen.contracts import Camera, look_at
from spacegen.navmap import NavConfig, build_navgrid, route
from spacegen.pois import (
    build_pois,
    discover_objects,
    load_manual,
    match_poi,
)
from spacegen.pois_export import write_outputs
from spacegen.pois_rooms import split_rooms
from spacegen.pois_search import build_index, normalise, search
from spacegen.scene_frame import SceneFrame

WIDTH, HEIGHT, FOCAL = 80, 60, 50.0
NAMES = {0: "wall", 3: "floor", 5: "ceiling", 7: "bed", 15: "table", 19: "chair", 23: "sofa"}
WALL, FLOOR_ID, CEIL_ID, BED, TABLE, CHAIR, SOFA = 0, 3, 5, 7, 15, 19, 23
CFG = PoiConfig(pixel_stride=1, label_margin=1, min_voxels=4)


def box(x0, x1, y0, y1, z0, z1, cls):
    return np.array([[x0, y0, z0], [x1, y1, z1]], float), cls


def render(camera, solids):
    """z-depth and label map (class id + 1) of the nearest box along each pixel ray."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    k = camera.intrinsics
    rays = np.stack(
        ((xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], np.ones_like(xs, float)), -1
    )
    rays = (rays @ camera.camera_to_world[:3, :3].T).reshape(-1, 3)
    best = np.full(len(rays), 1e9)
    label = np.zeros(len(rays), np.uint8)
    with np.errstate(divide="ignore", invalid="ignore"):
        for (lo, hi), cls in solids:
            a, b = (lo - camera.centre) / rays, (hi - camera.centre) / rays
            near, far = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
            hit = (far > np.maximum(near, 1e-6)) & np.isfinite(near) & (near < best)
            best = np.where(hit, near, best)
            label = np.where(hit, cls + 1, label)
    best[best >= 1e9] = 0.0
    return best.reshape(HEIGHT, WIDTH).astype(np.float32), label.reshape(HEIGHT, WIDTH)


def walls(x0, x1, y0, y1, t=0.2):
    return [
        box(x0 - t, x0, y0 - t, y1 + t, 0, 2.5, WALL),
        box(x1, x1 + t, y0 - t, y1 + t, 0, 2.5, WALL),
        box(x0, x1, y0 - t, y0, 0, 2.5, WALL),
        box(x0, x1, y1, y1 + t, 0, 2.5, WALL),
    ]


def scene():
    """Two rooms (A: 0–6 × 0–5, B: 6.2–12.2 × 0–5) joined by a 1 m doorway at y 2–3.
    Room A: a 3-seater sofa and a bed; room B: a second bed, apart from the first."""
    solids = [
        box(-3, 20, -3, 20, -1, 0, FLOOR_ID),
        box(-3, 20, -3, 20, 2.5, 3.5, CEIL_ID),
        *walls(0, 12.4, 0, 5),
        box(6.0, 6.2, 0, 2.0, 0, 2.5, WALL),
        box(6.0, 6.2, 3.0, 5, 0, 2.5, WALL),
        box(0.3, 1.3, 0.3, 2.3, 0, 0.5, BED),  # room A, 1.0 × 2.0 m
        box(0.4, 2.5, 4.0, 4.9, 0, 0.8, SOFA),  # room A, 2.1 × 0.9 m
        box(8.0, 9.6, 0.3, 2.3, 0, 0.5, BED),  # room B, 1.6 × 2.0 m
    ]
    ring_a = [(1.5, 3.2), (3.0, 3.0), (4.5, 3.2), (4.5, 1.5), (3.0, 1.2), (1.8, 1.2), (3.0, 2.5)]
    ring_b = [(7.5, 2.5), (9.5, 3.2), (11.0, 3.5), (11.0, 1.5), (10.0, 4.2), (7.8, 4.0), (7.0, 1.2)]
    path = [*ring_a, (5.6, 2.5), (6.6, 2.5), *ring_b]
    return solids, path


def cameras_for(path, solids, headings=8, seed=1):
    rng = np.random.default_rng(seed)
    k = np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1.0]])
    cams, depths, labels = [], [], []
    for p in path:
        for h in range(headings):
            angle = 2 * np.pi * (h + 0.3 * rng.random()) / headings
            eye = np.array([p[0], p[1], 1.4])
            target = eye + np.array([3 * np.cos(angle), 3 * np.sin(angle), -0.8])
            cams.append(Camera(f"{len(cams):05d}.jpg", WIDTH, HEIGHT, k, look_at(eye, target)))
            d, lab = render(cams[-1], solids)
            d = d * (1 + rng.normal(0, 0.004, d.shape).astype(np.float32))
            depths.append(d.astype(np.float32))
            labels.append(lab)
    return cams, depths, labels


def build(cams, depths, solids_frame=None):
    frame = SceneFrame(np.eye(3), np.zeros(3), 1.5, True, [])
    return build_navgrid(
        cams, lambda i: (depths[i], None), frame, None, NavConfig(), log=lambda *_: None
    )


@pytest.fixture(scope="module")
def world():
    solids, path = scene()
    cams, depths, labels = cameras_for(path, solids)
    grid = build(cams, depths)
    return cams, depths, labels, grid


def run_build(world, indices=None, manual=None, cfg=CFG):
    cams, depths, labels, grid = world
    contract, room_map = build_pois(
        cams,
        lambda i: (depths[i], None),
        lambda i: labels[i],
        grid,
        cfg,
        manual=manual,
        indices=indices,
        names=NAMES,
        log=lambda *_: None,
    )
    return contract, room_map


@pytest.fixture(scope="module")
def built(world):
    return run_build(world)


def of_class(contract, name):
    return [p for p in contract["pois"] if p["class"] == name]


def test_two_beds_apart_are_two_pois_and_a_sofa_is_named_by_its_length(built):
    contract, _ = built
    beds = of_class(contract, "bed")
    assert len(beds) == 2
    xs = sorted(p["centre_m"][0] for p in beds)
    assert xs[0] == pytest.approx(0.8, abs=0.25) and xs[1] == pytest.approx(8.8, abs=0.25)
    (sofa,) = of_class(contract, "sofa")
    assert sofa["label"] == "3-seater sofa" and "couch" in sofa["aliases"]
    assert sofa["box"]["size_m"][0] == pytest.approx(2.1, abs=0.25)
    assert all(p["frames"] >= 3 for p in contract["pois"])


def test_one_bed_seen_from_many_frames_stays_one(world):
    contract, _ = run_build(world, indices=list(range(0, 56)))  # room A walk only
    assert len(of_class(contract, "bed")) == 1
    assert of_class(contract, "bed")[0]["frames"] > 5


def test_object_seen_in_one_frame_is_dropped(world):
    cams, depths, labels, grid = world
    found, stats = discover_objects(
        cams, lambda i: (depths[i], None), lambda i: labels[i], grid, CFG,
        indices=[3], names=NAMES, log=lambda *_: None,
    )  # fmt: skip
    assert found == [] and stats["frames_used"] == 1


def test_standing_points_are_walkable_reachable_and_on_the_right_side_of_the_wall(built, world):
    contract, _ = built
    grid = world[3]
    assert contract["stats"]["pois_with_standing_point"] == len(contract["pois"])
    for p in contract["pois"]:
        x, y = p["standing_point"]["xy_m"]
        iy, ix = grid.cell_of((x, y))
        assert grid.walkable[iy, ix]
        assert p["route_from_start"]["found"]
        side = 6.1
        # Objects in room A are reached from room A, those in room B from room B.
        assert (x < side) == (p["centre_m"][0] < side), p["id"]
        assert 0.5 <= p["standing_point"]["distance_m"] <= 2.5


def test_ids_are_stable_for_other_frame_subsets(world):
    a, _ = run_build(world, indices=list(range(0, len(world[0]), 2)))
    b, _ = run_build(world, indices=list(range(1, len(world[0]), 2)))
    ids_a = {p["id"] for p in a["pois"]}
    ids_b = {p["id"] for p in b["pois"]}
    assert ids_a == ids_b and len(ids_a) >= 3


def test_manual_rename_add_delete_survive_a_rerun(world, built, tmp_path):
    contract, _ = built
    bed = of_class(contract, "bed")[0]
    sofa = of_class(contract, "sofa")[0]
    manual = {
        "version": 1,
        "rename": [{"id": bed["id"], "label": "Master bed"}],
        "delete": [sofa["id"]],
        "add": [{"label": "Reception", "xy": [3.0, 2.5], "category": "venue"}],
        "rooms": [{"at": [10.0, 3.5], "label": "Meeting Room A"}],
    }
    path = tmp_path / "pois_manual.json"
    path.write_text(json.dumps(manual))
    odd, _ = run_build(world, indices=list(range(1, len(world[0]), 2)), manual=load_manual(path))
    even, _ = run_build(world, indices=list(range(0, len(world[0]), 2)), manual=load_manual(path))
    for c in (odd, even):
        by_id = {p["id"]: p for p in c["pois"]}
        assert by_id[bed["id"]]["label"] == "Master bed"
        assert "bed" in by_id[bed["id"]]["aliases"]
        assert not of_class(c, "sofa")
        (reception,) = [p for p in c["pois"] if p["kind"] == "manual"]
        assert reception["label"] == "Reception" and reception["standing_point"] is not None
        assert "Meeting Room A" in [r["label"] for r in c["rooms"]]
        assert c["manual"]["unmatched"] == []
        assert search(c["search"]["docs"], "meeting room a")[0]["type"] == "room"
    # A bed whose id sits one quantisation step away from the POI still finds it.
    slug, qx, qy = bed["id"].rsplit("-x", 1)[0], *bed["id"].rsplit("-x", 1)[1].split("y")
    shifted = f"{slug}-x{int(qx) + 1:+d}y{int(qy):+d}"
    assert match_poi(odd["pois"], shifted)["id"] == bed["id"]
    assert match_poi(odd["pois"], "bed-x+99y+99") is None


def test_doorway_splits_two_rooms_and_clicks_resolve(built, world):
    contract, room_map = built
    grid = world[3]
    assert len(contract["rooms"]) == 2
    left = room_map.room_index_at(grid, (3.0, 2.0))
    right = room_map.room_index_at(grid, (9.0, 3.5))
    assert left and right and left != right
    for x, y in [(1.0, 1.0), (5.0, 4.5), (3.0, 0.8)]:
        assert room_map.room_index_at(grid, (x, y)) == left
    for x, y in [(7.0, 1.0), (11.0, 4.5), (9.0, 2.0)]:
        assert room_map.room_index_at(grid, (x, y)) == right
    for room in contract["rooms"]:
        assert room["area_m2"] > 10 and room["standing_point"] is not None
        assert room["route_from_start"]["found"]
    # Rooms are not named from their contents: generic ids by area, largest first.
    assert [r["label"] for r in contract["rooms"]] == ["Room A", "Room B"]
    assert contract["rooms"][0]["aliases"] == []
    assert [d["rooms"] for d in contract["doorways"]] == [["Room A", "Room B"]]


def test_one_room_stays_one_room(world):
    solids, _ = scene()
    path = [(1.5, 3.2), (3.0, 3.0), (4.5, 3.2), (4.5, 1.5), (3.0, 1.2), (1.8, 1.2), (3.0, 2.5)]
    cams, depths, _ = cameras_for(path, solids)
    grid = build(cams, depths)
    assert len(split_rooms(grid, CFG).rooms) == 1


@pytest.fixture(scope="module")
def index():
    def poi(i, label, category, aliases, hints, x, y, room):
        return dict(id=i, label=label, category=category, aliases=aliases, hints=hints,
                    centre_m=[x, y, 0.5], confidence=0.8, room=room)  # fmt: skip

    def room(i, label, x0):
        corners = [[x0, 0], [x0 + 6, 0], [x0 + 6, 5], [x0, 5]]
        return dict(id=i, label=label, aliases=[], centre_m=[x0 + 3, 2.5], confidence=0.8,
                    polygon_m=corners)  # fmt: skip

    pois = [
        poi(
            "sofa-1",
            "3-seater sofa",
            "seating",
            ["couch", "settee", "sofa"],
            ["sit"],
            1,
            1,
            "room-a",
        ),
        poi("sofa-2", "2-seater sofa", "seating", ["couch", "sofa"], ["sit"], 9, 1, "room-b"),
        poi("bed-1", "double bed", "bedroom furniture", ["bed"], ["sleep"], 9, 3, "room-b"),
        poi("fridge-1", "refrigerator", "kitchen appliance", ["fridge"], ["food"], 2, 1, "room-a"),
        poi("tv-1", "television", "electronics", ["tv", "telly"], ["watch"], 3, 4, "room-a"),
    ]
    rooms = [room("room-a", "living room", 0), room("room-b", "bedroom", 6.2)]
    return build_index(pois, rooms)


def top(index, query, k=5):
    return [r["id"] for r in search(index, query, k)]


def test_search_ranks_synonyms_sizes_typos_and_places(index):
    assert set(top(index, "sofa")) == {"sofa-1", "sofa-2"}
    assert top(index, "couch")[0] in ("sofa-1", "sofa-2")
    assert top(index, "3 seater sofa")[0] == "sofa-1"
    assert top(index, "three-seater couch")[0] == "sofa-1"
    assert top(index, "2-seater sofa")[0] == "sofa-2"
    assert top(index, "sofa in living room")[0] == "sofa-1"
    assert top(index, "sofa in living room") == ["sofa-1"]
    assert top(index, "sofa in bedroom") == ["sofa-2"]
    assert top(index, "fridge")[0] == "fridge-1"
    assert top(index, "refrigarator")[0] == "fridge-1"  # typo
    assert top(index, "sofaa")[0] in ("sofa-1", "sofa-2")  # typo
    assert top(index, "tv")[0] == "tv-1"
    assert top(index, "where can I sit")[0] in ("sofa-1", "sofa-2")
    assert top(index, "double bed")[0] == "bed-1"
    assert top(index, "bedroom")[0] == "room-b"
    assert top(index, "tv near the living room") == ["tv-1"]


def test_search_returns_nothing_for_unknown_words(index):
    assert search(index, "quantum") == []
    assert search(index, "xyzzy plugh") == []
    assert search(index, "the") == []
    assert search(index, "") == []


def test_normalise_rules():
    assert normalise("3-Seater Sofas!") == ["3seater", "sofa"]
    assert normalise("three seat couch") == ["3seater", "couch"]
    assert normalise("Where is the fridge?") == ["fridge"]


def test_route_between_pois_uses_the_doorway(built, world):
    contract, _ = built
    grid = world[3]
    sofa = of_class(contract, "sofa")[0]
    a = sofa["standing_point"]["xy_m"]
    b = next(p for p in of_class(contract, "bed") if p["room"] != sofa["room"])
    b = b["standing_point"]["xy_m"]  # the bed in the other room
    r = route(grid, a, b)
    assert r.polyline is not None and r.length_m > math.dist(a, b) - 1e-6
    assert any(
        abs(p[0] - 6.1) < 0.6 and 1.9 < p[1] < 3.1 for p in np.vstack([r.polyline, [(6.1, 2.5)]])
    )


NODE_DRIVER = """
const fs = require('fs');
const html = fs.readFileSync(process.argv[1], 'utf8');
const logic = html.match(/<script id="logic">([\\s\\S]*?)<\\/script>/)[1];
const raw = html.match(/<script id="data" type="application\\/json">([\\s\\S]*?)<\\/script>/)[1];
const data = JSON.parse(raw.replace(/<\\\\\\//g, '</'));
const m = {exports: {}};
new Function('module', logic)(m);
const {search, route, makeGrid, normalise} = m.exports;
const jobs = JSON.parse(process.argv[2]);
const g = makeGrid(data.grid);
const out = {routes: jobs.routes.map(([a, b]) => { const r = route(g, a, b);
  return r.found ? {found: true, length: r.length_m, poly: r.polyline,
    steps: r.steps.map((s) => s.text)} : {found: false}; }),
  searches: jobs.queries.map((q) => search(data.index, q, 5).map((h) => [h.id, h.score])),
  tokens: jobs.queries.map((q) => normalise(q))};
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_html_planner_and_search_match_python(built, world, tmp_path):
    """The JavaScript in nav_demo.html gives the Python planner's routes and search ranks."""
    contract, room_map = built
    grid = world[3]
    cv2.imwrite(str(tmp_path / "frame.jpg"), np.full((HEIGHT, WIDTH, 3), 90, np.uint8))
    write_outputs(contract, grid, room_map, tmp_path, lambda i: tmp_path / "frame.jpg")
    assert (tmp_path / "pois" / "rooms.png").exists() and (tmp_path / "pois" / "thumbs").is_dir()
    assert "http://" not in (tmp_path / "nav_demo.html").read_text().replace(
        "http://www.w3.org", ""
    )
    pois = contract["pois"]
    pairs = [
        [contract["start_xy_m"], p["standing_point"]["xy_m"]]
        for p in pois
        if p["standing_point"] is not None
    ]
    pairs += [
        [a["standing_point"]["xy_m"], b["standing_point"]["xy_m"]]
        for a, b in zip(pois, pois[::-1], strict=False)
    ]
    pairs += [[[3.0, 2.5], [9.0, 4.0]], [[0.8, 1.3], [8.0, 0.5]], [[50.0, 50.0], [3.0, 2.5]]]
    queries = [
        "sofa",
        "3 seater sofa",
        "double bed",
        "bed in bedroom",
        "bedrom",
        "quantum",
        "sofa near bed",
    ]
    jobs = {"routes": pairs, "queries": queries}
    done = subprocess.run(
        ["node", "-e", NODE_DRIVER, str(tmp_path / "nav_demo.html"), json.dumps(jobs)],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    for (a, b), js in zip(pairs, got["routes"], strict=True):
        py = route(grid, a, b)
        assert js["found"] == (py.polyline is not None)
        if py.polyline is not None:
            assert js["length"] == pytest.approx(py.length_m, abs=1e-6)
            assert np.allclose(js["poly"], py.polyline, atol=1e-6)
            assert js["steps"] == [s["text"] for s in py.steps]
    index = contract["search"]["docs"]
    for q, js, tokens in zip(queries, got["searches"], got["tokens"], strict=True):
        assert tokens == normalise(q)
        assert [(i, s) for i, s in js] == [(r["id"], r["score"]) for r in search(index, q, 5)]
