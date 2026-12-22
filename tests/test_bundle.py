"""Real geometry/media export and production coordinate/schema integration tests."""

import base64
import json
import logging
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import av
import numpy as np
import pytest
from PIL import Image
from plyfile import PlyData, PlyElement

from src.bundle import run
from src.bundle.export import building_outline, viewer_poses, write_glb, write_maps, write_video
from src.bundle.geometry import (
    estimate_frame,
    floating_faces,
    grid_record,
    navigation,
    read_mesh,
    room_records,
    save_geometry,
    start_view,
    transform,
)
from src.bundle.schema import validate_index, validate_scene


def geometry_fixture():
    # OpenCV camera looking horizontally, with up = world +z; independent floor at z=0.
    c2w = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 1.5], [0.0, 0.0, 0.0, 1.0]]
    )
    camera = SimpleNamespace(
        world_to_camera=np.linalg.inv(c2w),
        width=64,
        height=48,
        intrinsics=np.array([[40.0, 0.0, 32.0], [0.0, 40.0, 24.0], [0.0, 0.0, 1.0]]),
    )
    # Dense regular floor mesh (needed for a representative height distribution).
    x, y = np.meshgrid(np.linspace(-2, 2, 21), np.linspace(-2, 2, 21))
    vertices = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    faces = []
    for j in range(20):
        for i in range(20):
            a = j * 21 + i
            faces.extend([[a, a + 1, a + 21], [a + 1, a + 22, a + 21]])
    return camera, vertices, np.asarray(faces, np.int32)


def test_floor_mesh_splat_camera_label_share_exact_transform(tmp_path):
    camera, vertices, faces = geometry_fixture()
    frame = estimate_frame([camera], vertices)
    world = np.array([0.4, 0.8, 0.7])
    direct = transform(world, frame["viewer_from_world"])
    via_floor = transform(transform(world, frame["floor_from_world"]), frame["viewer_from_floor"])
    np.testing.assert_allclose(direct, via_floor, atol=1e-10)
    np.testing.assert_allclose(direct, [0.4 / 1.5, 0.7 / 1.5, -0.8 / 1.5], atol=1e-10)
    solution = SimpleNamespace(cameras=[camera], image_paths=[Path("frame.jpg")])
    pose = viewer_poses(solution, frame, [3.2])[0]
    np.testing.assert_allclose(pose["p"], [0, 1, 0], atol=1e-10)
    assert np.isclose(np.linalg.norm(pose["q"]), 1)
    floor = transform(vertices, frame["floor_from_world"])
    write_glb(tmp_path / "mesh_web.glb", floor, faces)
    # Decode the standard GLB buffers independently of any private frontend checkout.
    data = (tmp_path / "mesh_web.glb").read_bytes()
    assert struct.unpack_from("<4sII", data) == (b"glTF", 2, len(data))
    size, kind = struct.unpack_from("<I4s", data, 12)
    assert kind == b"JSON"
    doc = json.loads(data[20 : 20 + size])
    binary_size, kind = struct.unpack_from("<I4s", data, 20 + size)
    assert kind == b"BIN\0"
    binary = data[28 + size : 28 + size + binary_size]
    positions = np.frombuffer(
        binary,
        "<f4",
        count=len(vertices) * 3,
        offset=doc["bufferViews"][0]["byteOffset"],
    ).reshape(-1, 3)
    indices = np.frombuffer(
        binary,
        "<u4",
        count=faces.size,
        offset=doc["bufferViews"][1]["byteOffset"],
    ).reshape(-1, 3)
    np.testing.assert_allclose(positions[indices], floor[faces], atol=1e-6)


def test_mesh_navigation_maps_and_grid_encoding(tmp_path):
    camera, vertices, faces = geometry_fixture()
    frame = estimate_frame([camera], vertices)
    grid = navigation(vertices, faces, np.array([[0, 0, 1.5]]), 0.1)
    assert grid["walk"].sum() > 500
    rooms = room_records(grid)
    assert rooms and rooms[0]["area_m2"] > 5
    for room in rooms:
        ix, iy = (
            (np.asarray(room["standing_point"]["xy_m"]) - grid["origin"]) / grid["cell"]
        ).astype(int)
        assert grid["rooms"][iy, ix] == int(room["id"].split("-")[-1])
    minimap, walkable = write_maps(
        vertices, np.full(vertices.shape, 150, np.uint8), frame, grid, tmp_path
    )
    assert minimap["z"][0] < 0 < minimap["z"][1]
    assert walkable["share"] > 0
    with Image.open(tmp_path / "walkable.png") as image:
        allowed = np.array(image)[::-1] > 127
    # The outline covers every walkable cell (and what lies between them), never less.
    assert allowed[grid["walk"]].all()
    np.testing.assert_array_equal(allowed, building_outline(grid["walk"], grid["cell"]))
    record = grid_record(grid)
    decoded = np.frombuffer(base64.b64decode(record["clear_b64"]), np.uint8).reshape(
        grid["walk"].shape
    )
    np.testing.assert_array_equal(decoded > 0, grid["walk"])


def test_navigation_snaps_nearby_capture_without_inventing_floor():
    _, vertices, faces = geometry_fixture()
    baseline = navigation(vertices, faces, np.array([[0, 0, 1.5]]), 0.1)
    # Camera just outside the reconstructed floor still observes that floor.
    snapped = navigation(vertices, faces, np.array([[2.4, 0, 1.5]]), 0.1)
    assert snapped["walk"].sum() == baseline["walk"].sum()
    with pytest.raises(ValueError, match="No mesh-supported navigable floor"):
        navigation(vertices, faces, np.array([[4.0, 0, 1.5]]), 0.1)


def test_navigation_room_labels_do_not_cross_wall():
    # Two broad floor rooms with a full-height support gap between them.
    vertices = np.array([[x, y, 0.0] for y in range(11) for x in range(11)], float)
    faces = []
    for y in range(10):
        for x in range(10):
            if x == 4:  # missing floor strip forms an impassable wall/barrier
                continue
            a = y * 11 + x
            faces.extend(([a, a + 1, a + 11], [a + 1, a + 12, a + 11]))
    grid = navigation(
        vertices, np.asarray(faces, np.int32), np.array([[2.0, 5.0, 1.0], [8.0, 5.0, 1.0]]), 0.1
    )
    left = grid["rooms"][grid["walk"] & (np.indices(grid["walk"].shape)[1] < 45)]
    right = grid["rooms"][grid["walk"] & (np.indices(grid["walk"].shape)[1] > 55)]
    assert left.size and right.size
    assert set(np.unique(left)) & set(np.unique(right)) == set()


def test_real_video_encoder_preserves_capture_timeline(tmp_path):
    paths = []
    for i, color in enumerate(("red", "green", "blue")):
        path = tmp_path / f"{i}.jpg"
        Image.new("RGB", (64, 48), color).save(path)
        paths.append(path)
    info = write_video(paths, [0.0, 0.25, 0.5], tmp_path / "capture.mp4")
    assert info["width"] == 64 and info["height"] == 48
    assert info["duration_s"] == pytest.approx(0.75, abs=0.04)
    with av.open(str(tmp_path / "capture.mp4")) as container:
        frames = list(container.decode(video=0))
    assert len(frames) >= 20
    assert frames[-1].time == pytest.approx(0.73333, abs=0.04)


def test_missing_labels_is_error_not_success(tmp_path):
    ctx = SimpleNamespace(
        output_root=tmp_path, config={"scene": {"id": "a"}}, logger=logging.getLogger()
    )
    ctx.stage_dir = lambda name: tmp_path
    with pytest.raises(FileNotFoundError):
        run(ctx)


def test_index_requires_production_fields():
    with pytest.raises(ValueError):
        validate_index({"scenes": [{"id": "a"}]})


def test_full_bundle_real_converter_and_schema(tmp_path):
    # No mock converter/model. This test runs only with installed submission Node dependencies.
    root = Path(__file__).resolve().parents[1]
    modules = Path(os.environ.get("MAKE_TWIN_TEST_NODE_MODULES", root / "node_modules"))
    if not (modules / "@playcanvas/splat-transform/bin/cli.mjs").exists():
        pytest.skip("submission npm ci not run; real converter integration unavailable")
    camera, vertices, faces = geometry_fixture()
    for name in ("geometry", "labeling", "training", "ingest"):
        (tmp_path / name).mkdir()
    vertex = np.empty(len(vertices), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    for j, k in enumerate(("x", "y", "z")):
        vertex[k] = vertices[:, j]
    face = np.empty(len(faces), dtype=[("vertex_indices", "i4", (3,))])
    face["vertex_indices"] = faces
    PlyData([PlyElement.describe(vertex, "vertex"), PlyElement.describe(face, "face")]).write(
        tmp_path / "geometry/mesh.ply"
    )
    read_mesh(tmp_path / "geometry/mesh.ply")
    names = (
        ["x", "y", "z", "opacity"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    splat = np.zeros(64, dtype=[(n, "f4") for n in names])
    splat["x"] = np.linspace(-1, 1, 64)
    splat["opacity"] = 2
    splat["rot_0"] = 1
    for i in range(3):
        splat[f"scale_{i}"] = -3
    PlyData([PlyElement.describe(splat, "vertex")]).write(tmp_path / "training/scene.ply")
    image = tmp_path / "ingest/frame.jpg"
    Image.new("RGB", (64, 48), "grey").save(image)
    (tmp_path / "ingest/frames.json").write_text(
        json.dumps({"frames": [{"name": image.name, "timestamp_s": 0.0}]})
    )
    frame = estimate_frame([camera], vertices)
    grid = navigation(vertices, faces, np.array([[0, 0, 1.5]]))
    save_geometry(tmp_path / "labeling", frame, grid)
    position = [0.4, 0.8, 0.7]
    center = transform(position, frame["floor_from_world"]).tolist()
    poi = {
        "id": "sign-1",
        "label": "Laboratory 4",
        "category": "room sign",
        "kind": "object",
        "confidence": 0.9,
        "aliases": [],
        "hints": [],
        "room": "room-1",
        "position": position,
        "centre_m": center,
        "box": {"centre_m": center},
        "standing_point": {"xy_m": [0.0, 0.0]},
        "view": None,
        "thumbnail": None,
        "route_from_start": None,
    }
    for name, data in [
        ("pois", {"version": 1, "pois": [poi]}),
        ("rooms", {"rooms": room_records(grid)}),
        ("coverage", []),
    ]:
        (tmp_path / f"labeling/{name}.json").write_text(json.dumps(data))

    class Context:
        output_root = tmp_path
        config: ClassVar = {
            "scene": {"id": "test", "title": "Test"},
            "bundle": {"sog_max_sh": 0, "node_modules_dir": str(modules)},
        }
        logger = logging.getLogger()

        def stage_dir(self, name):
            p = tmp_path / name
            p.mkdir(exist_ok=True)
            return p

        def load_solution(self):
            return SimpleNamespace(cameras=[camera], image_paths=[image])

    run(Context())
    out = tmp_path / "bundle/assets/test"
    validate_scene(out)
    validate_index(json.loads((out.parent / "index.json").read_text()))
    bundle = tmp_path / "bundle"
    assert {p.name for p in bundle.iterdir()} == {"assets", "manifest.json"}
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert set(manifest["files"]) == {
        str(p.relative_to(bundle)) for p in (bundle / "assets").rglob("*") if p.is_file()
    }
    assert not any(
        p.suffix in {".js", ".mjs", ".ts", ".css", ".html", ".map"} for p in bundle.rglob("*")
    )
    assert not any(p.is_symlink() for p in (tmp_path / "bundle").rglob("*"))


def tiered_fixture():
    """Seating-like floor: 0.2 m steps down from x=0 to x=6, a flat lower floor to x=10, and a
    0.5 m high bed (top and sides) on the lower floor at x 7.5..8.5, y 2..3. Floor metres z up."""
    vertices, faces = [], []

    def quad(a, b, c, d):
        start = len(vertices)
        vertices.extend([a, b, c, d])
        faces.extend([[start, start + 1, start + 2], [start, start + 2, start + 3]])

    for i in range(40):
        for j in range(16):
            x, y = i * 0.25, j * 0.25
            z = -0.2 * min(int(x), 6)
            quad([x, y, z], [x + 0.25, y, z], [x + 0.25, y + 0.25, z], [x, y + 0.25, z])
    low, top = -1.2, -0.7
    quad([7.5, 2, top], [8.5, 2, top], [8.5, 3, top], [7.5, 3, top])
    for (x0, y0), (x1, y1) in (
        ((7.5, 2), (8.5, 2)),
        ((8.5, 2), (8.5, 3)),
        ((8.5, 3), (7.5, 3)),
        ((7.5, 3), (7.5, 2)),
    ):
        quad([x0, y0, low], [x1, y1, low], [x1, y1, top], [x0, y0, top])
    path_x = np.linspace(0.3, 9.7, 60)
    cameras = np.column_stack(
        [path_x, np.full_like(path_x, 1.2), -0.2 * np.minimum(path_x.astype(int), 6) + 1.5]
    )
    return np.asarray(vertices, float), np.asarray(faces, np.int32), cameras


def cell_of(grid, x, y):
    i, j = ((np.array([x, y]) - grid["origin"]) / grid["cell"]).astype(int)
    return j, i


def test_local_floor_follows_tiers_and_keeps_furniture_out():
    vertices, faces, cameras = tiered_fixture()
    plane = navigation(vertices, faces, cameras, 0.1, floor_mode="plane")
    local = navigation(vertices, faces, cameras, 0.1)  # auto: the floor spans 1.2 m
    # One floor plane loses the lower level; local floors keep both ends of the path.
    assert not plane["walk"][cell_of(plane, 9.0, 1.2)]
    for x in (0.5, 3.5, 9.0):
        assert local["walk"][cell_of(local, x, 1.2)], x
    assert abs(local["floor"][cell_of(local, 9.0, 1.2)] - (-1.2)) < 0.05
    assert abs(local["floor"][cell_of(local, 0.5, 1.2)]) < 0.05
    # The bed top is a raised level next to the path, never walkable floor.
    assert not local["walk"][cell_of(local, 8.0, 2.5)]


def test_local_floor_grid_exports_heights_and_a_start_on_the_lowest_floor():
    vertices, faces, cameras = tiered_fixture()
    grid = navigation(vertices, faces, cameras, 0.1)
    # The viewer's floor heights: every cell, int16 centimetres, the lower floor at -1.2 m.
    record = grid_record(grid)["floor"]
    heights = np.frombuffer(base64.b64decode(record["b64"]), "<i2").reshape(grid["walk"].shape)
    # Smoothed by 0.3 m: within a few centimetres of the measured floor away from the steps.
    assert (
        abs(heights[cell_of(grid, 9.0, 1.2)] + 120) <= 2
        and abs(heights[cell_of(grid, 0.5, 1.2)]) <= 2
    )
    # The start: on the lower floor, where the path runs, facing up the steps (toward -x).
    start, look, eye = start_view(grid, cameras)
    assert abs(start[2] - (-1.2)) < 0.05 and start[0] > 6.0
    assert look[0] < -0.9 and abs(eye - 1.5) < 0.05


def test_collider_leaves_out_floating_pieces_only():
    vertices, faces, cameras = tiered_fixture()
    grid = navigation(vertices, faces, cameras, 0.1)
    # A loose sheet 2.4 m over the lower floor; the bed top (0.5 m up) and the floor stay.
    start = len(vertices)
    sheet = [[9.0, 0.5, 1.2], [9.5, 0.5, 1.2], [9.5, 1.0, 1.2], [9.0, 1.0, 1.2]]
    vertices = np.vstack([vertices, sheet])
    faces = np.vstack([faces, [[start, start + 1, start + 2], [start, start + 2, start + 3]]])
    floating = floating_faces(vertices, faces, grid)
    assert floating[-2:].all() and not floating[:-2].any()


def test_auto_floor_mode_keeps_one_plane_for_flat_scenes():
    _, vertices, faces = geometry_fixture()
    cameras = np.array([[0, 0, 1.5], [1.0, 0.5, 1.5]])
    auto = navigation(vertices, faces, cameras, 0.1)
    plane = navigation(vertices, faces, cameras, 0.1, floor_mode="plane")
    np.testing.assert_array_equal(auto["walk"], plane["walk"])
    with pytest.raises(ValueError, match="floor_mode"):
        navigation(vertices, faces, cameras, 0.1, floor_mode="terraced")


def test_building_outline_fills_blocks_enclosed_by_aisles():
    # A 3 m seat block (not walkable) ringed by 1 m aisles: inside the building, not a hole.
    walk = np.zeros((90, 90), bool)
    walk[10:60, 10:20] = walk[10:60, 50:60] = walk[10:20, 10:60] = walk[50:60, 10:60] = True
    outline = building_outline(walk, 0.1)
    assert outline[35, 35] and outline[walk].all()
    assert not outline[0, 0] and not outline[89, 35]  # 3 m beyond the outer aisle
