"""Viewer bundle: the navigation grid, POIs, rooms, search index and frame transforms of one
run in a single ``nav_bundle.json`` that ``viewer_kit/navkit.js`` loads in a browser.

Input: ``NavGrid`` (``navmap.load_navgrid``) and the ``pois.json`` contract (``spacegen.pois``),
both in the floor frame (x, y metres on the floor, z up, floor z = 0).

Output ``<out>/``: ``nav_bundle.json`` and ``thumbs/<poi id>.jpg``. Schema (``version`` 1):

- ``schema`` "spacegen.nav_bundle", ``version``, ``run``, ``units`` {"floor": "metres"}.
- ``grid``: ``origin_xy`` (lower-left corner of cell [0, 0], metres), ``cell`` (metres), ``ny``,
  ``nx``, ``params`` (``snap_limit`` m, ``clearance_weight``, ``clearance_preferred`` m),
  ``encoding`` "rle-base64", ``clear_b64``: the clearance layer (uint8, cells; 0 = not walkable,
  so walkable = clearance above 0), row-major ``[iy, ix]`` with row 0 = smallest y, run-length
  coded as (value, count <= 255) byte pairs then base64.
- ``transforms``: ``world_to_floor`` {rotation (3x3), origin, metres_per_unit; floor = (world -
  origin) @ rotation.T * metres_per_unit}; ``viewer_from_world`` (16 numbers, row-major 4x4 SfM
  world -> web-viewer space, or null), ``viewer_from_world_source`` (text), ``viewer_fallback``
  {metres_per_viewer_unit} used when the matrix is null, ``eye_height_m`` (1.5).
- ``start_xy_m``: the first camera position; ``camera_path_xy_m``: every 5th camera (metres).
- ``pois[]``: ``id``, ``label``, ``category``, ``aliases``, ``hints``, ``kind``, ``confidence``,
  ``room``, ``centre_m`` [x, y, z], ``box`` {centre_m, size_m, yaw_rad,
  footprint_m}, ``standing_point`` {xy_m, distance_m} or null,
  ``view`` {position_m, look_at_m} (floor frame, metres),
  ``thumbnail`` (path relative to the bundle) or null, ``route_from_start`` {found, length_m}.
- ``rooms[]``: ``id``, ``label``, ``aliases``, ``confidence``, ``polygon_m``, ``area_m2``,
  ``centre_m``, ``standing_point``, ``route_from_start``, ``pois`` (ids), ``room_images``.
  Ids and labels are generic ("Room A", "Room B", ... by area, largest first; no name is
  guessed from the contents); the user names rooms in the viewer. ``room_images``: up to 12
  frames whose camera centre lies inside ``polygon_m``, spread along the walk, each
  ``{frame, t_s, centre_m, thumbnail}`` (``thumbnail`` = small jpg under ``room_thumbs/``,
  relative to the bundle; null when no image folder was given).
- ``doorways[]``: one per doorway between two rooms: ``id`` ("door-A-B"), ``rooms`` (the two
  room ids), ``centre_m`` ([x, y, 0], floor metres, z up), ``width_m``, ``source``
  ("watershed": boundary of the two room labels; "reflector": a doorway plane of
  ``reflectors.py`` lies within 0.6 m of it and gives centre and width).
- ``mesh`` (optional): ``{url, frame}``, a GLB of the scene in the floor frame (z up, metres)
  copied next to the bundle for wall collision; ``transforms.viewer_from_floor`` (16 numbers,
  row-major 4x4 floor frame -> viewer space) places it. The viewer keeps the splat as the
  picture and uses the mesh only to stop the camera at walls.
- ``search``: ``docs[]`` as in ``pois_search`` (the index of ``pois.json``).
- ``provenance``: source folders and how the viewer-space matrix was obtained.

**Viewer-space matrix.** The web viewer maps SfM world to its space with
``viewer = A @ rotation_v @ (world - origin_v) / camera_height`` (A: (x, y, z) -> (x, z, -y)),
where ``rotation_v`` is the run's scene-frame rotation spun about up so the plan's long axis runs
along x (``web-viewer/tools/build_scene.py``: ``yaw_to_principal_axes``, ``viewer_from_world``).
`viewer_from_world_builder` repeats that arithmetic; a ``meta.json`` the viewer built is
preferred because it is the matrix the viewer really uses.
"""

from __future__ import annotations

import base64
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np

from .contracts import write_text_atomic
from .navmap import NavGrid
from .pois_rooms import find_doorways, room_images, split_rooms
from .pois_search import build_index

SCHEMA = "spacegen.nav_bundle"
VERSION = 1
EYE_HEIGHT_M = 1.5
# aligned (x, y, z up) -> three.js (x, y up, z toward the viewer), as in the web viewer
ALIGNED_TO_VIEWER = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def rle_encode(values: np.ndarray) -> bytes:
    """Run-length code a uint8 array as (value, count) byte pairs, count in 1..255."""
    flat = np.asarray(values, np.uint8).ravel()
    if flat.size == 0:
        return b""
    change = np.flatnonzero(np.diff(flat)) + 1
    starts = np.concatenate(([0], change))
    lengths = np.diff(np.concatenate((starts, [flat.size])))
    out = bytearray()
    for start, length in zip(starts, lengths, strict=True):
        while length > 0:
            n = min(int(length), 255)
            out += bytes((int(flat[start]), n))
            length -= n
    return bytes(out)


def rle_decode(data: bytes, size: int) -> np.ndarray:
    pairs = np.frombuffer(data, np.uint8).reshape(-1, 2)
    out = np.repeat(pairs[:, 0], pairs[:, 1])
    if out.size != size:
        raise ValueError(f"run-length data holds {out.size} cells, expected {size}")
    return out


def grid_record(grid: NavGrid) -> dict:
    """The ``grid`` entry. Walkable must equal clearance > 0 (checked), so one layer is enough."""
    clearance = grid.layers["clearance"].astype(np.uint8)
    walkable = grid.layers["walkable"].astype(bool)
    if not np.array_equal(clearance > 0, walkable):
        raise ValueError("clearance > 0 does not equal walkable; the bundle cannot drop a layer")
    return {
        "origin_xy": [float(v) for v in grid.origin_xy],
        "cell": float(grid.cell),
        "ny": int(grid.shape[0]),
        "nx": int(grid.shape[1]),
        "params": {
            "snap_limit": grid.params.get("snap_limit", 0.5),
            "clearance_weight": grid.params.get("clearance_weight", 2.0),
            "clearance_preferred": grid.params.get("clearance_preferred", 0.5),
        },
        "encoding": "rle-base64",
        "clear_b64": base64.b64encode(rle_encode(clearance)).decode(),
    }


def read_ply_plan_points(path) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian means (n, 3) and opacities in 0..1 of a binary 3DGS PLY (memory-mapped)."""
    path = Path(path)
    with open(path, "rb") as stream:
        lines = []
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            lines.append(line.decode("ascii").strip())
            if lines[-1] == "end_header":
                break
        offset = stream.tell()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"{path}: only binary little-endian PLY is supported")
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4"}
    count, fields = 0, []
    for line in lines:
        parts = line.split()
        if parts[:2] == ["element", "vertex"]:
            count = int(parts[2])
        elif parts[0] == "property":
            fields.append((parts[2], types[parts[1]]))
    data = np.memmap(path, np.dtype(fields), mode="r", offset=offset, shape=(count,))
    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(data["opacity"], np.float64)))
    keep = np.isfinite(xyz).all(axis=1)
    return xyz[keep], opacity[keep]


def viewer_from_world_builder(
    scene_frame: dict, xyz: np.ndarray, opacity: np.ndarray
) -> np.ndarray:
    """4x4 SfM world -> viewer, with the arithmetic of the web viewer's ``build_scene.py``:
    spin the scene-frame rotation about up (opacity-weighted principal axis of the plan along
    x), swap axes to y up and divide by the camera height (world units)."""
    rotation = np.array(scene_frame["rotation"], float)
    origin = np.array(scene_frame["origin"], float)
    plan = (xyz - origin) @ rotation[:2].T
    centred = plan - np.average(plan, axis=0, weights=opacity)
    cov = (centred * opacity[:, None]).T @ centred / opacity.sum()
    _, vectors = np.linalg.eigh(cov)
    angle = math.atan2(vectors[1, 1], vectors[0, 1])
    c, s = math.cos(angle), math.sin(angle)
    spin = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    linear = ALIGNED_TO_VIEWER @ (spin @ rotation) / float(scene_frame["camera_height"])
    matrix = np.eye(4)
    matrix[:3, :3] = linear
    matrix[:3, 3] = -linear @ origin
    return matrix


def _slim_poi(poi: dict) -> dict:
    box = poi.get("box") or {}
    return {
        "id": poi["id"],
        "label": poi["label"],
        "category": poi.get("category"),
        "aliases": poi.get("aliases", []),
        "hints": poi.get("hints", []),
        "kind": poi.get("kind", "object"),
        "confidence": poi.get("confidence", 0.0),
        "room": poi.get("room"),
        "centre_m": poi["centre_m"],
        "box": {k: box[k] for k in ("centre_m", "size_m", "yaw_rad", "footprint_m") if k in box},
        "standing_point": None
        if not poi.get("standing_point")
        else {
            "xy_m": poi["standing_point"]["xy_m"],
            "distance_m": poi["standing_point"].get("distance_m"),
        },
        "view": None
        if not poi.get("view")
        else {
            "position_m": poi["view"]["position_m"],
            "look_at_m": poi["view"]["look_at_m"],
        },
        "thumbnail": poi.get("thumbnail"),
        "route_from_start": poi.get("route_from_start"),
    }


def _slim_room(room: dict) -> dict:
    keys = ("id", "label", "aliases", "confidence", "polygon_m", "area_m2", "centre_m", "pois")
    out = {k: room.get(k) for k in keys}
    out["room_images"] = room.get("room_images", [])
    out["aliases"] = room.get("aliases", [])
    out["standing_point"] = (
        None if not room.get("standing_point") else {"xy_m": _xy(room["standing_point"])}
    )
    out["route_from_start"] = room.get("route_from_start")
    return out


def upgrade_rooms(contract: dict, grid: NavGrid, openings=()) -> dict:
    """A copy of an older ``pois.json`` whose rooms carry content-guessed names and ids, with
    generic ids (``pois_rooms.room_name``), ``doorways`` and rebuilt search documents.

    The room split is recomputed from ``grid`` with the contract's own config (it is
    deterministic); each old room is matched to the new one with the same ``centre_m``
    (within 5 cm). POIs follow their room. A room a person named (``named_by`` "manual")
    keeps that name as its label, its id still becomes generic.
    """
    from .config import PoiConfig

    config = contract.get("provenance", {}).get("config", {})
    cfg = PoiConfig(**{k: v for k, v in config.items() if k in PoiConfig.__dataclass_fields__})
    door_planes = [o for o in openings if o["kind"] == "doorway"]
    room_map = split_rooms(grid, cfg, door_planes)
    new_by_centre = list(room_map.rooms)

    mapping, rooms = {}, []
    for old in contract["rooms"]:
        match = min(
            new_by_centre,
            key=lambda r: math.dist(r["centre_m"], old["centre_m"]),
        )
        if math.dist(match["centre_m"], old["centre_m"]) > 0.05:
            raise ValueError(f"room {old['id']} has no match in the recomputed split")
        mapping[old["id"]] = match["id"]
        room = {**old, "id": match["id"], "label": match["id"], "aliases": [], "confidence": 1.0}
        if old.get("named_by") == "manual":
            room["label"], room["aliases"] = old["label"], old.get("aliases", [])
        for key in (
            ("contents", "auto_label", "named_by") if old.get("named_by") != "manual" else ()
        ):
            room.pop(key, None)
        rooms.append(room)
    rooms.sort(key=lambda r: r["id"].removeprefix("Room ").rjust(3))
    pois = [{**p, "room": mapping.get(p.get("room"), p.get("room"))} for p in contract["pois"]]
    for room in rooms:
        room["pois"] = [p["id"] for p in pois if p["room"] == room["id"]]

    out = dict(contract)
    out["rooms"], out["pois"] = rooms, pois
    out["doorways"] = find_doorways(grid, room_map, door_planes)
    out["search"] = {**contract.get("search", {}), "docs": build_index(pois, rooms)}
    return out


def viewer_from_floor(grid: NavGrid, viewer_from_world: list[float]) -> list[float]:
    """Row-major 4x4 from the floor frame (the mesh's) to viewer space:
    ``viewer_from_world`` after ``world = floor / metres_per_unit @ rotation + origin``."""
    world_from_floor = np.eye(4)
    world_from_floor[:3, :3] = np.asarray(grid.rotation, float).T / float(grid.mpu)
    world_from_floor[:3, 3] = np.asarray(grid.origin, float)
    matrix = np.asarray(viewer_from_world, float).reshape(4, 4) @ world_from_floor
    return [round(float(v), 9) for v in matrix.ravel()]


def camera_frames(cameras_json, frames_json, grid: NavGrid) -> list[dict]:
    """Frames for `pois_rooms.room_images`: ``name``, ``t_s`` (from ``frames.json``) and the
    camera centre in the floor frame (from ``cameras.json``: OpenCV world -> camera 4x4),
    in capture order (``frames.json`` order)."""
    cams = {c["name"]: c for c in json.loads(Path(cameras_json).read_text())["cameras"]}
    times = {
        f["name"]: f["timestamp_s"] for f in json.loads(Path(frames_json).read_text())["frames"]
    }
    out = []
    for name in sorted(cams, key=lambda n: times.get(n, math.inf)):
        if name not in times:
            continue
        w2c = np.asarray(cams[name]["world_to_camera"], float)
        world = -w2c[:3, :3].T @ w2c[:3, 3]
        out.append({"name": name, "t_s": times[name], "centre_m": grid.to_floor(world).tolist()})
    return out


def write_room_thumbs(out_dir, rooms: list[dict], images_dir, width: int = 160) -> int:
    """Small jpg of every frame listed in a room's ``room_images`` under ``room_thumbs/``;
    sets ``thumbnail`` on each entry. Returns the bytes written."""
    out = Path(out_dir) / "room_thumbs"
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for room in rooms:
        slug = room["id"].lower().replace(" ", "-")
        for item in room["room_images"]:
            image = cv2.imread(str(Path(images_dir) / item["frame"]))
            if image is None:
                item["thumbnail"] = None
                continue
            scale = width / image.shape[1]
            small = cv2.resize(
                image, (width, round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA
            )
            path = out / f"{slug}-{Path(item['frame']).stem}.jpg"
            cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 70])
            item["thumbnail"] = f"room_thumbs/{path.name}"
            total += path.stat().st_size
    return total


def _xy(standing: dict | list) -> list:
    return standing["xy_m"] if isinstance(standing, dict) else standing


def build_bundle(
    run: str,
    grid: NavGrid,
    contract: dict,
    viewer_from_world: list[float] | None = None,
    viewer_source: str = "none: the viewer must pass viewer_from_world to createNavKit",
    metres_per_viewer_unit: float | None = None,
    provenance: dict | None = None,
) -> dict:
    """The ``nav_bundle.json`` content (see the module docstring)."""
    pois = [_slim_poi(p) for p in contract["pois"]]
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "run": run,
        "units": {
            "floor": "metres",
            "frame": "x, y on the floor (y up on the map), z up, floor z = 0",
        },
        "grid": grid_record(grid),
        "transforms": {
            "world_to_floor": {
                "rotation": np.asarray(grid.rotation, float).tolist(),
                "origin": np.asarray(grid.origin, float).tolist(),
                "metres_per_unit": float(grid.mpu),
                "formula": "floor = (world - origin) @ rotation.T * metres_per_unit",
            },
            "viewer_from_world": viewer_from_world,
            "viewer_from_world_source": viewer_source,
            "viewer_fallback": {"metres_per_viewer_unit": metres_per_viewer_unit or EYE_HEIGHT_M},
            "eye_height_m": EYE_HEIGHT_M,
        },
        "start_xy_m": contract["start_xy_m"],
        "camera_path_xy_m": np.round(grid.camera_path_xy[::5], 3).tolist(),
        "pois": pois,
        "rooms": [_slim_room(r) for r in contract["rooms"]],
        "doorways": [
            {k: d[k] for k in ("id", "rooms", "centre_m", "width_m", "source")}
            for d in contract.get("doorways", [])
        ],
        "search": {"docs": contract["search"]["docs"]},
        "provenance": provenance or {},
    }


def write_bundle(out_dir, bundle: dict, pois_dir=None) -> dict:
    """Write ``nav_bundle.json`` and copy the thumbnails of ``pois_dir/thumbs`` next to it.
    Returns sizes in bytes."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    thumbs = 0
    if pois_dir is not None and (Path(pois_dir) / "thumbs").is_dir():
        (out / "thumbs").mkdir(exist_ok=True)
        for poi in bundle["pois"]:
            source = Path(pois_dir) / (poi["thumbnail"] or "")
            if poi["thumbnail"] and source.is_file():
                shutil.copyfile(source, out / poi["thumbnail"])
                thumbs += source.stat().st_size
            else:
                poi["thumbnail"] = None
    text = json.dumps(bundle, separators=(",", ":"))
    write_text_atomic(out / "nav_bundle.json", text)
    return {"bundle_bytes": len(text.encode()), "thumbnail_bytes": thumbs}


def export_bundle(
    name: str,
    nav_dir,
    pois_dir,
    out_dir,
    viewer_meta=None,
    scene_frame=None,
    splat_ply=None,
    add_to_meta: bool = False,
    depth_dir=None,
    cameras_json=None,
    frames_json=None,
    images_dir=None,
    mesh_glb=None,
) -> dict:
    """Read ``nav_dir`` (``grid.json`` + ``grid.npz``) and ``pois_dir`` (``pois.json``,
    ``thumbs/``), choose the viewer-space matrix and write the bundle into ``out_dir``.

    The matrix comes from, in order: ``viewer_meta`` (the ``meta.json`` the web viewer built
    for this scene: exact), ``scene_frame`` + ``splat_ply`` (the viewer's arithmetic
    repeated, see `viewer_from_world_builder`), or nothing (the viewer then passes its own
    matrix to ``createNavKit``). With ``add_to_meta`` the bundle's URL is added to
    ``viewer_meta``. ``mesh_glb`` is copied to the bundle and placed with ``viewer_from_floor``.
    ``depth_dir`` (``reflectors.json``) gives doorway planes when an older
    ``pois.json`` is upgraded; ``cameras_json`` + ``frames_json`` (+ ``images_dir`` for thumbnails)
    give each room's ``room_images``. Returns ``{"out", "pois", "rooms", "doorways",
    "bundle_bytes", "thumbnail_bytes"}``.
    """
    from .navmap import load_navgrid

    if add_to_meta and not viewer_meta:
        raise ValueError("add_to_meta needs viewer_meta")
    grid = load_navgrid(nav_dir)
    contract = json.loads((Path(pois_dir) / "pois.json").read_text())
    if "doorways" not in contract:  # built before generic room ids: recompute (CPU only)
        from .navmap import load_openings

        openings = load_openings(depth_dir) if depth_dir else []
        contract = upgrade_rooms(contract, grid, openings)
    if cameras_json and frames_json:
        found = room_images(contract["rooms"], camera_frames(cameras_json, frames_json, grid))
        for room in contract["rooms"]:
            room["room_images"] = [dict(i, thumbnail=None) for i in found[room["id"]]]

    matrix, source, unit, provenance = (
        None,
        "none: pass viewer_from_world to createNavKit",
        None,
        {},
    )
    frame = json.loads(Path(scene_frame).read_text()) if scene_frame else None
    if frame is not None:
        unit = float(frame["camera_height"]) * grid.mpu
    if viewer_meta:
        meta = json.loads(Path(viewer_meta).read_text())
        matrix = [float(v) for v in meta["viewer_from_world"]]
        source = "meta.json of the web viewer's scene (exact)"
        provenance["viewer_meta"] = str(viewer_meta)
    elif frame is not None and splat_ply:
        xyz, opacity = read_ply_plan_points(splat_ply)
        matrix = viewer_from_world_builder(frame, xyz, opacity).flatten().tolist()
        source = (
            "web-viewer tools/build_scene.py arithmetic from scene_frame.json and the splat PLY"
        )
        provenance |= {"scene_frame": str(scene_frame), "splat_ply": str(splat_ply)}

    provenance |= {"nav": str(nav_dir), "pois": str(pois_dir)}
    bundle = build_bundle(name, grid, contract, matrix, source, unit, provenance)
    if mesh_glb:
        if matrix is None:
            raise ValueError("mesh_glb needs a viewer-space matrix (viewer_meta or scene_frame)")
        bundle["transforms"]["viewer_from_floor"] = viewer_from_floor(grid, matrix)
        bundle["mesh"] = {"url": Path(mesh_glb).name, "frame": "floor frame, metres, z up"}
    sizes = write_bundle(out_dir, bundle, pois_dir)
    if mesh_glb:
        shutil.copyfile(mesh_glb, Path(out_dir) / Path(mesh_glb).name)
    if images_dir:
        sizes["room_thumbnail_bytes"] = write_room_thumbs(out_dir, bundle["rooms"], images_dir)
        write_text_atomic(
            Path(out_dir) / "nav_bundle.json", json.dumps(bundle, separators=(",", ":"))
        )
    if add_to_meta:
        meta = json.loads(Path(viewer_meta).read_text())
        meta["nav"] = {"url": "nav_bundle.json", "bytes": sizes["bundle_bytes"], "version": 1}
        write_text_atomic(viewer_meta, json.dumps(meta, indent=1))

    return {
        "out": str(out_dir),
        "pois": len(bundle["pois"]),
        "rooms": len(bundle["rooms"]),
        "doorways": len(bundle["doorways"]),
        **sizes,
    }
