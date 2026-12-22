"""Build complete portable assets matching production web-viewer SceneMeta/NavBundle."""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from src.bundle.export import (
    timestamps,
    viewer_poses,
    write_glb,
    write_maps,
    write_sog,
    write_video,
)
from src.bundle.geometry import (
    FLOATING_LIFT_M,
    floating_faces,
    grid_record,
    read_mesh,
    start_view,
    transform,
)
from src.bundle.schema import validate_index, validate_scene
from src.contracts import require_files


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _start_record(grid, frame, camera_floor):
    """meta.json ``start`` for local floors (``start_view``): viewer position and level look."""
    floor_point, look, eye = start_view(grid, camera_floor)
    viewer_from_floor = np.asarray(frame["viewer_from_floor"], float).reshape(4, 4)
    eye_point = floor_point + np.array([0.0, 0.0, eye])
    direction = viewer_from_floor[:3, :3] @ [look[0], look[1], 0.0]
    return {
        "position": transform(eye_point[None], viewer_from_floor)[0].tolist(),
        "look": (direction / np.linalg.norm(direction)).tolist(),
        "floor_xy_m": floor_point[:2].tolist(),
        "floor_z_m": float(floor_point[2]),
        "eye_height_m": eye,
        "rule": (
            "lowest floor level, at least 1 m from its edge, where most capture cameras stood; "
            "facing the higher floor"
        ),
    }


def _search_doc(item, kind):
    def tokens(text):
        return re.findall(r"\w+", str(text).lower())

    return {
        "id": item["id"],
        "type": kind,
        "label": item["label"],
        "tokens": {
            "label": tokens(item["label"]),
            "alias": [t for a in item.get("aliases", []) for t in tokens(a)],
            "category": tokens(item.get("category", kind)),
            "hint": [],
            "room": [],
        },
        "xy": item["centre_m"][:2],
        "room": item.get("room", item["id"] if kind == "room" else None),
        "confidence": item["confidence"],
        **({"polygon": item["polygon_m"]} if kind == "room" else {}),
    }


def run(ctx):
    logger = getattr(ctx, "logger", None) or logging.getLogger(__name__)
    scene = Path(ctx.output_root)
    config = ctx.config.get("bundle", {})
    scene_id = str(ctx.config.get("scene", {}).get("id", "scene"))
    if not re.fullmatch(r"[\w-]+", scene_id):
        raise ValueError("Scene id must contain only letters, numbers, underscore or hyphen")
    output = ctx.stage_dir("bundle")
    out = output / "assets" / scene_id
    out.mkdir(parents=True, exist_ok=True)
    label_root = scene / "labeling"
    # These are required completed-stage products; never fabricate missing POIs or geometry.
    require_files(
        label_root,
        ("pois.json", "rooms.json", "scene_frame.json", "navigation.npz", "coverage.json"),
        "labeling",
    )
    require_files(scene / "geometry", ("mesh.ply",), "geometry")
    require_files(scene / "training", ("scene.ply",), "training")
    pois_file = json.loads((label_root / "pois.json").read_text())
    rooms = json.loads((label_root / "rooms.json").read_text())["rooms"]
    frame = json.loads((label_root / "scene_frame.json").read_text())
    with np.load(label_root / "navigation.npz", allow_pickle=False) as data:
        grid = dict(data)
    grid["cell"] = float(grid["cell"])
    solution = ctx.load_solution()
    paths = list(map(Path, solution.image_paths))
    times = timestamps(scene, paths)
    poses = viewer_poses(solution, frame, times)
    vertices, faces, colors = read_mesh(scene / "geometry" / "mesh.ply")
    floor = transform(vertices, frame["floor_from_world"])
    progress = tqdm(total=6, desc="Bundle asset export", unit="phase")
    progress.set_postfix_str("mesh and collider")
    write_glb(out / "mesh_web.glb", floor, faces, colors)
    floating = floating_faces(floor, faces, grid)
    write_glb(out / "collider.glb", floor, faces[~floating])
    _write(
        out / "collider.json",
        {
            "source": "independent RGB-D TSDF mesh",
            "frame": "floor metres z up",
            "faces": int((~floating).sum()),
            "floating_faces_removed": int(floating.sum()),
            "rule": (
                "Reconstructed mesh triangles minus floating pieces (connected pieces other than "
                f"the largest whose lowest point is over {FLOATING_LIFT_M} m above the floor "
                "under it); no plane fitting or splat voxels"
            ),
        },
    )
    progress.update()
    progress.set_postfix_str("navigation maps")
    minimap, walkable = write_maps(vertices, colors, frame, grid, out)
    _write(
        out / "poses.json",
        {"convention": "three.js camera (y up, looking down -z)", "frames": poses},
    )
    _write(out / "pois.json", pois_file)
    _write(out / "rooms.json", {"rooms": rooms})
    for folder in ("pois_thumbs", "room_thumbs", "answers"):
        if (label_root / folder).is_dir():
            shutil.copytree(label_root / folder, out / folder, dirs_exist_ok=True, symlinks=False)
    for name in ("coverage.json", "scene_frame.json"):
        shutil.copy2(label_root / name, out / name)
    camera_floor = transform(
        np.array([np.linalg.inv(c.world_to_camera)[:3, 3] for c in solution.cameras]),
        frame["floor_from_world"],
    )
    world_to_floor = {k: frame[k] for k in ("rotation", "origin", "metres_per_unit")}
    world_to_floor["formula"] = "floor = (world - origin) @ rotation.T * metres_per_unit"
    nav = {
        "schema": "spacegen.nav_bundle",
        "version": 1,
        "run": scene_id,
        "units": {"floor": "metres, z up", "viewer": "camera heights, y up"},
        "grid": grid_record(grid),
        "transforms": {
            "world_to_floor": world_to_floor,
            "viewer_from_world": frame["viewer_from_world"],
            "viewer_from_floor": frame["viewer_from_floor"],
            "eye_height_m": 1.5,
        },
        "start_xy_m": camera_floor[0, :2].tolist(),
        "camera_path_xy_m": camera_floor[:, :2].tolist(),
        "pois": pois_file["pois"],
        "rooms": rooms,
        "doorways": [],
        "mesh": {"url": "mesh_web.glb", "frame": "floor metres z up"},
        "search": {
            "docs": [_search_doc(p, "poi") for p in pois_file["pois"]]
            + [_search_doc(r, "room") for r in rooms]
        },
        "provenance": {
            "geometry": "selected RGB-D TSDF, not trained splat",
            "floor": frame["source"],
            "room_names": "contextual Qwen image vote",
        },
    }
    _write(out / "nav_bundle.json", nav)
    progress.update()
    progress.set_postfix_str("poster and capture video")
    with Image.open(paths[0]) as image:
        image = image.convert("RGB")
        image.thumbnail((640, 640))
        image.save(out / "poster.jpg")
    video = write_video(paths, times, out / "capture.mp4", getattr(ctx, "video", None))
    progress.update()
    progress.set_postfix_str("Gaussian splat conversion")
    ply = scene / "training" / "scene.ply"
    from plyfile import PlyData

    splat = PlyData.read(ply, mmap=True)["vertex"]
    required = {"x", "y", "z", "opacity", "f_dc_0", "f_dc_1", "f_dc_2", "scale_0", "rot_0"}
    if not required.issubset(splat.data.dtype.names) or not len(splat):
        raise ValueError("Training scene.ply is not a nonempty Gaussian splat")
    write_sog(ply, out / "scene.sog", config)
    start = None
    if "surface" in grid:
        start = _start_record(grid, frame, camera_floor)
        nav["start_xy_m"] = start["floor_xy_m"]
        _write(out / "nav_bundle.json", nav)
    progress.update()
    progress.set_postfix_str("scene metadata validation")
    viewer_vertices = transform(vertices, frame["viewer_from_world"])
    meta = {
        "schema_version": 1,
        "id": scene_id,
        "title": ctx.config.get("scene", {}).get("title", scene_id),
        "units": "camera heights (1.5 estimated metres)",
        "viewer_from_world": frame["viewer_from_world"],
        "viewer_from_world_layout": "row-major 4x4, SfM world to three.js y-up viewer",
        "scene_frame_source": frame["source"],
        "camera_height_world_units": frame["camera_height_world_units"],
        "floor_frame": world_to_floor,
        "splat": {
            "url": "scene.sog",
            "bytes": (out / "scene.sog").stat().st_size,
            "count": len(splat),
            "source_ply_bytes": ply.stat().st_size,
            "sh_bands": int(config.get("sog_max_sh", 3)),
        },
        "video": video,
        "poster": "poster.jpg",
        "poses": {"url": "poses.json", "count": len(poses)},
        "start_t": times[0],
        **({"start": start} if start else {}),
        "minimap": minimap,
        "walkable": walkable,
        "bounds": {"min": viewer_vertices.min(0).tolist(), "max": viewer_vertices.max(0).tolist()},
        "mesh": {"url": "mesh_web.glb", "frame": "floor frame, metres, z up", "faces": len(faces)},
        "nav": {"url": "nav_bundle.json"},
    }
    _write(out / "meta.json", meta)
    validate_scene(out)
    index_path = out.parent / "index.json"
    index = (
        json.loads(index_path.read_text())
        if index_path.exists()
        else {"schema_version": 1, "scenes": []}
    )
    summary = {
        "id": scene_id,
        "title": meta["title"],
        "poster": f"{scene_id}/poster.jpg",
        "splat_bytes": meta["splat"]["bytes"],
        "splat_count": len(splat),
        "video_duration_s": video["duration_s"],
        "pose_count": len(poses),
    }
    index["scenes"] = [s for s in index["scenes"] if s["id"] != scene_id] + [summary]
    validate_index(index)
    _write(index_path, index)
    progress.update()
    progress.set_postfix_str("asset manifest")
    _write(
        output / "manifest.json",
        {
            "scene": scene_id,
            "assets": str(out.relative_to(output)),
            "files": [
                str(p.relative_to(output))
                for p in sorted((output / "assets").rglob("*"))
                if p.is_file()
            ],
            "viewer_from_world": frame["viewer_from_world"],
        },
    )
    progress.update()
    progress.close()
    logger.info("Built complete production assets: %s", out)
