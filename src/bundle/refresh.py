"""Rebuild the navigation files of an existing scene bundle, without the splat or video steps.

For a bundle exported before local floor heights (or to try new [bundle.navigation] settings):
recomputes the walk grid with local floors, ``walkable.png``, ``minimap.png``, ``collider.glb``,
the start view and the grid in ``nav_bundle.json``, from a mesh and the bundle's own capture
poses. Every other file is taken from the source bundle: large media (splat, video,
mesh_web.glb) are hard-linked, so they cost no extra disk, and small files are copied.

Frames: the mesh PLY is in SfM world coordinates (the geometry stage's mesh.ply); the bundle's
``scene_frame.json`` maps it to the floor frame. Capture cameras come from ``poses.json``
(viewer space) through the inverse of ``viewer_from_floor``.

    uv run python -m src.bundle.refresh --assets <old assets/<id>> --mesh <mesh.ply> \\
        --out <new folder>/bundle/assets/<id> [--config config.toml] [--npz <navigation.npz>]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tomllib
from pathlib import Path

import numpy as np

from src.bundle.export import write_glb, write_maps
from src.bundle.geometry import grid_record, read_mesh, transform
from src.bundle.navigation import (
    NavigationSettings,
    collider_mesh,
    collider_record,
    navigation,
    navigation_provenance,
    start_view,
    walking_eye_height,
)
from src.bundle.schema import validate_index, validate_scene

# Files at least this large are hard-linked instead of copied.
LINK_MIN_BYTES = 16 * 1024 * 1024
REWRITTEN = {
    "collider.glb",
    "collider.json",
    "nav_bundle.json",
    "meta.json",
    "walkable.png",
    "minimap.png",
}


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _link_tree(source: Path, target: Path) -> None:
    """Copy or hard-link files of ``source`` into ``target``, except rewritten and temp files."""
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        top_level_rewrite = len(relative.parts) == 1 and relative.name in REWRITTEN
        if relative.name.startswith(".") or top_level_rewrite:
            continue
        destination = target / relative
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.unlink(missing_ok=True)
        # Small files are copied, so an in-place edit (the viewer's POI saving) cannot reach the
        # source bundle; large media are hard-linked (no rewriter edits them in place).
        if path.stat().st_size < LINK_MIN_BYTES:
            shutil.copy2(path, destination)
            continue
        try:
            os.link(path.resolve(), destination)
        except OSError:
            shutil.copy2(path, destination)


def cameras_from_poses(poses, viewer_from_floor):
    """Capture-camera centres in the floor frame (metres), in capture order."""
    matrix = np.linalg.inv(np.asarray(viewer_from_floor, float).reshape(4, 4))
    return transform(np.array([p["p"] for p in poses], float), matrix)


def refresh_navigation(assets, mesh, out, settings=None, cell=None, npz=None, logger=None):
    """Write a copy of bundle ``assets`` to ``out`` with navigation rebuilt from ``mesh``."""
    logger = logger or logging.getLogger(__name__)
    assets, out = Path(assets), Path(out)
    if out.resolve() == assets.resolve():
        raise ValueError("refresh writes a new bundle; --out must differ from --assets")
    settings = settings or NavigationSettings()
    meta = json.loads((assets / "meta.json").read_text())
    frame = json.loads((assets / "scene_frame.json").read_text())
    nav = json.loads((assets / meta["nav"]["url"]).read_text())
    poses = json.loads((assets / meta["poses"]["url"]).read_text())["frames"]
    cell = float(cell or nav["grid"]["cell"])

    out.mkdir(parents=True, exist_ok=True)
    _link_tree(assets, out)

    logger.info("reading mesh %s", mesh)
    vertices, faces, colors = read_mesh(mesh)
    floor = transform(vertices, frame["floor_from_world"])
    cameras = cameras_from_poses(poses, frame["viewer_from_floor"])
    logger.info("navigation grid from %s triangles and %d cameras", f"{len(faces):,}", len(cameras))
    grid = navigation(floor, faces, cameras, cell, settings)
    if npz:
        np.savez_compressed(npz, **grid)

    logger.info("collider")
    collider_vertices, collider_faces, stats = collider_mesh(
        floor, faces, grid, cameras, settings, logger
    )
    write_glb(out / "collider.glb", collider_vertices, collider_faces)
    _write(out / "collider.json", collider_record(stats, settings))
    minimap, walkable = write_maps(
        vertices, colors, frame, grid, out, outline_margin_m=settings.outline_margin_m
    )
    start = start_view(grid, cameras, frame["viewer_from_floor"], settings)

    nav["grid"] = grid_record(grid)
    nav["start_xy_m"] = start["xy_m"]
    nav["transforms"]["eye_height_m"] = walking_eye_height(grid)
    nav.setdefault("provenance", {})["navigation"] = navigation_provenance(grid)
    _write(out / meta["nav"]["url"], nav)
    meta.update(
        minimap=minimap,
        walkable=walkable,
        start_t=poses[start["index"]]["t"],
        start={k: start[k] for k in ("position", "look", "eye_height_m", "rule")},
    )
    _write(out / "meta.json", meta)
    validate_scene(out)

    index_path = out.parent / "index.json"
    index = (
        json.loads(index_path.read_text())
        if index_path.exists()
        else {"schema_version": 1, "scenes": []}
    )
    summary = {
        "id": meta["id"],
        "title": meta["title"],
        "poster": f"{meta['id']}/{meta['poster']}",
        "splat_bytes": meta["splat"]["bytes"],
        "splat_count": meta["splat"]["count"],
        "video_duration_s": meta["video"]["duration_s"],
        "pose_count": len(poses),
    }
    index["scenes"] = [s for s in index["scenes"] if s["id"] != meta["id"]] + [summary]
    validate_index(index)
    _write(index_path, index)
    logger.info("refreshed bundle: %s (collider %s)", out, stats)
    return grid, stats, start


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--assets", required=True, help="existing bundle folder assets/<id>")
    parser.add_argument("--mesh", required=True, help="world-frame mesh PLY (geometry/mesh.ply)")
    parser.add_argument("--out", required=True, help="new bundle folder, e.g. .../assets/<id>")
    parser.add_argument(
        "--config", help="config.toml with [bundle] nav_cell and [bundle.navigation]"
    )
    parser.add_argument("--npz", help="also save the navigation grid arrays here")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bundle = {}
    if args.config:
        with open(args.config, "rb") as stream:
            bundle = tomllib.load(stream).get("bundle", {})
    refresh_navigation(
        args.assets,
        args.mesh,
        args.out,
        NavigationSettings.from_config(bundle.get("navigation")),
        bundle.get("nav_cell"),
        args.npz,
    )


if __name__ == "__main__":
    main()
