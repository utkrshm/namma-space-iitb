"""Splat → triangle mesh → walkable surface, with geometric checks (`spacegen.mesh`).

    python scripts/splat_mesh.py RUN [--splat DIR] [--frame scene_frame.json] [--out DIR]
        [--nav REF_NAV_DIR] [--voxel 0.02] [--trunc 0.06] [--margin M] [--long-side 480]
        [--web-faces 200000] [--mesh EXISTING.ply] [--bundle nav_bundle.json] [--device cuda:0]

1. Every camera of ``cameras.json`` is rendered (depth, RGB) at ``--long-side`` pixels.
2. The voxel box is sized from the data (`spacegen.mesh.volume_box`); the training cameras'
   depth is fused into a TSDF; marching cubes runs in observed cubes; components under
   ``--min-faces`` are dropped; vertices take the mean colour of the views that see them.
3. Checks: held-out cameras' mesh depth (z-buffer) against the splat's depth, floor and
   ceiling, wall layers (plane fits in strips).
4. ``mesh.glb`` and a vertex-clustered ``mesh_web.glb`` (about ``--web-faces`` faces).
5. A nav grid from the mesh (``nav/``, the `spacegen.navmap` format, heights above the
   local floor, `spacegen.mesh.navsurface`) on the lattice of the reference grid ``--nav``
   (default ``RUN/nav``), its IoU against it (also for the frame's z = 0 floor) and overlays.

With ``--mesh`` an existing mesh is checked (steps 3 and 5) instead of building one.

Frame (all outputs): the nav grid's floor frame, x, y, z metres, z up, floor z = 0,
``floor = (world - origin) @ rotation.T * metres_per_unit`` from the scene frame. The GLB
files keep this z-up frame (glTF viewers assume y up: rotate −90° about x to show them).

Outputs in ``--out`` (default ``RUN/mesh``): ``mesh.ply``, ``mesh.glb``, ``mesh_web.glb``,
``mesh.json`` (box, timings, counts, checks, comparison), ``nav/``, ``nav_overlay.png``
(walkable) and ``floor_overlay.png`` (floor seen).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh

from spacegen.mesh import (
    FloorTransform,
    ceiling_check,
    compare_grids,
    decimate_to,
    depth_agreement,
    extract_surface,
    floor_check,
    floor_layers,
    fuse_tsdf,
    keep_components,
    mesh_navgrid,
    overlay_picture,
    rasterize_depth,
    render_views,
    vertex_colours,
    volume_box,
    wall_layers,
)
from spacegen.navmap import load_navgrid, save_navgrid
from spacegen.scene_frame import SceneFrame
from spacegen.splat import load_cameras, load_ply


def opaque_gaussians(model, transform: FloorTransform, min_opacity: float = 0.5) -> np.ndarray:
    """Centres (floor metres) of Gaussians with opacity above ``min_opacity``."""
    params = model.params
    opaque = params["opacities"].sigmoid().reshape(-1) > min_opacity
    return transform.to_floor(params["means"][opaque].detach().cpu().numpy())


def held_out_depth(vertices, faces, transform, views, device) -> dict:
    """`depth_agreement` pooled over the held-out views, plus per-view medians."""
    world = torch.tensor(transform.to_world(vertices), dtype=torch.float32, device=device)
    tri = torch.tensor(faces, dtype=torch.long, device=device)
    mesh_all, splat_all, per_view = [], [], []
    for view in views:
        w2c = torch.tensor(view.camera.world_to_camera, dtype=torch.float32, device=device)
        k = torch.tensor(view.camera.intrinsics, dtype=torch.float32, device=device)
        local = world @ w2c[:3, :3].T + w2c[:3, 3]
        h, w = view.depth.shape
        mesh_depth = rasterize_depth(local, tri, k, w, h).cpu().numpy()
        splat_depth = view.depth.cpu().numpy()
        result = depth_agreement(mesh_depth, splat_depth)
        per_view.append({"name": view.camera.name, **result})
        mesh_all.append(mesh_depth.ravel())
        splat_all.append(splat_depth.ravel())
    pooled = depth_agreement(np.concatenate(mesh_all), np.concatenate(splat_all))
    medians = [v["median_rel"] for v in per_view if v["median_rel"] is not None]
    pooled["views"] = len(views)
    pooled["view_median_rel_median"] = float(np.median(medians)) if medians else None
    pooled["worst_views"] = sorted(
        (v for v in per_view if v["median_rel"] is not None), key=lambda v: -v["median_rel"]
    )[:5]
    return pooled


def viewer_from_floor(bundle_path: Path) -> dict:
    """Row-major 4×4 matrix from the floor frame (the mesh) to web-viewer space, from a
    ``nav_bundle.json`` (``viewer_from_world`` × world_from_floor)."""
    transforms = json.loads(bundle_path.read_text())["transforms"]
    w = transforms["world_to_floor"]
    world_from_floor = np.eye(4)
    world_from_floor[:3, :3] = np.asarray(w["rotation"]).T / w["metres_per_unit"]
    world_from_floor[:3, 3] = w["origin"]
    if transforms.get("viewer_from_world") is None:
        return {"bundle": str(bundle_path), "matrix": None}
    viewer = np.asarray(transforms["viewer_from_world"], float).reshape(4, 4)
    return {
        "bundle": str(bundle_path),
        "matrix_row_major": (viewer @ world_from_floor).ravel().tolist(),
        "source": transforms.get("viewer_from_world_source"),
    }


def write_glb(path: Path, vertices, faces, normals, colours) -> dict:
    """GLB with positions, normals and vertex colours; reloaded to confirm the normals."""
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_normals=normals,
        vertex_colors=colours,
        process=False,
    )
    path.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(mesh), include_normals=True))
    back = trimesh.load(path, force="mesh", process=False)
    data = path.read_bytes()
    length = int.from_bytes(data[12:16], "little")  # GLB: 12-byte header, then the JSON chunk
    gltf = json.loads(data[20 : 20 + length])
    attributes = sorted(
        {a for m in gltf["meshes"] for p in m["primitives"] for a in p["attributes"]}
    )
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "vertices": len(back.vertices),
        "faces": len(back.faces),
        "attributes": attributes,
        "bounds_m": np.round(back.bounds, 3).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--splat", type=Path, help="folder with scene.ply and cameras.json")
    parser.add_argument(
        "--frame", type=Path, help="scene_frame.json (default RUN/scene_frame.json)"
    )
    parser.add_argument("--nav", type=Path, help="reference nav folder (default RUN/nav)")
    parser.add_argument("--mesh", type=Path, help="check this mesh instead of building one")
    parser.add_argument(
        "--bundle", type=Path, help="nav_bundle.json: adds viewer_from_floor to mesh.json"
    )
    parser.add_argument("--voxel", type=float, default=0.02, help="metres")
    parser.add_argument("--trunc", type=float, default=0.06, help="metres")
    parser.add_argument(
        "--margin", type=float, help="metres around the cameras (default: --max-range)"
    )
    parser.add_argument("--max-range", type=float, default=6.0, help="metres of depth used")
    parser.add_argument("--long-side", type=int, default=480)
    parser.add_argument("--min-faces", type=int, default=1000, help="smallest component kept")
    parser.add_argument("--web-faces", type=int, default=200_000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    run = args.run.resolve()
    out = (args.out or run / "mesh").resolve()
    out.mkdir(parents=True, exist_ok=True)
    splat = (args.splat or run / "splat").resolve()
    frame = SceneFrame.load(args.frame or run / "scene_frame.json")
    transform = FloorTransform.from_frame(frame)
    timings = {}
    summary = {
        "frame": "floor frame of the nav grid: x, y, z metres, z up, floor z = 0; "
        "floor = (world - origin) @ rotation.T * metres_per_unit",
        "world_to_floor": {
            "rotation": transform.rotation.tolist(),
            "origin": transform.origin.tolist(),
            "metres_per_unit": transform.mpu,
        },
        "inputs": {"splat": str(splat), "frame": str(args.frame or run / "scene_frame.json")},
    }

    began = time.perf_counter()
    model = load_ply(splat / "scene.ply", args.device)
    cameras, splits = load_cameras(splat / "cameras.json")
    if args.mesh is not None:
        keep = [i for i, s in enumerate(splits) if s != "train"]
        cameras, splits = [cameras[i] for i in keep], [splits[i] for i in keep]
    views = render_views(
        model,
        cameras,
        splits,
        args.long_side,
        args.device,
        args.max_range / transform.mpu,
        keep_rgb=args.mesh is None,
    )
    timings["render_s"] = round(time.perf_counter() - began, 1)
    train = [v for v in views if v.split == "train"]
    held_out = [v for v in views if v.split != "train"]
    print(f"views: {len(train)} training, {len(held_out)} held out")

    if args.mesh is None:
        camera_xyz = transform.to_floor(np.array([c.centre for c in cameras]))
        # Depth beyond --max-range is not fused, so nothing farther can be meshed.
        margin = args.max_range if args.margin is None else args.margin
        box, box_info = volume_box(
            camera_xyz, opaque_gaussians(model, transform), args.voxel, margin
        )
        del model
        torch.cuda.empty_cache()
        summary["box"] = box_info
        print(f"box {box.shape} voxels of {box.voxel} m, {box.count / 1e6:.0f}M; {box_info}")

        began = time.perf_counter()
        tsdf, weight = fuse_tsdf(train, transform, box, args.trunc, args.device)
        timings["fuse_s"] = round(time.perf_counter() - began, 1)
        summary["observed_voxel_share"] = float((weight > 0).mean())

        began = time.perf_counter()
        vertices, faces, normals = extract_surface(tsdf, weight, box)
        del tsdf, weight
        vertices, faces, normals, _, parts = keep_components(
            vertices, faces, normals, args.min_faces
        )
        timings["extract_s"] = round(time.perf_counter() - began, 1)

        began = time.perf_counter()
        colours = vertex_colours(vertices, transform, train, 2 * args.voxel, args.device)
        timings["colour_s"] = round(time.perf_counter() - began, 1)
        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            vertex_normals=normals,
            vertex_colors=colours,
            process=False,
        )
        mesh.export(out / "mesh.ply")
        summary.update(
            {
                "voxel_m": args.voxel,
                "truncation_m": args.trunc,
                "cameras_fused": len(train),
                "cameras_held_out": len(held_out),
                "vertices": len(vertices),
                "faces": len(faces),
                "components": parts,
                "watertight": bool(mesh.is_watertight),
                "bounds_m": np.round(mesh.bounds, 3).tolist(),
            }
        )
    else:
        del model
        torch.cuda.empty_cache()
        mesh = trimesh.load(args.mesh, force="mesh", process=False)
        vertices, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
        normals = np.asarray(mesh.vertex_normals, float)
        floorish = (np.abs(vertices[:, 2]) < 0.05) & (np.abs(normals[:, 2]) > 0.9)
        if floorish.any() and np.median(normals[floorish, 2]) < 0:
            normals = -normals  # orient into free space: the floor faces up
        summary.update({"mesh": str(args.mesh), "vertices": len(vertices), "faces": len(faces)})

    # Checks.
    began = time.perf_counter()
    checks = {"held_out_depth": held_out_depth(vertices, faces, transform, held_out, args.device)}
    checks["floor"] = floor_check(vertices, normals, faces)
    checks["floor_layers"] = floor_layers(vertices, normals)
    checks["ceiling"] = ceiling_check(vertices, normals, faces)
    ceiling = checks["ceiling"].get("height_m") or 2.5
    band = (1.9, max(ceiling - 0.2, 2.2))
    checks["walls"] = wall_layers(vertices, normals, band)
    timings["checks_s"] = round(time.perf_counter() - began, 1)
    summary["checks"] = checks
    print(json.dumps({k: v for k, v in checks.items() if k != "walls"}, indent=1)[:3000])
    print({k: v for k, v in checks["walls"].items() if k != "walls"})

    # Web exports.
    if args.mesh is None:
        began = time.perf_counter()
        exports = [write_glb(out / "mesh.glb", vertices, faces, normals, colours)]
        v, f, n, c, cell = decimate_to(vertices, faces, args.web_faces, normals, colours)
        exports.append(
            write_glb(out / "mesh_web.glb", v, f, n, c) | {"cluster_cell_m": round(cell, 4)}
        )
        timings["export_s"] = round(time.perf_counter() - began, 1)
        summary["exports"] = exports

    # Walkable surface against the reference nav grid.
    reference_dir = args.nav or run / "nav"
    if (reference_dir / "grid.json").exists():
        began = time.perf_counter()
        reference = load_navgrid(reference_dir)
        grid = mesh_navgrid(
            vertices,
            faces,
            normals,
            reference.camera_path_xy,
            transform,
            anchor_xy=reference.origin_xy,
        )
        grid.path_breaks = reference.path_breaks
        save_navgrid(grid, out)
        frame_floor = mesh_navgrid(
            vertices,
            faces,
            normals,
            reference.camera_path_xy,
            transform,
            anchor_xy=reference.origin_xy,
            floor="frame",
        )
        summary["nav"] = {
            "reference": str(reference_dir),
            "mesh_grid": {"origin_xy": grid.origin_xy, "shape_yx": list(grid.shape), **grid.stats},
            "reference_stats": reference.stats,
            "comparison": compare_grids(reference, grid),
            "comparison_frame_floor": compare_grids(reference, frame_floor),
            "frame_floor_walkable_area_m2": frame_floor.stats["walkable_area_m2"],
        }
        cv2.imwrite(str(out / "nav_overlay.png"), overlay_picture(reference, grid))
        cv2.imwrite(str(out / "floor_overlay.png"), overlay_picture(reference, grid, "floor_seen"))
        timings["nav_s"] = round(time.perf_counter() - began, 1)
        print(json.dumps(summary["nav"]["comparison"], indent=1))

    if args.bundle is not None:
        summary["viewer_from_floor"] = viewer_from_floor(args.bundle)
    summary["timings"] = timings
    if torch.cuda.is_available():
        summary["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (out / "mesh.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(json.dumps(timings))


if __name__ == "__main__":
    main()
