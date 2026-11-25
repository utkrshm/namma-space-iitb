"""Splat → triangle mesh by truncated signed distance fusion of the splat's own depth.

    uv run --no-sync python scripts/splat_mesh.py RUN [--out DIR] [--voxel 0.02] [--trunc 0.06]
        [--box 4.0] [--long-side 480] [--device cuda:0]

The splat is rendered (`spacegen.splat.render_camera`) from every camera of
``splat/cameras.json`` (training and held-out views). Each rendered depth map is fused into
a voxel grid by a weighted running average of the signed distance (Curless & Levoy 1996;
the same idea as TSDF fusion in KinectFusion and in 2DGS/GOF mesh extraction). The surface
is the zero level set, extracted with marching cubes (scikit-image).

Frames and units (`spacegen.scene_frame`): the grid is in the *aligned* frame of the run's
``scene_frame.json``: metres, z up, floor at z = 0 (metres = aligned camera heights × 1.5).
The mesh is written in that frame, so it can sit next to ``nav/`` and ``viewer/`` data.

Outputs in ``DIR`` (default ``RUN/mesh``):
- ``mesh.ply``: vertices (metres, aligned frame) with normals and per-vertex colour;
- ``mesh.json``: voxel size, box, counts, watertightness, the scale used.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from skimage import measure

from spacegen.scene_frame import SceneFrame
from spacegen.splat import load_cameras, load_ply, render_camera

HALF_CAMERA_HEIGHT_M = 1.5  # the frame's camera-height prior; the metre scale is taken from it


def metres_per_world_unit(frame: SceneFrame) -> float:
    """Metres per SfM (world) unit, from the frame's camera height."""
    return HALF_CAMERA_HEIGHT_M / frame.camera_height


def grid_to_world(points_m: torch.Tensor, frame: SceneFrame) -> torch.Tensor:
    """Aligned metres (z up, floor 0) → world (SfM) coordinates, for projection."""
    rotation = torch.tensor(frame.rotation, dtype=points_m.dtype, device=points_m.device)
    origin = torch.tensor(frame.origin, dtype=points_m.dtype, device=points_m.device)
    scale = frame.camera_height / HALF_CAMERA_HEIGHT_M
    return (points_m * scale) @ rotation + origin


def grid_axes(box_m: float, z_range: tuple[float, float], voxel: float, centre_xy):
    """Axis coordinates (metres) of the voxel grid centred on ``centre_xy``."""
    x = np.arange(centre_xy[0] - box_m, centre_xy[0] + box_m, voxel) + voxel / 2
    y = np.arange(centre_xy[1] - box_m, centre_xy[1] + box_m, voxel) + voxel / 2
    z = np.arange(z_range[0], z_range[1], voxel) + voxel / 2
    return x, y, z


@torch.no_grad()
def fuse(model, cameras, frame, axes, trunc, long_side, device, log=print):
    """Truncated signed distance (metres) and weight volumes, shape [nx, ny, nz]."""
    x, y, z = axes
    grid = torch.stack(
        torch.meshgrid(
            torch.tensor(x, dtype=torch.float32, device=device),
            torch.tensor(y, dtype=torch.float32, device=device),
            torch.tensor(z, dtype=torch.float32, device=device),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 3)
    world = grid_to_world(grid, frame)
    metres = metres_per_world_unit(frame)
    tsdf = torch.zeros(len(grid), device=device)
    weight = torch.zeros(len(grid), device=device)
    began = time.perf_counter()
    for index, camera in enumerate(cameras):
        scale = long_side / max(camera.width, camera.height)
        small = camera.resized(round(camera.width * scale), round(camera.height * scale))
        _, depth, alpha, _ = render_camera(model, small, device=device)
        depth = torch.where(alpha > 0.9, depth, torch.zeros_like(depth))
        to_camera = torch.tensor(small.world_to_camera, dtype=torch.float32, device=device)
        k = torch.tensor(small.intrinsics, dtype=torch.float32, device=device)
        local = world @ to_camera[:3, :3].T + to_camera[:3, 3]
        front = local[:, 2] > 0.05
        u = torch.round(local[:, 0] / local[:, 2].clamp(min=1e-6) * k[0, 0] + k[0, 2]).long()
        v = torch.round(local[:, 1] / local[:, 2].clamp(min=1e-6) * k[1, 1] + k[1, 2]).long()
        inside = front & (u >= 0) & (u < small.width) & (v >= 0) & (v < small.height)
        observed = depth[v.clamp(0, small.height - 1), u.clamp(0, small.width - 1)]
        valid = inside & (observed > 0)
        # Signed distance along the viewing ray, in metres; free space in front is positive.
        sdf = (observed - local[:, 2]) * metres
        update = valid & (sdf > -trunc)
        sdf = sdf.clamp(-trunc, trunc)
        tsdf = torch.where(update, (tsdf * weight + sdf) / (weight + 1), tsdf)
        weight = weight + update.float()
        if index % 50 == 0:
            log(f"fuse: view {index + 1}/{len(cameras)} ({time.perf_counter() - began:.0f}s)")
    shape = (len(x), len(y), len(z))
    return tsdf.reshape(shape).cpu().numpy(), weight.reshape(shape).cpu().numpy()


def extract(tsdf, weight, axes, voxel):
    """Marching cubes on the zero level of the fused field; returns metres, faces, normals."""
    field = np.where(weight > 0, tsdf, 1.0).astype(np.float32)
    vertices, faces, normals, _ = measure.marching_cubes(field, level=0.0, spacing=(voxel,) * 3)
    origin = np.array([axes[0][0], axes[1][0], axes[2][0]])
    return vertices + origin, faces, normals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--voxel", type=float, default=0.02, help="metres")
    parser.add_argument("--trunc", type=float, default=0.06, help="metres")
    parser.add_argument("--box", type=float, default=4.0, help="half width in x and y, metres")
    parser.add_argument("--z-min", type=float, default=-0.3, help="bottom of the grid, metres")
    parser.add_argument("--z-max", type=float, default=3.2, help="top of the grid, metres")
    parser.add_argument("--long-side", type=int, default=480)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    run = args.run.resolve()
    out = (args.out or run / "mesh").resolve()
    out.mkdir(parents=True, exist_ok=True)
    frame = SceneFrame.load(run / "scene_frame.json")
    model = load_ply(run / "splat" / "scene.ply", args.device)
    cameras, _ = load_cameras(run / "splat" / "cameras.json")

    # Grid centre: the middle of the camera positions, in aligned metres.
    centres = np.array([frame.to_aligned(c.camera_to_world[:3, 3][None])[0] for c in cameras])
    centres *= HALF_CAMERA_HEIGHT_M
    centre_xy = np.median(centres[:, :2], axis=0)
    axes = grid_axes(args.box, (args.z_min, args.z_max), args.voxel, centre_xy)

    print(f"grid {len(axes[0])} x {len(axes[1])} x {len(axes[2])} voxels of {args.voxel} m")
    tsdf, weight = fuse(model, cameras, frame, axes, args.trunc, args.long_side, args.device)
    vertices, faces, normals = extract(tsdf, weight, axes, args.voxel)

    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_normals=normals, process=False)
    parts = mesh.split(only_watertight=False)
    largest = max(parts, key=lambda p: len(p.faces))
    mesh = largest
    mesh.export(out / "mesh.ply")
    summary = {
        "voxel_m": args.voxel,
        "truncation_m": args.trunc,
        "box_half_m": args.box,
        "grid_bottom_m": args.z_min,
        "grid_top_m": args.z_max,
        "cameras": len(cameras),
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "components_kept": 1,
        "components_dropped": len(parts) - 1,
        "watertight": bool(mesh.is_watertight),
        "bounds_m": mesh.bounds.round(3).tolist(),
        "metres_per_world_unit": metres_per_world_unit(frame),
    }
    (out / "mesh.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
