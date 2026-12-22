"""Train overlapping ordered snapshot windows without changing COLMAP coordinates."""

import json
from dataclasses import replace

import numpy as np

from .sfm_scene import load_sfm_scene, read_rgb
from .snapshot import train
from .storage import write_json


def partition(n, width=110, stride=85):
    count = 1 + int(np.ceil(max(0, n - width) / stride))
    starts = np.linspace(0, max(0, n - width), count).round().astype(int)
    centers = starts + (width - 1) / 2
    owner = np.abs(np.arange(n)[:, None] - centers).argmin(axis=1)
    return [
        {"start": int(s), "stop": min(n, int(s) + width), "owned": np.where(owner == b)[0].tolist()}
        for b, s in enumerate(starts)
    ]


def local_scene(full, block, images, xyz):
    a, b = block["start"], block["stop"]
    scene = replace(
        full,
        cameras=full.cameras[a:b],
        image_paths=full.image_paths[a:b],
        timestamps=full.timestamps[a:b],
        geometry=full.geometry[a:b],
        train_indices=[i - a for i in full.train_indices if a <= i < b],
        val_indices=[i - a for i in full.val_indices if a <= i < b],
    )
    sums = np.zeros_like(xyz)
    counts = np.zeros(len(xyz), dtype=np.int32)
    near = {}
    depths = []
    for i, (cam, path) in enumerate(zip(scene.cameras, scene.image_paths)):
        im = images[f"{path.parent.name}/{path.name}"]
        obs = im.get_observation_points2D()
        ids = np.fromiter((pt.point3D_id for pt in obs), np.int64)
        z = xyz[ids] @ cam.world_to_camera[2, :3] + cam.world_to_camera[2, 3]
        low, median, high = np.quantile(z[z > 0], [0.05, 0.5, 0.98])
        near[cam.frame_id] = float(0.6 * low)
        depths.append(median)
        if i in scene.val_indices:
            continue
        xy = np.array([pt.xy for pt in obs]).astype(int)
        keep = (z > near[cam.frame_id]) & (z <= high * 1.15)
        x, y = xy[keep].T
        rgb = read_rgb(path, 1)
        sums[ids[keep]] += rgb[y.clip(0, len(rgb) - 1), x.clip(0, rgb.shape[1] - 1)]
        counts[ids[keep]] += 1
    mask = counts >= 2
    scene.points = xyz[mask]
    scene.colors = (sums[mask] / counts[mask, None] / 255).astype(np.float32)
    return scene, near, float(np.median(depths))


def train_all(source, out, steps):
    import pycolmap

    out.mkdir(exist_ok=True, parents=True)
    full = load_sfm_scene(source)
    split = json.loads((source / "split.json").read_text())
    ids = full.frame_ids
    assert [ids[i] for i in full.train_indices] == split["train"]
    assert [ids[i] for i in full.val_indices] == split["heldout"]
    blocks = partition(len(ids))
    write_json(
        out / "plan.json",
        {"source": str(source.resolve()), "steps": steps, "frames": ids, "blocks": blocks},
    )
    model = pycolmap.Reconstruction(source / "undistorted/sparse")
    images = {im.name: im for im in model.images.values()}
    xyz = np.zeros((max(model.points3D.keys()) + 1, 3), dtype=np.float32)
    for k, pt in model.points3D.items():
        xyz[k] = pt.xyz
    for j, block in enumerate(blocks):
        folder = out / f"block-{j:02d}"
        folder.mkdir(exist_ok=True)
        if (folder / "done.json").exists():
            continue
        print("starting block", j, flush=True)
        scene, near, depth = local_scene(full, block, images, xyz)
        train(folder, steps, scene=scene, near=near, local_depth=depth)
        write_json(folder / "done.json", block)
