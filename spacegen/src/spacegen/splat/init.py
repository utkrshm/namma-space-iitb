"""Dense initialization from monocular depth fitted to the SfM points.

SfM points exist only where there is texture, so blank walls, ceilings and floors start
with no Gaussians. MCMC must then grow them from far away, and the first renders have
black holes (playroom: 36k points, alpha 0.5 at step 0). Here, for a spread of training
images:

1. Project the SfM points that image observes; they give sparse metric depths.
2. Fit inverse depth = a · mono + b on those pixels (robust: refit after trimming the worst
   20%). A fit with fewer than 30 points, or with a ≤ 0, is skipped.
3. Back-project a pixel grid, dropping pixels at depth edges (where monocular depth
   smears foreground into background) and outside the depth range the SfM points span.

The new points join the SfM points as seeds. Their colours come from the image.

With depth fusion (``fusion``, `spacegen.depth_fusion.FusionSettings`), the fitted map of
step 2 is the fused prior instead, and the stereo seeds (`stereo_seeds`) come from the
fused prior's stereo pixels (depth edges dropped; MVSAnywhere or own MVS), not from the
raw own-MVS maps.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from ..depth import fit_inverse_depth, observed_points, read_rgb
from ..sfm import Solution


def _back_project(solution: Solution, index: int, xs, ys, depth, size, max_long_side: int):
    """World points and image colours of depth-grid pixels (integer centres) of one image."""
    width, height = size
    camera = solution.cameras[index].resized(width, height)
    k = camera.intrinsics
    local = np.stack(((xs - k[0, 2]) / k[0, 0] * depth, (ys - k[1, 2]) / k[1, 1] * depth, depth), 1)
    camera_to_world = camera.camera_to_world
    points = local @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
    rgb = read_rgb(solution.image_paths[index], max_long_side)
    scale = rgb.shape[1] / width
    rows = np.clip((ys * scale).astype(int), 0, rgb.shape[0] - 1)
    columns = np.clip((xs * scale).astype(int), 0, rgb.shape[1] - 1)
    return points, rgb[rows, columns].astype(np.float32) / 255


def _fused(solution: Solution, depth_dir, index: int, fusion):
    from ..depth_fusion import fused_prior, splat_depth_prior

    path = solution.image_paths[index]
    if fusion == "splat":
        return splat_depth_prior(depth_dir, path.stem, path if path.exists() else None)
    return fused_prior(depth_dir, path.stem, path if path.exists() else None, settings=fusion)


def stereo_seeds(
    solution: Solution, depth_dir, train: list[int], count: int, max_long_side: int, fusion
):
    """Up to ``count`` ``(points, colours, views)`` from the fused prior's stereo pixels
    (`spacegen.depth_fusion.FusedDepth.stereo_mask`), at the fused depth; the fused
    counterpart of `spacegen.mvs.mvs_seeds` (same image spread and sampling)."""
    empty = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), []
    if count <= 0 or depth_dir is None:
        return empty
    images = train[:: max(1, len(train) // 100)]
    per_image = max(1, count // max(1, len(images)))
    rng = np.random.default_rng(0)
    points, colours, views = [], [], []
    for index in images:
        fused = _fused(solution, depth_dir, index, fusion)
        if fused is None:
            continue
        ys, xs = np.nonzero(fused.stereo_mask)
        if not len(ys):
            continue
        pick = rng.choice(len(ys), min(per_image, len(ys)), replace=False)
        ys, xs = ys[pick], xs[pick]
        depth = fused.depth[ys, xs]
        height, width = fused.depth.shape
        world, rgb = _back_project(solution, index, xs, ys, depth, (width, height), max_long_side)
        points.append(world)
        colours.append(rgb)
        views += [np.array([index])] * len(depth)
    if not points:
        return empty
    return np.concatenate(points).astype(np.float32), np.concatenate(colours), views


def depth_seeds(
    solution: Solution,
    depth_dir: Path,
    train: list[int],
    count: int,
    max_long_side: int,
    fusion=None,
    fallback_only=False,
):
    """Extra ``(points, colours, views)`` from monocular depth (with ``fusion``, from the
    fused prior); empty when no depth exists."""
    if count <= 0 or depth_dir is None:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), []
    per_camera: list[list[int]] = [[] for _ in solution.cameras]
    for point, views in enumerate(solution.point_views):
        for view in views:
            per_camera[view].append(point)

    images = train[:: max(1, len(train) // 80)]
    per_image = max(1, count // max(1, len(images)))
    points, colours, views = [], [], []
    for index in images:
        path = Path(depth_dir) / (solution.image_paths[index].stem + ".npy")
        if fusion == "splat":
            fused = _fused(solution, depth_dir, index, fusion)
            if fused is None:
                continue
            height, width = fused.depth.shape
            mono = None
        else:
            if not path.exists() or len(per_camera[index]) < 30:
                continue
            mono = np.load(path).astype(np.float32)
            height, width = mono.shape
        pixel, z = observed_points(
            solution.cameras[index], solution.points[per_camera[index]], (width, height)
        )
        if fusion != "splat" and len(z) < 30:
            continue
        if fusion:
            if fusion != "splat":
                fused = _fused(solution, depth_dir, index, fusion)
            if fused is None:
                continue
            depth_map = fused.depth
            inverse = np.where(depth_map > 0, 1 / np.maximum(depth_map, 1e-9), 0)
        else:
            a, b, _ = fit_inverse_depth(mono[pixel[:, 1], pixel[:, 0]], 1 / z)
            if a <= 0:
                continue
            inverse = a * mono + b
        gy, gx = np.gradient(inverse)
        edge = np.hypot(gx, gy) / np.maximum(inverse, 1e-9) > 0.05
        stride = max(1, int(np.sqrt(height * width / per_image)))
        ys, xs = np.mgrid[stride // 2 : height : stride, stride // 2 : width : stride]
        depth = 1 / np.maximum(inverse[ys, xs], 1e-9)
        keep = (inverse[ys, xs] > 0) & ~edge[ys, xs]
        if len(z) >= 30:
            near, far = np.percentile(z, [2, 98])
            keep &= (depth > 0.8 * near) & (depth < 1.25 * far)
        if fallback_only:
            keep &= fused.fallback_mask[ys, xs]
        ys, xs, depth = ys[keep], xs[keep], depth[keep]
        world, rgb = _back_project(solution, index, xs, ys, depth, (width, height), max_long_side)
        points.append(world)
        colours.append(rgb)
        views += [np.array([index])] * len(depth)
    if not points:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), []
    return np.concatenate(points).astype(np.float32), np.concatenate(colours), views


def with_depth_seeds(
    solution: Solution,
    depth_dir,
    train,
    count: int,
    max_long_side: int,
    log=print,
    mvs_count: int = 0,
    gap_count: int = 0,
    device: str = "cuda:0",
    fusion=None,
):
    """``solution`` with monocular (``count``), stereo (``mvs_count``) and gap
    (``gap_count``, `spacegen.mvs.gap_seeds`, computed on ``device``) seed points added.
    With ``fusion`` (`spacegen.depth_fusion.FusionSettings`), monocular and stereo seeds
    come from the fused prior, and gaps are where its stereo source measured nothing."""
    from ..mvs import gap_seeds, mvs_seeds

    points, colours, views = depth_seeds(solution, depth_dir, train, count, max_long_side, fusion)
    if fusion:
        measured = stereo_seeds(solution, depth_dir, train, mvs_count, max_long_side, fusion)
        stereo = "mvsanywhere" if fusion == "splat" else fusion.stereo
    else:
        measured = mvs_seeds(solution, depth_dir, train, mvs_count, max_long_side)
        stereo = "mvs"
    if fusion == "splat":
        # Legacy gap seeds use a different mono-first fit. Sample only the approved map.
        gaps = depth_seeds(solution, depth_dir, train, gap_count, max_long_side, fusion, True)
    else:
        gaps = gap_seeds(
            solution, depth_dir, train, gap_count, max_long_side, device, stereo_source=stereo
        )
    log(
        f"depth seeds: {len(points)} monocular, {len(measured[0])} stereo and {len(gaps[0])} gap "
        f"points added to {len(solution.points)} SfM points"
    )
    points = np.concatenate((points, measured[0], gaps[0]))
    colours = np.concatenate((colours, measured[1], gaps[1]))
    views = views + measured[2] + gaps[2]
    if not len(points):
        return solution
    return replace(
        solution,
        points=np.concatenate((solution.points, points)),
        colors=np.concatenate((solution.colors, colours)),
        point_views=solution.point_views + views,
    )
