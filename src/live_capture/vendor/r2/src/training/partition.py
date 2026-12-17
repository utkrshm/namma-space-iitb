"""Optional spatial block training followed by a joint full-scene refinement."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .model import GaussianModel, save_ply
from .train import load_selected_prior, train_splat, validate_config


def balanced_split(centres: np.ndarray, count: int) -> np.ndarray:
    """Recursively bisect camera centres to produce near-equal spatial groups."""
    if count < 1 or count > len(centres):
        raise ValueError("block count must be between one and the number of cameras")
    labels = np.zeros(len(centres), dtype=np.int64)

    def split(indices, first, groups):
        if groups == 1:
            labels[indices] = first
            return
        axis = np.ptp(centres[indices], axis=0).argmax()
        ordered = indices[np.argsort(centres[indices, axis], kind="stable")]
        left = groups // 2
        cut = round(len(ordered) * left / groups)
        split(ordered[:cut], first, left)
        split(ordered[cut:], first + left, groups - left)

    split(np.arange(len(centres)), 0, count)
    return labels


def _automatic_block_count(view_count: int, max_images: int) -> int:
    """Use one block if it fits; otherwise reserve space for shared views."""
    if view_count <= max_images:
        return 1
    own_limit = max(1, max_images * 9 // 10)
    return min(view_count, math.ceil(view_count / own_limit))


def _check_joint_memory(model, cameras, config, merged_path):
    """Estimate joint CUDA memory from the actual merge, not its maximum cap.

    Include parameters, gradients, two Adam moments, per-Gaussian rasterization
    buffers, per-pixel working space and a fixed CUDA workspace allowance. The
    estimate is a guard, not a guarantee: rasterizer overlap and other processes
    can increase memory usage after this check.
    """
    param_bytes = sum(p.numel() * p.element_size() for p in model.params.values())
    resolution = float(config.get("resolution", 960))
    pixels = 0
    for camera in cameras:
        factor = (
            resolution
            if resolution <= 1
            else min(1.0, resolution / max(camera.width, camera.height))
        )
        width = max(1, round(camera.width * factor))
        height = max(1, round(camera.height * factor))
        pixels = max(pixels, width * height)
    required = 4 * param_bytes + 128 * model.count + 256 * pixels + 512 * 1024**2

    # Release this process's unused block-training cache before querying the
    # device-wide free memory, which already accounts for other GPU processes.
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    if required > free:
        raise RuntimeError(
            f"Insufficient free CUDA memory for joint refinement of {model.count} Gaussians: "
            f"estimated {required / 1024**2:.0f} MiB required, {free / 1024**2:.0f} MiB free. "
            f"Merged PLY saved at {merged_path}; no Gaussians were removed. "
            "Free GPU memory or rerun with smaller blocks or lower resolution. "
            "Automatic resume from the merged PLY is not supported."
        )


def visibility_owner(cameras, labels, points, depth_root=None, image_paths=None):
    """Own-camera visibility votes, with selected-depth occlusion rejection.

    Uses the merge rule: sum inverse squared camera-Z per block.
    Work is chunked on CPU so merging never allocates cameras x all-Gaussians on CUDA.
    """
    count = int(np.max(labels)) + 1
    owners = np.empty(len(points), dtype=np.int64)
    priors = (
        [load_selected_prior(depth_root, Path(path)) for path in image_paths]
        if depth_root
        else [None] * len(cameras)
    )
    centres = np.stack([camera.centre for camera in cameras])
    for start in range(0, len(points), 20_000):
        xyz = points[start : start + 20_000]
        votes = np.zeros((count, len(xyz)), dtype=np.float64)
        nearest_distance = np.full(len(xyz), np.inf)
        nearest_label = np.zeros(len(xyz), dtype=np.int64)
        for index, camera in enumerate(cameras):
            distance = np.linalg.norm(xyz - centres[index], axis=1)
            closer = distance < nearest_distance
            nearest_distance[closer] = distance[closer]
            nearest_label[closer] = labels[index]
            pose = camera.world_to_camera
            local = xyz @ pose[:3, :3].T + pose[:3, 3]
            z = local[:, 2]
            homogeneous = local @ camera.intrinsics.T
            pixels = homogeneous[:, :2] / np.maximum(z[:, None], 1e-9)
            visible = (z > 0) & (pixels >= -0.5).all(axis=1)
            visible &= (pixels < np.array([camera.width, camera.height]) - 0.5).all(axis=1)
            prior = priors[index]
            if prior is not None:
                depth, confidence = prior
                # Integer-centre resize convention, matching Camera.resized.
                uv = np.floor(
                    (pixels + 0.5)
                    * np.array([depth.shape[1] / camera.width, depth.shape[0] / camera.height])
                ).astype(int)
                u = uv[:, 0].clip(0, depth.shape[1] - 1)
                v = uv[:, 1].clip(0, depth.shape[0] - 1)
                surface = depth[v, u]
                known = (surface > 0) & (confidence[v, u] > 0)
                visible &= ~known | (z <= 1.05 * surface)
            votes[labels[index]] += np.where(visible, 1 / np.maximum(z, 1e-3) ** 2, 0)
        winner = votes.argmax(axis=0)
        winner[votes.max(axis=0) == 0] = nearest_label[votes.max(axis=0) == 0]
        owners[start : start + len(xyz)] = winner
    return owners


def block_members(point_views, labels, overlap=0.2, max_images=500):
    """Own cameras plus cameras observing a sufficient fraction of shared SfM points."""
    per_camera = [set() for _ in labels]
    for point, views in enumerate(point_views):
        for view in views:
            per_camera[int(view)].add(point)
    blocks = []
    for label in range(int(labels.max()) + 1):
        own = np.flatnonzero(labels == label).tolist()
        if len(own) > max_images:
            raise ValueError("block count is too small for training.blocks.max_images")
        seen = set().union(*(per_camera[index] for index in own))
        shared = []
        for index, points in enumerate(per_camera):
            if labels[index] != label and points:
                fraction = len(points & seen) / len(points)
                if fraction > 0 and fraction >= overlap:
                    shared.append((fraction, index))
        shared.sort(key=lambda item: (-item[0], item[1]))
        members = own + [index for _, index in shared[: max_images - len(own)]]
        seeds = sorted(set().union(*(per_camera[index] for index in members)))
        blocks.append((members, seeds))
    return blocks


def train_in_blocks(
    solution, output: Path, config: dict, depth_root, logger=print
) -> GaussianModel:
    """Train spatial partitions, concatenate their actual Gaussian parameters, fine-tune."""
    block_config = config.get("blocks", {})
    joint_config = config.get("joint", {})
    joint_steps = int(joint_config.get("steps", 1000))
    cameras = solution.cameras
    if not cameras:
        raise ValueError("block training requires at least one camera")
    centres = np.stack([camera.centre for camera in cameras])
    max_views = int(block_config.get("max_images", 500))
    if not 1 <= max_views <= 500:
        raise ValueError("training.blocks.max_images must be between 1 and 500")
    count = int(block_config.get("count", 0)) or _automatic_block_count(len(cameras), max_views)
    labels = balanced_split(centres, count)
    members = block_members(
        solution.point_views, labels, float(block_config.get("overlap", 0.2)), max_views
    )
    block_cap = int(block_config.get("gaussian_count", config.get("gaussian_count", 1_500_000)))
    if not 1 <= block_cap <= 1_500_000:
        raise ValueError("training.blocks.gaussian_count must be between 1 and 1500000")
    joint_cap = block_cap * count
    if "gaussian_count" in joint_config:
        requested_cap = int(joint_config["gaussian_count"])
        if not 1 <= requested_cap <= joint_cap:
            raise ValueError(
                "training.joint.gaussian_count must be positive and at most the derived cap"
            )
        joint_cap = requested_cap
    validate_config({**config, **joint_config, "gaussian_count": joint_cap}, joint_steps)
    block_root = output / "blocks"
    block_root.mkdir(parents=True, exist_ok=True)
    trained = []
    for number in tqdm(range(count), desc="Spatial training blocks", unit="block"):
        indices, seen_points = members[number]
        point_indices = np.asarray(seen_points, dtype=np.int64)
        if len(point_indices) < 1:
            point_indices = np.arange(len(solution.points))
        local_config = dict(config)
        local_config["mode"] = "single"
        local_config["gaussian_count"] = block_cap
        subset = train_splat(
            [cameras[i] for i in indices],
            [solution.image_paths[i] for i in indices],
            np.asarray(solution.points)[point_indices],
            np.asarray(solution.colors)[point_indices],
            block_root / str(number),
            local_config,
            depth_root,
            steps=int(block_config.get("steps", config.get("steps", 30_000))),
            logger=logger,
        )
        subset = subset.cpu()
        if subset.count > block_cap:
            raise RuntimeError("trained block exceeds its Gaussian cap")
        trained.append(subset)
        del subset
        logger(f"trained block {number + 1}/{count} with {len(indices)} views")
    merged = GaussianModel(
        {
            key: torch.cat([part.params[key].detach() for part in trained])
            for key in trained[0].params
        },
        trained[0].degree,
    )
    if merged.count == 0:
        raise ValueError("block merge contains no Gaussians")
    if merged.count > joint_cap:
        raise ValueError("merged Gaussian count exceeds joint cap; no Gaussians were removed")
    merged_path = block_root / "merged.ply"
    save_ply(merged_path, merged)
    joint_training = {**config, **joint_config, "gaussian_count": joint_cap, "sh_interval": 1}
    _check_joint_memory(merged, cameras, joint_training, merged_path)
    final = train_splat(
        cameras,
        solution.image_paths,
        np.asarray(solution.points),
        np.asarray(solution.colors),
        output,
        joint_training,
        depth_root,
        initial=merged,
        fixed_count=True,
        steps=joint_steps,
        logger=logger,
    )
    return final
