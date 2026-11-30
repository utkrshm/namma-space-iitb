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


def block_members(point_views, labels, overlap=0.2):
    """Own cameras plus cameras observing a sufficient fraction of shared SfM points."""
    per_camera = [set() for _ in labels]
    for point, views in enumerate(point_views):
        for view in views:
            per_camera[int(view)].add(point)
    blocks = []
    for label in range(int(labels.max()) + 1):
        own = np.flatnonzero(labels == label).tolist()
        seen = set().union(*(per_camera[index] for index in own))
        shared = [
            index
            for index, points in enumerate(per_camera)
            if index not in own and points and len(points & seen) / len(points) >= overlap
        ]
        members = own + shared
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
    validate_config({**config, **joint_config}, joint_steps)
    cameras = solution.cameras
    centres = np.stack([camera.centre for camera in cameras])
    max_views = max(1, int(block_config.get("max_images", 80)))
    count = int(block_config.get("count", 0)) or math.ceil(len(cameras) / max_views)
    labels = balanced_split(centres, count)
    members = block_members(solution.point_views, labels, float(block_config.get("overlap", 0.2)))
    total_cap = int(config.get("gaussian_count", 1_500_000))
    if total_cap < count:
        raise ValueError("training.gaussian_count must allow at least one Gaussian per block")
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
        local_config["gaussian_count"] = int(block_config.get("gaussian_count", total_cap // count))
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
        owner = visibility_owner(
            cameras,
            labels,
            subset.params["means"].detach().numpy(),
            depth_root,
            solution.image_paths,
        )
        keep = torch.from_numpy(owner == number)
        trained.append(
            GaussianModel(
                {key: value.detach()[keep] for key, value in subset.params.items()}, subset.degree
            )
        )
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
        raise ValueError("visibility merge retained no Gaussians")
    joint_cap = int(joint_config.get("gaussian_count", total_cap))
    if merged.count > joint_cap:
        selected = torch.randperm(merged.count, generator=torch.Generator().manual_seed(0))[
            :joint_cap
        ]
        merged = GaussianModel(
            {key: value.detach()[selected] for key, value in merged.params.items()}, merged.degree
        )
    save_ply(block_root / "merged.ply", merged)
    joint_training = {**config, **joint_config, "gaussian_count": joint_cap, "sh_interval": 1}
    final = train_splat(
        cameras,
        solution.image_paths,
        np.asarray(solution.points),
        np.asarray(solution.colors),
        output,
        joint_training,
        depth_root,
        initial=merged,
        steps=joint_steps,
        logger=logger,
    )
    return final
