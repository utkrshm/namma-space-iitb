"""Keep the space behind mirrors (and a reflecting floor) empty while training.

Photometric loss alone explains a mirror with a second copy of the room *behind* it:
the image is right from the filmed path, but the mirror becomes a hole in the wall, and
the reflection layer (`spacegen.splat.reflect`) never takes the image over. Following
MirrorGaussian (Liu et al., ECCV 2024), anything a training camera sees *through* an
opaque reflector is a reflection, not geometry:

- `Carver.virtual`: Gaussians that some training camera sees through an opaque plane
  inside its bounds (`reflect.seen_through_opaque`). A Gaussian that a camera on the
  plane's far side has in view is real (a room behind the mirror's wall, filmed from its
  own side) and is kept.
- During training, virtual Gaussians get a dead opacity at every refinement step, so
  MCMC relocates them; at the end they are removed.
- `mirror_surface`: flat Gaussians on each mirror's rectangle with a high reflection
  logit, so the mirror is a surface at its true depth and the reflection layer renders
  what it shows.
- `bake_reflections`: for viewers that know nothing of the reflection layer (Spark,
  SuperSplat), a plain model where each mirror shows mirrored copies of the room again.
  The copies carry ``virtual = 1`` so geometry consumers (meshing, navigation) drop them.

Units and planes are those of `spacegen.splat.reflect` (world units, ``n · x + d = 0``,
``n`` towards the cameras).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .model import SH_C0, GaussianModel
from .reflect import INITIAL_LOGIT, seen_through_opaque

# Reflection logit of the mirror-surface Gaussians for their own plane (sigmoid ≈ 0.88).
SURFACE_LOGIT = 2.0
# Base colour of a mirror surface (the glass itself is dark; the layer adds the image).
SURFACE_GREY = 0.15


def _quaternion(rotation: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a 3×3 rotation matrix."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return np.array([w, x, y, z])


def mirror_surface(
    reflectors: dict, sh_degree: int, per_plane: int, device
) -> GaussianModel | None:
    """Flat Gaussians on the rectangle of every opaque, bounded plane (mirrors, not the
    unbounded floor), ~``per_plane`` each; None when there is no such plane."""
    planes = reflectors["planes"].detach().cpu().numpy()
    axes = reflectors["axes"].detach().cpu().numpy()
    bounds = reflectors["bounds"].detach().cpu().numpy()
    opaque = reflectors["opaque"].detach().cpu().numpy()
    count = len(planes)
    means, scales, quats, owners = [], [], [], []
    for index in range(count):
        if not opaque[index] or not np.isfinite(bounds[index]).all():
            continue
        if np.abs(bounds[index]).max() > 1e20:
            continue
        low_u, high_u, low_v, high_v = bounds[index]
        width, height = high_u - low_u, high_v - low_v
        if width <= 0 or height <= 0:
            continue
        spacing = math.sqrt(width * height / per_plane)
        us = np.arange(low_u + spacing / 2, high_u, spacing)
        vs = np.arange(low_v + spacing / 2, high_v, spacing)
        grid_u, grid_v = (g.ravel() for g in np.meshgrid(us, vs))
        normal, offset = planes[index, :3], planes[index, 3]
        u, v = axes[index]
        centre = -offset * normal
        means.append(centre + grid_u[:, None] * u + grid_v[:, None] * v)
        # Local axes x, y in the plane, z along the normal: a thin disc.
        rotation = np.stack((u, v, normal), axis=1)
        if np.linalg.det(rotation) < 0:
            rotation[:, 1] = -rotation[:, 1]
        quats.append(np.repeat(_quaternion(rotation)[None], len(grid_u), 0))
        scales.append(np.repeat([[spacing * 0.7, spacing * 0.7, spacing * 0.02]], len(grid_u), 0))
        owners.append(np.full(len(grid_u), index))
    if not means:
        return None

    means, scales = np.concatenate(means), np.concatenate(scales)
    quats, owners = np.concatenate(quats), np.concatenate(owners)
    total = len(means)
    reflect = torch.full((total, count), INITIAL_LOGIT)
    reflect[torch.arange(total), torch.from_numpy(owners)] = SURFACE_LOGIT
    opacity = 0.9
    tensors = {
        "means": torch.from_numpy(means).float(),
        "scales": torch.from_numpy(np.log(scales)).float(),
        "quats": torch.from_numpy(quats).float(),
        "opacities": torch.full((total,), math.log(opacity / (1 - opacity))),
        "sh0": torch.full((total, 1, 3), (SURFACE_GREY - 0.5) / SH_C0),
        "shn": torch.zeros((total, (sh_degree + 1) ** 2 - 1, 3)),
        "reflect": reflect,
    }
    return GaussianModel(tensors, sh_degree, None, reflectors).to(device)


class Carver:
    """Finds the Gaussians that training cameras see through opaque reflectors."""

    def __init__(self, reflectors: dict, cameras, train_indices, device):
        self.reflectors = reflectors
        self.device = device
        planes = reflectors["planes"]
        centres = np.stack([cameras[i].centre for i in train_indices])
        self.eyes = torch.tensor(centres, dtype=torch.float32, device=device)
        side = self.eyes @ planes[:, :3].T + planes[:, 3]  # [C,K]
        # Cameras behind an opaque plane (inside its extent) see the real room there.
        behind = (side < -reflectors["tau"]) & reflectors["opaque"]
        far_side = behind.any(-1).nonzero()[:, 0].tolist()
        self.far_cameras = [cameras[train_indices[i]] for i in far_side]
        self.active = bool(reflectors["opaque"].any())

    @torch.no_grad()
    def virtual(self, model: GaussianModel, eyes: torch.Tensor | None = None) -> torch.Tensor:
        """[N] bool: seen through an opaque reflector from one of ``eyes`` (all training
        camera centres when None) and not in view of a camera on the far side."""
        means = model.params["means"].detach()
        found = torch.zeros(len(means), dtype=torch.bool, device=means.device)
        if not self.active:
            return found
        eyes = self.eyes if eyes is None else eyes
        for eye in eyes:
            found |= seen_through_opaque(means, eye, self.reflectors)
        if found.any() and self.far_cameras:
            candidates = found.nonzero()[:, 0]
            seen = torch.zeros(len(candidates), dtype=torch.bool, device=means.device)
            for camera in self.far_cameras:
                seen |= _in_view(means[candidates], camera)
            found[candidates[seen]] = False
        return found

    @torch.no_grad()
    def kill(self, model: GaussianModel, min_opacity: float, rng: np.random.Generator, eyes=16):
        """Give a dead opacity (MCMC relocates it) to the virtual Gaussians seen from
        ``eyes`` random training cameras; returns how many."""
        if not self.active:
            return 0
        pick = rng.choice(len(self.eyes), min(eyes, len(self.eyes)), replace=False)
        found = self.virtual(model, self.eyes[torch.from_numpy(pick).to(self.eyes.device)])
        if found.any():
            dead = math.log(min_opacity / 2 / (1 - min_opacity / 2))
            model.params["opacities"][found] = dead
        return int(found.sum())


def _in_view(points: torch.Tensor, camera) -> torch.Tensor:
    world_to_camera = torch.tensor(
        camera.world_to_camera, dtype=torch.float32, device=points.device
    )
    k = torch.tensor(camera.intrinsics, dtype=torch.float32, device=points.device)
    local = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    z = local[:, 2]
    front = z > 1e-6
    x = local[:, 0] / z.clamp_min(1e-6) * k[0, 0] + k[0, 2]
    y = local[:, 1] / z.clamp_min(1e-6) * k[1, 1] + k[1, 2]
    return front & (x >= 0) & (x < camera.width) & (y >= 0) & (y < camera.height)


@torch.no_grad()
def bake_reflections(model: GaussianModel, eyes: torch.Tensor) -> GaussianModel:
    """A copy of ``model`` without the reflection layer, for standard 3DGS viewers.

    For every bounded opaque plane (a mirror), the Gaussians in front of it are mirrored
    across it; the copies that one of ``eyes`` (training camera centres) would see
    through the mirror's rectangle are kept, with base colour times the plane's f0 and no
    view-dependent colour (mirroring spherical harmonics is not worth it here). The
    mirror's own surface Gaussians become ``1 − strength · f0`` as opaque, so the copies
    show through. ``extras["virtual"]`` is 1 for the copies, 0 for everything else.
    """
    from .reflect import mirror, mirror_quats, strengths

    params, reflectors = model.params, model.reflectors
    base = {k: v.detach() for k, v in params.items() if k != "reflect"}
    extras = {k: v for k, v in model.extras.items() if k != "virtual"}
    if reflectors is None:
        return GaussianModel(base, model.sh_degree, extras)

    strength, distance = strengths(params, reflectors)
    f0 = torch.sigmoid(reflectors["f0"].detach())
    bounded = reflectors["bounds"].abs().amax(-1) < 1e20
    opacity = base["opacities"].sigmoid()
    parts, virtual = [base], [torch.zeros(model.count, dtype=torch.int64, device=model.device)]
    for index in range(len(reflectors["planes"])):
        if not (reflectors["opaque"][index] and bounded[index]):
            continue
        plane = reflectors["planes"][index]
        opacity = opacity * (1 - strength[:, index] * f0[index])
        front = distance[:, index] > reflectors["tau"]
        means = mirror(base["means"][front], plane)
        single = {
            "planes": reflectors["planes"][index : index + 1],
            "axes": reflectors["axes"][index : index + 1],
            "bounds": reflectors["bounds"][index : index + 1],
            "opaque": torch.ones(1, dtype=torch.bool, device=model.device),
            "tau": reflectors["tau"],
        }
        seen = torch.zeros(len(means), dtype=torch.bool, device=model.device)
        for eye in eyes:
            seen |= seen_through_opaque(means, eye, single)
        if not seen.any():
            continue
        chosen = front.nonzero()[:, 0][seen]
        colour = (base["sh0"][chosen] * SH_C0 + 0.5) * f0[index]
        parts.append(
            {
                "means": means[seen],
                "scales": base["scales"][chosen],
                "quats": mirror_quats(base["quats"][chosen], plane[:3]),
                "opacities": base["opacities"][chosen],
                "sh0": (colour - 0.5) / SH_C0,
                "shn": torch.zeros_like(base["shn"][chosen]),
            }
        )
        virtual.append(torch.ones(int(seen.sum()), dtype=torch.int64, device=model.device))
    probability = opacity.clamp(1e-6, 1 - 1e-6)
    parts[0] = {**base, "opacities": torch.log(probability / (1 - probability))}
    tensors = {k: torch.cat([p[k] for p in parts]) for k in base}
    extras = {
        k: torch.cat(
            [v, torch.zeros(len(tensors["means"]) - model.count, dtype=v.dtype, device=v.device)]
        )
        for k, v in extras.items()
    }
    extras["virtual"] = torch.cat(virtual)
    return GaussianModel(tensors, model.sh_degree, extras)
