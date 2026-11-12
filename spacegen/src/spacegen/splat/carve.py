"""Keep the space behind mirrors (and a reflecting floor) empty while training.

Photometric loss alone explains a mirror with a second copy of the room *behind* it:
the image is right from the filmed path, but the mirror becomes a hole in the wall, and
the reflection layer (`spacegen.splat.reflect`) never takes the image over. Following
MirrorGaussian (Liu et al., ECCV 2024), anything a training camera sees *through* an
opaque reflector is a reflection, not geometry:

- `Carver.virtual`: Gaussians that some training camera sees through an opaque plane
  inside its bounds (`reflect.seen_through_each`). A Gaussian that a camera on *that*
  plane's far side actually sees (in its view and not hidden behind nearer surfaces, by
  its rendered depth) is real (a room behind the mirror's wall, filmed from its own side)
  and is kept. Visibility is tested per plane and with depth: a door mirror whose plane
  cuts through the room puts many cameras "behind" it, and a plain frustum test let
  those cameras protect the room seen through every other mirror.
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

from .model import SH_C0, GaussianModel, render
from .reflect import INITIAL_LOGIT, seen_through_each, seen_through_opaque

# Reflection logit of the mirror-surface Gaussians for their own plane (sigmoid ≈ 0.88).
SURFACE_LOGIT = 2.0
# Base colour of a mirror surface (the glass itself is dark; the layer adds the image).
SURFACE_GREY = 0.15
# Far-side cameras per plane used to keep real Gaussians (evenly spaced), the long side
# of their depth renders in pixels, and how far behind the rendered depth a Gaussian
# still counts as seen (relative).
FAR_CAMERAS = 48
FAR_LONG_SIDE = 160
FAR_DEPTH_SLACK = 0.1


def _quaternion(rotation: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a 3×3 rotation matrix."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return np.array([w, x, y, z])


def start_mirror_f0(reflectors: dict, f0: float) -> None:
    """Set the Fresnel f0 of every confirmed (opaque) mirror to ``f0``, in place. Other
    planes keep the initial f0: an undecided plane near a doorway would otherwise add a
    strong mirrored room."""
    for index, kind in enumerate(reflectors["kinds"]):
        if kind == "mirror" and bool(reflectors["opaque"][index]):
            reflectors["f0"][index] = math.log(f0 / (1 - f0))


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
        # Per plane: the training cameras behind it, which may see a real room there.
        behind = ((side < -reflectors["tau"]) & reflectors["opaque"]).cpu().numpy()
        self.far_cameras = []
        for plane in range(len(planes)):
            found = np.flatnonzero(behind[:, plane])
            if len(found) > FAR_CAMERAS:
                found = found[np.linspace(0, len(found) - 1, FAR_CAMERAS).round().astype(int)]
            self.far_cameras.append([_small(cameras[train_indices[i]]) for i in found])
        self.active = bool(reflectors["opaque"].any())

    @torch.no_grad()
    def virtual(self, model: GaussianModel, eyes: torch.Tensor | None = None) -> torch.Tensor:
        """[N] bool: seen through an opaque reflector from one of ``eyes`` (all training
        camera centres when None) and not seen by a camera on that plane's far side."""
        means = model.params["means"].detach()
        if not self.active:
            return torch.zeros(len(means), dtype=torch.bool, device=means.device)
        eyes = self.eyes if eyes is None else eyes
        found = torch.zeros(
            (len(means), len(self.far_cameras)), dtype=torch.bool, device=means.device
        )
        for eye in eyes:
            found |= seen_through_each(means, eye, self.reflectors)

        depths = {}  # rendered once per far camera
        for plane, far in enumerate(self.far_cameras):
            candidates = found[:, plane].nonzero()[:, 0]
            if not far or not len(candidates):
                continue
            seen = torch.zeros(len(candidates), dtype=torch.bool, device=means.device)
            for camera in far:
                if id(camera) not in depths:
                    depths[id(camera)] = _depth(model, camera)
                seen |= _sees(means[candidates], camera, *depths[id(camera)])
            found[candidates[seen], plane] = False
        return found.any(-1)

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


def _small(camera):
    scale = FAR_LONG_SIDE / max(camera.width, camera.height)
    if scale >= 1:
        return camera
    return camera.resized(round(camera.width * scale), round(camera.height * scale))


def _depth(model: GaussianModel, camera) -> tuple[torch.Tensor, torch.Tensor]:
    """Rendered expected depth and alpha of the plain model (no reflection pass)."""
    device = model.device
    world_to_camera = torch.tensor(camera.world_to_camera, dtype=torch.float32, device=device)
    k = torch.tensor(camera.intrinsics, dtype=torch.float32, device=device)
    blank = torch.zeros((model.count, 1), device=device)
    _, depth, alpha, _ = render(
        model, world_to_camera, k, camera.width, camera.height, colors=blank
    )
    return depth, alpha


def _sees(points: torch.Tensor, camera, depth: torch.Tensor, alpha: torch.Tensor):
    """[N]: in the camera's view and not behind the rendered surface there (pixels the
    render leaves mostly empty count as seen)."""
    inside = _in_view(points, camera)
    world_to_camera = torch.tensor(
        camera.world_to_camera, dtype=torch.float32, device=points.device
    )
    k = torch.tensor(camera.intrinsics, dtype=torch.float32, device=points.device)
    local = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    z = local[:, 2].clamp_min(1e-6)
    x = (local[:, 0] / z * k[0, 0] + k[0, 2]).round().long().clamp(0, camera.width - 1)
    y = (local[:, 1] / z * k[1, 1] + k[1, 2]).round().long().clamp(0, camera.height - 1)
    surface, cover = depth[y, x], alpha[y, x]
    return inside & ((cover < 0.5) | (z <= surface * (1 + FAR_DEPTH_SLACK)))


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


def _see_through(opacity, params, weight, reflectors, index) -> torch.Tensor:
    """Opacities [N] with the surface of plane ``index`` made see-through: where the
    reflection layer adds the reflection with ``weight`` (strength · f0), the surface's
    stack of overlapping Gaussians must let ``weight`` of the light through. One Gaussian
    at ``α (1 − weight)`` is not enough when several overlap (their transmittances
    multiply), so each Gaussian's log transmittance is scaled so that the whole stack's,
    estimated at the Gaussian's centre from its in-plane neighbours, reaches the target."""
    from scipy.spatial import cKDTree

    chosen = (weight > 0.01).nonzero()[:, 0]
    if not len(chosen):
        return opacity
    axes = reflectors["axes"][index]
    flat = (params["means"][chosen] @ axes.T).cpu().numpy().astype(np.float64)  # [M,2]
    sigma = params["scales"][chosen].exp().topk(2, dim=-1).values.prod(-1).sqrt()
    sigma = sigma.cpu().numpy().astype(np.float64)
    alpha = opacity[chosen].clamp(1e-4, 0.999).cpu().numpy().astype(np.float64)

    # Neighbour pairs (i, j) with the falloff of Gaussian j at the centre of i.
    pairs = cKDTree(flat).query_pairs(3 * sigma.max(), output_type="ndarray")
    itself = np.repeat(np.arange(len(flat)), 2).reshape(-1, 2)
    pairs = np.concatenate((pairs, pairs[:, ::-1], itself))
    i, j = pairs[:, 0], pairs[:, 1]
    falloff = np.exp(-0.5 * ((flat[i] - flat[j]) ** 2).sum(-1) / sigma[j] ** 2)

    def log_transmittance(alphas):
        """At each centre: the sum over neighbours j of log(1 − α_j G_j)."""
        total = np.zeros(len(flat))
        np.add.at(total, i, np.log1p(-alphas[j] * falloff))
        return np.minimum(total, -1e-9)

    # Target: the stack's coverage times the share that is not reflection. A few
    # fixed-point steps, since the falloff makes the stack nonlinear in the opacities.
    share = weight[chosen].clamp(0, 1).cpu().numpy().astype(np.float64)
    coverage = -np.expm1(log_transmittance(alpha))
    target = np.log(np.clip(1 - coverage * (1 - share), 1e-6, 1.0))
    new = alpha
    for _ in range(20):
        scale = np.clip(target / log_transmittance(new), 0.0, 1.0 / 0.999)
        new = np.clip(-np.expm1(scale * np.log1p(-new)), 0.0, alpha)
    result = opacity.clone()
    result[chosen] = torch.from_numpy(new).to(opacity)
    return result


@torch.no_grad()
def bake_reflections(model: GaussianModel, eyes: torch.Tensor) -> GaussianModel:
    """A copy of ``model`` without the reflection layer, for standard 3DGS viewers.

    For every bounded opaque plane (a mirror), the Gaussians in front of it are mirrored
    across it; the copies that one of ``eyes`` (training camera centres) would see
    through the mirror's rectangle are kept, with their base colour and no view-dependent
    colour (mirroring spherical harmonics is not worth it here). The mirror's own surface
    Gaussians become ``1 − strength · f0`` as opaque, so the copies show through with
    weight ``strength · f0``, as the layer adds them (f0 is applied once, here; Fresnel's
    rise at grazing angles is left out). ``extras["virtual"]`` is 1 for the copies, 0 for
    everything else.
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
        opacity = _see_through(opacity, base, strength[:, index] * f0[index], reflectors, index)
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
        parts.append(
            {
                "means": means[seen],
                "scales": base["scales"][chosen],
                "quats": mirror_quats(base["quats"][chosen], plane[:3]),
                "opacities": base["opacities"][chosen],
                "sh0": base["sh0"][chosen],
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
