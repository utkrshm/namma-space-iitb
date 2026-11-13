"""Surface model for 3DGS training: flat Gaussians, normals from their orientation, and
losses that tie the rendered depth to one surface per pixel.

Plain 3DGS renders depth as the alpha-weighted mean of Gaussian *centre* depths and has
no notion of a surface: a stack of semi-transparent layers can average to the right
depth, and normals exist only as finite differences of that depth. The terms here follow
2DGS (Huang et al. 2024) and PGSR (Chen et al. 2024) on the unchanged 3DGS rasteriser:

- ``flatten_penalty``: the shortest axis of every Gaussian shrinks against its middle
  axis, so Gaussians become discs and the shortest axis is their normal;
- ``render_surface``: one extra pass of gsplat (or the CPU rasteriser) with per-Gaussian
  features instead of colours, blended with the same weights as the colour pass:
  the disc normal (shortest axis, flipped towards the camera) and the squared centre
  depth. Gradients reach rotations through the normals, which the depth-only priors
  could never do;
- ``depth_normal_loss``: rendered normal against the normal of the rendered depth
  (2DGS's consistency term), on every pixel the render covers;
- ``depth_spread_loss``: standard deviation of the centre depths along each pixel's
  ray, from E[z²] − E[z]², relative to depth: zero for one surface, large for layers or
  floaters.

Conventions: camera frame is OpenCV (x right, y down, z forward), z-depth in world (SfM)
units; normals are unit vectors in the camera frame facing the camera, as
`spacegen.depth.depth_normals`; intrinsics use integer pixel centres (``render`` moves the
principal point by ½ for gsplat).
"""

from __future__ import annotations

import typing

import torch
import torch.nn.functional as F

from ..depth import depth_normals

# Smooths the square root of the depth spread near zero (relative standard deviation).
SPREAD_EPSILON = 1e-3


class Surface(typing.NamedTuple):
    """One surface pass, all at the render's size.

    - ``normals`` [H,W,3]: alpha-weighted sum of disc normals (length ≤ alpha);
    - ``depth`` [H,W]: expected centre z-depth (gsplat's ED, normalised by alpha);
    - ``depth_squared`` [H,W]: expected squared centre depth (normalised by alpha);
    - ``alpha`` [H,W]: accumulated opacity.
    """

    normals: torch.Tensor
    depth: torch.Tensor
    depth_squared: torch.Tensor
    alpha: torch.Tensor

    def unit_normals(self) -> torch.Tensor:
        return F.normalize(self.normals, dim=-1)


def quaternion_matrix(quats: torch.Tensor) -> torch.Tensor:
    """Rotation matrices [N,3,3] of wxyz quaternions [N,4] (gsplat's order, any length);
    column i is the direction of the Gaussian's axis i."""
    w, x, y, z = F.normalize(quats, dim=-1).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(-1, 3, 3)


def gaussian_normals(params, world_to_camera: torch.Tensor):
    """``(normals, centres)`` in the camera frame, [N,3] each: the shortest axis of each
    Gaussian, flipped to face the camera, and the Gaussian centres. The choice of axis and
    the flip carry no gradient; the direction does (through ``quats``)."""
    rotation = world_to_camera[:3, :3]
    centres = params["means"] @ rotation.T + world_to_camera[:3, 3]
    shortest = params["scales"].detach().argmin(-1)
    axes = quaternion_matrix(params["quats"])
    normals = axes.gather(2, shortest[:, None, None].expand(-1, 3, 1))[..., 0] @ rotation.T
    away = ((normals * centres).sum(-1, keepdim=True) > 0).detach()
    return torch.where(away, -normals, normals), centres


def render_surface(model, world_to_camera, intrinsics, width, height, mode, near_plane=0.01):
    """`Surface` of ``model`` seen by one camera (integer-centre ``intrinsics``). One extra
    rasterisation with 4 feature channels (normal, z²) plus gsplat's expected depth; the
    reflection layer is not involved (surfaces are the plain splat's)."""
    from .model import render

    normals, centres = gaussian_normals(model.params, world_to_camera)
    features = torch.cat((normals, centres[:, 2:3].square()), -1)
    summed, depth, alpha, _ = render(
        model,
        world_to_camera,
        intrinsics,
        width,
        height,
        mode=mode,
        near_plane=near_plane,
        colors=features,
    )
    depth_squared = summed[..., 3] / alpha.clamp_min(1e-6)
    return Surface(summed[..., :3], depth, depth_squared, alpha)


def flatten_penalty(log_scales: torch.Tensor) -> torch.Tensor:
    """Mean over Gaussians of shortest axis / middle axis (0 = flat disc, 1 = no flat
    direction). Only the shortest axis receives a gradient: a disc must not get flatter
    by growing wider. Unit-free, so the same weight suits every SfM scale."""
    ordered = log_scales.sort(dim=-1).values
    return torch.exp(ordered[:, 0] - ordered[:, 1].detach()).mean()


def depth_normal_loss(surface: Surface, intrinsics: torch.Tensor) -> torch.Tensor:
    """Mean 1 − cos between the rendered disc normal and the normal of the rendered depth
    (`spacegen.depth.depth_normals`), on pixels with alpha > 0.5. Both sides receive
    gradients: discs turn to match the depth, and depth bends to match the discs."""
    covered = surface.alpha.detach() > 0.5
    if covered.sum() < 16:
        return surface.depth.new_zeros(())
    from_depth = depth_normals(surface.depth, intrinsics)
    agreement = (surface.unit_normals() * from_depth).sum(-1)
    return (1 - agreement)[covered].mean()


def depth_spread_loss(surface: Surface) -> torch.Tensor:
    """Alpha-weighted mean over pixels of the relative standard deviation of the centre
    depths along the ray, sqrt(Var(z)) / depth, from the rendered z and z² channels
    (minus its value at zero spread). One opaque surface scores 0; a half-transparent
    layer 10% of the depth in front of a wall about 0.05.

    The standard deviation, not the variance: the variance grows with the square of a
    separation, and on a real room (a near floater over a far wall) it ran away within
    a few hundred steps and wiped out the geometry (m-block probe, weight 10).
    """
    variance = (surface.depth_squared - surface.depth.square()).clamp_min(0)
    relative = variance / surface.depth.detach().square().clamp_min(1e-12)
    spread = (relative + SPREAD_EPSILON**2).sqrt() - SPREAD_EPSILON
    return (spread * surface.alpha.detach()).mean()


def downsampled_normals(surface: Surface, size: tuple[int, int]) -> torch.Tensor:
    """Unit rendered normals [h,w,3] at ``size`` (area average of the weighted sums)."""
    small = F.interpolate(surface.normals.permute(2, 0, 1)[None], size=size, mode="area")
    return F.normalize(small[0].permute(1, 2, 0), dim=-1)


def ramp(step: int, steps: int, start: float, length: float) -> float:
    """0 before ``start`` (share of the run), rising linearly to 1 over ``length``."""
    progress = step / max(steps, 1) - start
    if length <= 0:
        return 1.0 if progress >= 0 else 0.0
    return min(max(progress / length, 0.0), 1.0)
