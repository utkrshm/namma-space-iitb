"""Experiment-only 2DGS surfel renderer with the existing trainer contract.

Inputs are OpenCV world-to-camera and integer-centred intrinsics. Returns RGB,
expected camera-Z depth, alpha, and gsplat metadata; geometry is in scene units.
The unused third scale is retained for compatibility with existing MCMC state.
"""

import torch
from gsplat import rasterization_2dgs


def render_2dgs(
    model,
    world_to_camera,
    intrinsics,
    width,
    height,
    sh_degree=None,
    mode="antialiased",
    near_plane=0.01,
    colors=None,
    background=None,
):
    if model.reflectors is not None:
        raise ValueError("2DGS experiment does not support the reflection layer")
    if mode not in {"antialiased", "classic"}:
        raise ValueError(f"unsupported requested mode: {mode}")
    params = model.params
    k = intrinsics.clone()
    k[0, 2] += 0.5
    k[1, 2] += 0.5
    if colors is None:
        colors = torch.cat((params["sh0"], params["shn"]), dim=1)
        degree = model.sh_degree if sh_degree is None else sh_degree
    else:
        degree = None
    image, alpha, _normals, _surface_normals, _distortion, _median, info = rasterization_2dgs(
        means=params["means"],
        quats=params["quats"],
        scales=params["scales"].exp(),
        opacities=params["opacities"].sigmoid(),
        colors=colors,
        viewmats=world_to_camera[None],
        Ks=k[None],
        width=width,
        height=height,
        sh_degree=degree,
        packed=False,
        render_mode="RGB+ED",
        near_plane=near_plane,
        backgrounds=None if background is None else background[None],
    )
    return image[0, ..., :-1], image[0, ..., -1], alpha[0, ..., 0], info
