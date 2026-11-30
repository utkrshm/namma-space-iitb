"""Minimal standard 3D Gaussian parameterization, rasterization and PLY I/O."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

SH_C0 = 0.28209479177387814


class GaussianModel(nn.Module):
    """Trainable Gaussian parameters in the conventional graphdeco PLY layout."""

    def __init__(self, values: dict[str, torch.Tensor], degree: int):
        super().__init__()
        self.degree = degree
        self.params = nn.ParameterDict({key: nn.Parameter(value) for key, value in values.items()})

    @property
    def count(self) -> int:
        return len(self.params["means"])


def render(model, world_to_camera, intrinsics, width, height, *, near_plane=0.01, sh_degree=None):
    """Render RGB, expected camera-Z and alpha with gsplat's CUDA rasterizer."""
    from .raster import ensure_cuda_extension

    ensure_cuda_extension()
    from gsplat import rasterization

    k = intrinsics.clone()
    k[0, 2] += 0.5
    k[1, 2] += 0.5
    p = model.params
    output, alpha, info = rasterization(
        means=p["means"],
        quats=torch.nn.functional.normalize(p["quats"], dim=-1),
        scales=p["scales"].exp(),
        opacities=p["opacities"].sigmoid(),
        colors=torch.cat((p["sh0"], p["shn"]), dim=1),
        viewmats=world_to_camera[None],
        Ks=k[None],
        width=width,
        height=height,
        sh_degree=model.degree if sh_degree is None else sh_degree,
        packed=False,
        render_mode="RGB+ED",
        rasterize_mode="antialiased",
        near_plane=near_plane,
    )
    return output[0, ..., :3], output[0, ..., 3], alpha[0, ..., 0], info


def save_ply(path, model) -> None:
    """Write a standard 3DGS binary PLY without project-specific extensions."""
    from plyfile import PlyData, PlyElement

    p = {name: value.detach().float().cpu().numpy() for name, value in model.params.items()}
    n = model.count
    rest = p["shn"].transpose(0, 2, 1).reshape(n, -1)
    data = np.empty(
        n,
        dtype=[
            (name, "<f4")
            for name in (
                "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2".split()
                + [f"f_rest_{i}" for i in range(rest.shape[1])]
                + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
            )
        ],
    )
    for index, axis in enumerate("xyz"):
        data[axis] = p["means"][:, index]
        data["n" + axis] = 0
    for index in range(3):
        data[f"f_dc_{index}"] = p["sh0"][:, 0, index]
    for index in range(rest.shape[1]):
        data[f"f_rest_{index}"] = rest[:, index]
    data["opacity"] = p["opacities"]
    for index in range(3):
        data[f"scale_{index}"] = p["scales"][:, index]
    for index in range(4):
        data[f"rot_{index}"] = p["quats"][:, index]
    PlyData([PlyElement.describe(data, "vertex")], text=False, byte_order="<").write(str(path))
