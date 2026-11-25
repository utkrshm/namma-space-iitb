"""Exercise the actual cached gsplat extension with a CUDA render and backward."""

import json

import torch
from cached_gsplat import ensure_extension
from gsplat import rasterization


def main():
    metadata = ensure_extension()
    device = "cuda:0"
    means = torch.tensor([[0.0, 0.0, 2.0]], device=device, requires_grad=True)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
    scales = torch.full((1, 3), 0.1, device=device)
    opacity = torch.tensor([0.8], device=device)
    colors = torch.tensor([[0.5, 0.5, 0.5]], device=device)
    view = torch.eye(4, device=device)[None]
    intrinsics = torch.tensor([[[30.0, 0, 16], [0, 30.0, 16], [0, 0, 1]]], device=device)
    image, _, _ = rasterization(means, quats, scales, opacity, colors, view, intrinsics, 32, 32)
    image.sum().backward()
    if not torch.isfinite(image).all() or not torch.isfinite(means.grad).all():
        raise RuntimeError("nonfinite real CUDA rasterization or gradient")
    print(json.dumps({**metadata, "image_shape": list(image.shape), "backward": "finite"}))


if __name__ == "__main__":
    main()
