"""Z-buffer depth of a triangle mesh seen by a pinhole camera (PyTorch, CPU or GPU).

Pixel convention of `spacegen.contracts.Camera`: integer pixel centres, ``u = fx·x/z + cx``.
A pixel is covered when its centre lies inside the projected triangle (edges included);
its depth is the camera z of the nearest covering triangle, interpolated linearly in 1/z
(exact for planar triangles under perspective). Triangles with a vertex closer than
``near`` are dropped rather than clipped.
"""

from __future__ import annotations

import torch


def _edge(ax, ay, bx, by, px, py):
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


@torch.no_grad()
def rasterize_depth(
    vertices_camera: torch.Tensor,
    faces: torch.Tensor,
    intrinsics: torch.Tensor,
    width: int,
    height: int,
    near: float = 1e-3,
    budget: int = 16_000_000,
) -> torch.Tensor:
    """[height, width] z-depth of the nearest triangle (0 where none).

    ``vertices_camera``: [N, 3] camera-frame points (x right, y down, z forward);
    ``faces``: [F, 3] vertex indices; ``budget``: pixel candidates per batch (memory).
    """
    device = vertices_camera.device
    depth = torch.full((height * width,), float("inf"), device=device)
    v = vertices_camera.float()
    k = intrinsics.to(device=device, dtype=torch.float32)
    faces = faces.to(device=device, dtype=torch.long)

    z = v[:, 2]
    faces = faces[(z[faces] > near).all(1)]
    if len(faces) == 0:
        return torch.zeros((height, width), device=device)
    zs = z.clamp(min=near)
    u = v[:, 0] / zs * k[0, 0] + k[0, 2]
    r = v[:, 1] / zs * k[1, 1] + k[1, 2]

    fu, fr = u[faces], r[faces]  # [F, 3]
    x0 = torch.ceil(fu.min(1).values).clamp(min=0).long()
    x1 = torch.floor(fu.max(1).values).clamp(max=width - 1).long()
    y0 = torch.ceil(fr.min(1).values).clamp(min=0).long()
    y1 = torch.floor(fr.max(1).values).clamp(max=height - 1).long()
    keep = (x1 >= x0) & (y1 >= y0)
    faces, x0, x1, y0, y1 = faces[keep], x0[keep], x1[keep], y0[keep], y1[keep]
    bw = x1 - x0 + 1
    counts = bw * (y1 - y0 + 1)

    cumulative = counts.cumsum(0)
    start = 0
    while start < len(faces):
        base = int(cumulative[start - 1]) if start else 0
        end = int(
            torch.searchsorted(cumulative, torch.tensor(base + budget, device=device), right=True)
        )
        end = max(end, start + 1)
        sl = slice(start, end)
        c = counts[sl]
        which = torch.repeat_interleave(torch.arange(len(c), device=device), c)
        offset = torch.arange(int(c.sum()), device=device) - torch.repeat_interleave(
            c.cumsum(0) - c, c
        )
        width_of = bw[sl][which]
        px = (x0[sl][which] + offset % width_of).float()
        py = (y0[sl][which] + offset // width_of).float()

        tri = faces[sl][which]
        ax, bx, cx = u[tri[:, 0]], u[tri[:, 1]], u[tri[:, 2]]
        ay, by, cy = r[tri[:, 0]], r[tri[:, 1]], r[tri[:, 2]]
        area = _edge(ax, ay, bx, by, cx, cy)
        w0 = _edge(bx, by, cx, cy, px, py)
        w1 = _edge(cx, cy, ax, ay, px, py)
        w2 = _edge(ax, ay, bx, by, px, py)
        sign = torch.sign(area)
        inside = (area != 0) & (w0 * sign >= 0) & (w1 * sign >= 0) & (w2 * sign >= 0)
        safe = torch.where(area != 0, area, torch.ones_like(area))
        inverse = (w0 / zs[tri[:, 0]] + w1 / zs[tri[:, 1]] + w2 / zs[tri[:, 2]]) / safe
        good = inside & (inverse > 0)
        flat = py[good].long() * width + px[good].long()
        depth.scatter_reduce_(0, flat, 1.0 / inverse[good], reduce="amin")
        start = end

    depth = torch.where(torch.isfinite(depth), depth, torch.zeros_like(depth))
    return depth.reshape(height, width)
