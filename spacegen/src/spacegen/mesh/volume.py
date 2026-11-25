"""Truncated signed distance (TSDF) fusion of rendered depth maps, and surface extraction.

**Frame and units.** Everything here is in the *floor frame* of `spacegen.navmap` and the
nav bundle: x, y, z in metres, z up, floor at z = 0, right-handed.
``floor = (world - origin) @ rotation.T * mpu`` and ``world = floor / mpu @ rotation + origin``
(`FloorTransform`), with ``rotation``/``origin`` from ``scene_frame.json`` and ``mpu`` (metres
per world unit) from `spacegen.navmap.metres_per_unit`, so a mesh vertex and a nav-grid cell
with the same x, y are the same place.

**Fusion** (Curless & Levoy 1996, as in KinectFusion and 2DGS/GOF mesh extraction): each
voxel keeps a running average of the signed distance along the camera's z axis,
``(rendered depth − voxel depth) × mpu``, clamped to ``±trunc``; positive is free space.
Voxels more than ``trunc`` behind the observed surface are not updated, so a voxel that no
view saw keeps weight 0. Depth maps are `View` objects (z-depth in world units, 0 = none).

**Extraction**: marching cubes (scikit-image) on the zero level, only in cubes whose eight
corners were observed. Without that rule the step from an observed −trunc to an unobserved
voxel is a false zero crossing: a ghost sheet one truncation behind every surface.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from skimage import measure

from ..navmap import metres_per_unit


@dataclass(frozen=True)
class FloorTransform:
    """World (SfM units) ↔ floor frame (metres, z up, floor z = 0)."""

    rotation: np.ndarray  # [3, 3] world → floor axes
    origin: np.ndarray  # [3] world point of the floor-frame origin
    mpu: float  # metres per world unit

    @classmethod
    def from_frame(cls, frame) -> FloorTransform:
        """From a `spacegen.scene_frame.SceneFrame` (same scale rule as the nav grid)."""
        return cls(
            np.asarray(frame.rotation, float),
            np.asarray(frame.origin, float),
            metres_per_unit(frame),
        )

    def to_floor(self, world: np.ndarray) -> np.ndarray:
        return (np.asarray(world, float) - self.origin) @ self.rotation.T * self.mpu

    def to_world(self, floor: np.ndarray) -> np.ndarray:
        return np.asarray(floor, float) / self.mpu @ self.rotation + self.origin


@dataclass
class View:
    """One rendered camera: z-depth in world units (0 = none) and optional RGB."""

    camera: object  # spacegen.contracts.Camera at the depth map's size
    depth: torch.Tensor  # [H, W] float32
    rgb: np.ndarray | None = None  # [H, W, 3] uint8
    split: str = "train"


@dataclass(frozen=True)
class VolumeBox:
    """Axis-aligned voxel box in the floor frame; ``low`` is the corner of voxel (0, 0, 0)."""

    low: np.ndarray  # [3] metres
    shape: tuple[int, int, int]
    voxel: float

    @property
    def high(self) -> np.ndarray:
        return self.low + np.asarray(self.shape) * self.voxel

    @property
    def count(self) -> int:
        return int(np.prod(self.shape))

    def centres(self, axis: int) -> np.ndarray:
        """Voxel-centre coordinates (metres) along one axis."""
        return self.low[axis] + (np.arange(self.shape[axis]) + 0.5) * self.voxel


def volume_box(
    camera_xyz: np.ndarray,
    gaussian_xyz: np.ndarray,
    voxel: float,
    margin: float = 2.5,
    percentile: float = 0.5,
    pad: float = 0.3,
    z_bottom: float = -0.25,
    max_voxels: int = 400_000_000,
) -> tuple[VolumeBox, dict]:
    """The voxel box from the data, floor-frame metres.

    The box is the camera positions' extent plus ``margin`` (use the depth range that is
    fused: nothing farther can be meshed), cut to the ``percentile`` …
    ``100 − percentile`` range of the (opaque) Gaussian centres plus ``pad`` (floaters far
    out do not grow it). The bottom is ``z_bottom`` (the floor is z = 0 by definition of
    the frame; the space just below lets the floor surface form). Corners snap to the voxel
    lattice. Returns the box and a dict of how it was chosen.
    """
    camera_xyz = np.asarray(camera_xyz, float)
    gaussian_xyz = np.asarray(gaussian_xyz, float)
    if len(camera_xyz) == 0:
        raise ValueError("volume_box: no cameras")

    cam_low = camera_xyz.min(0) - margin
    cam_high = camera_xyz.max(0) + margin
    if len(gaussian_xyz):
        g_low = np.percentile(gaussian_xyz, percentile, axis=0) - pad
        g_high = np.percentile(gaussian_xyz, 100 - percentile, axis=0) + pad
    else:
        g_low, g_high = cam_low, cam_high
    low = np.maximum(cam_low, g_low)
    high = np.minimum(cam_high, g_high)
    empty = high <= low
    low[empty], high[empty] = cam_low[empty], cam_high[empty]
    low[2] = z_bottom
    high[2] = max(high[2], z_bottom + 1.0)

    low = np.floor(low / voxel) * voxel
    shape = tuple(int(n) for n in np.ceil((high - low) / voxel - 1e-9))
    box = VolumeBox(low, shape, voxel)
    if box.count > max_voxels:
        raise ValueError(
            f"volume_box: {box.count / 1e6:.0f}M voxels > {max_voxels / 1e6:.0f}M; "
            "use a larger voxel"
        )
    inside = np.all((gaussian_xyz >= box.low) & (gaussian_xyz <= box.high), axis=1)
    info = {
        "camera_low_m": np.round(camera_xyz.min(0), 3).tolist(),
        "camera_high_m": np.round(camera_xyz.max(0), 3).tolist(),
        "gaussian_percentile_low_m": np.round(g_low + pad, 3).tolist(),
        "gaussian_percentile_high_m": np.round(g_high - pad, 3).tolist(),
        "margin_m": margin,
        "percentile": percentile,
        "pad_m": pad,
        "low_m": np.round(box.low, 3).tolist(),
        "high_m": np.round(box.high, 3).tolist(),
        "shape": list(shape),
        "voxels": box.count,
        "gaussians_inside_share": float(inside.mean()) if len(inside) else None,
    }
    return box, info


def depth_edges(depth: torch.Tensor, rel: float = 0.08) -> torch.Tensor:
    """Pixels whose 3×3 neighbourhood spans more than ``rel`` of their depth (mixed
    foreground/background pixels; the same rule as `spacegen.navmap`)."""
    valid = depth > 0
    near = torch.where(valid, depth, torch.full_like(depth, float("inf")))
    far = torch.where(valid, depth, torch.zeros_like(depth))
    pool = torch.nn.functional.max_pool2d
    low = -pool(-near[None, None], 3, stride=1, padding=1)[0, 0]
    high = pool(far[None, None], 3, stride=1, padding=1)[0, 0]
    return valid & (((high - low) > rel * depth) | ~torch.isfinite(low))


@torch.no_grad()
def render_views(
    model,
    cameras,
    splits,
    long_side: int,
    device,
    max_range_units: float,
    min_alpha: float = 0.9,
    edge_rel: float = 0.08,
    keep_rgb: bool = True,
    log=print,
) -> list[View]:
    """Render depth (and RGB) of every camera at ``long_side`` pixels on the long side.

    Depth is gsplat's expected z-depth; pixels with alpha below ``min_alpha``, beyond
    ``max_range_units`` or on depth edges get 0.
    """
    from ..splat import render_camera

    views = []
    began = time.perf_counter()
    for index, (camera, split) in enumerate(zip(cameras, splits, strict=True)):
        scale = long_side / max(camera.width, camera.height)
        small = camera.resized(round(camera.width * scale), round(camera.height * scale))
        rgb, depth, alpha, _ = render_camera(model, small, device=device)
        keep = (alpha > min_alpha) & (depth > 0) & (depth < max_range_units)
        depth = torch.where(keep, depth, torch.zeros_like(depth))
        depth = torch.where(depth_edges(depth, edge_rel), torch.zeros_like(depth), depth)
        colour = None
        if keep_rgb:
            colour = (rgb.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        views.append(View(small, depth.float().contiguous(), colour, split))
        if index % 100 == 0:
            log(f"render: view {index + 1}/{len(cameras)} ({time.perf_counter() - began:.0f}s)")
    return views


def _tile_visible(corners_world: np.ndarray, camera, near: float) -> np.ndarray:
    """[T] bool: whether each tile (8 world corners) may project into the camera."""
    w2c = np.asarray(camera.world_to_camera, float)
    k = np.asarray(camera.intrinsics, float)
    local = corners_world @ w2c[:3, :3].T + w2c[:3, 3]  # [T, 8, 3]
    z = local[..., 2]
    all_front = (z > near).all(1)
    zs = np.maximum(z, near)
    u = local[..., 0] / zs * k[0, 0] + k[0, 2]
    v = local[..., 1] / zs * k[1, 1] + k[1, 2]
    outside = (
        (u < -1).all(1) | (u > camera.width).all(1) | (v < -1).all(1) | (v > camera.height).all(1)
    )
    # A tile partly behind the camera may still be visible: keep it unless wholly behind.
    return (z > near).any(1) & ~(all_front & outside)


@torch.no_grad()
def fuse_tsdf(
    views: list[View],
    transform: FloorTransform,
    box: VolumeBox,
    trunc: float,
    device,
    tile: int = 96,
    log=print,
) -> tuple[np.ndarray, np.ndarray]:
    """TSDF (metres, clamped to ±``trunc``) and weight (views) volumes, ``box.shape``.

    Works tile by tile (``tile`` × ``tile`` voxel columns, the full height), each with the
    cameras whose frustum meets it, so GPU memory does not grow with the box.
    """
    nx, ny, nz = box.shape
    tsdf = np.ones(box.shape, np.float32) * trunc
    weight = np.zeros(box.shape, np.float32)
    rotation = torch.tensor(transform.rotation, dtype=torch.float32, device=device)
    origin = torch.tensor(transform.origin, dtype=torch.float32, device=device)
    near_units = 0.05 / transform.mpu
    z_axis = torch.tensor(box.centres(2), dtype=torch.float32, device=device)

    # Tile corners in world coordinates, for frustum culling.
    starts = [(ix, iy) for ix in range(0, nx, tile) for iy in range(0, ny, tile)]
    corners = []
    for ix, iy in starts:
        lo = box.low + np.array([ix, iy, 0]) * box.voxel
        hi = box.low + np.array([min(ix + tile, nx), min(iy + tile, ny), nz]) * box.voxel
        cube = np.array(
            [[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])]
        )
        corners.append(transform.to_world(cube))
    corners = np.stack(corners)
    visible = np.stack([_tile_visible(corners, v.camera, near_units) for v in views], 1)  # [T, V]

    cams = []
    for view in views:
        w2c = torch.tensor(view.camera.world_to_camera, dtype=torch.float32, device=device)
        k = torch.tensor(view.camera.intrinsics, dtype=torch.float32, device=device)
        cams.append((w2c, k))

    began = time.perf_counter()
    updates = 0
    for t, (ix, iy) in enumerate(starts):
        sx, sy = min(tile, nx - ix), min(tile, ny - iy)
        xs = torch.tensor(box.centres(0)[ix : ix + sx], dtype=torch.float32, device=device)
        ys = torch.tensor(box.centres(1)[iy : iy + sy], dtype=torch.float32, device=device)
        grid = torch.stack(torch.meshgrid(xs, ys, z_axis, indexing="ij"), -1).reshape(-1, 3)
        world = grid / transform.mpu @ rotation + origin
        t_sdf = torch.from_numpy(tsdf[ix : ix + sx, iy : iy + sy].reshape(-1)).to(device)
        t_w = torch.from_numpy(weight[ix : ix + sx, iy : iy + sy].reshape(-1)).to(device)
        for v in np.nonzero(visible[t])[0]:
            view = views[v]
            w2c, k = cams[v]
            local = world @ w2c[:3, :3].T + w2c[:3, 3]
            z = local[:, 2]
            zs = z.clamp(min=1e-6)
            u = torch.round(local[:, 0] / zs * k[0, 0] + k[0, 2]).long()
            r = torch.round(local[:, 1] / zs * k[1, 1] + k[1, 2]).long()
            h, w = view.depth.shape
            inside = (z > near_units) & (u >= 0) & (u < w) & (r >= 0) & (r < h)
            observed = view.depth[r.clamp(0, h - 1), u.clamp(0, w - 1)]
            sdf = (observed - z) * transform.mpu
            update = inside & (observed > 0) & (sdf > -trunc)
            sdf = sdf.clamp(max=trunc)
            t_sdf = torch.where(update, (t_sdf * t_w + sdf) / (t_w + 1), t_sdf)
            t_w = t_w + update.float()
            updates += 1
        tsdf[ix : ix + sx, iy : iy + sy] = t_sdf.reshape(sx, sy, nz).cpu().numpy()
        weight[ix : ix + sx, iy : iy + sy] = t_w.reshape(sx, sy, nz).cpu().numpy()
        if t % 20 == 0:
            log(f"fuse: tile {t + 1}/{len(starts)} ({time.perf_counter() - began:.0f}s)")
    log(
        f"fuse: {len(starts)} tiles, {updates} tile-views of {len(starts) * len(views)} "
        f"({time.perf_counter() - began:.0f}s)"
    )
    return tsdf, weight


def observed_cubes(weight: np.ndarray, min_weight: float = 1.0) -> np.ndarray:
    """Bool, ``weight.shape``: True at (i, j, k) when all eight corners of the cube
    [i, i+1] × [j, j+1] × [k, k+1] have weight ≥ ``min_weight`` (last slices False)."""
    seen = weight >= min_weight
    cubes = np.zeros_like(seen)
    core = seen[:-1, :-1, :-1].copy()
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                if dx or dy or dz:
                    core &= seen[
                        dx : dx + core.shape[0], dy : dy + core.shape[1], dz : dz + core.shape[2]
                    ]
    cubes[:-1, :-1, :-1] = core
    return cubes


def extract_surface(
    tsdf: np.ndarray, weight: np.ndarray, box: VolumeBox, min_weight: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero level of the TSDF in observed cubes: vertices (floor metres), faces, and unit
    vertex normals pointing to free space (positive distance). Face winding is
    made to agree with the normals (counter-clockwise seen from the free side)."""
    mask = observed_cubes(weight, min_weight)
    if not mask.any():
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 3))
    vertices, faces, normals, _ = measure.marching_cubes(
        tsdf, level=0.0, spacing=(box.voxel,) * 3, mask=mask
    )
    vertices = vertices + box.low + box.voxel / 2
    faces = faces.astype(np.int64)

    # scikit-image's normals follow the gradient's descent; flip them to point up the
    # gradient (into free space), and orient faces the same way.
    normals = orient_normals(tsdf, box, vertices, normals)
    faces = orient_faces(vertices, faces, normals)
    return vertices, faces, normals


def orient_normals(tsdf, box: VolumeBox, vertices, normals) -> np.ndarray:
    """Unit normals pointing towards increasing TSDF (free space), checked against the
    field's own gradient at the vertices."""
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    if len(vertices) == 0:
        return normals
    index = np.clip(np.round((vertices - box.low) / box.voxel - 0.5).astype(int), 1, None)
    index = np.minimum(index, np.array(tsdf.shape) - 2)
    i, j, k = index.T
    gradient = np.stack(
        (
            tsdf[i + 1, j, k] - tsdf[i - 1, j, k],
            tsdf[i, j + 1, k] - tsdf[i, j - 1, k],
            tsdf[i, j, k + 1] - tsdf[i, j, k - 1],
        ),
        1,
    )
    agree = np.einsum("ij,ij->i", gradient, normals)
    if np.median(agree) < 0:
        normals = -normals
    return normals


def orient_faces(vertices, faces, normals) -> np.ndarray:
    """Faces with winding flipped where its normal disagrees with the vertex normals."""
    if len(faces) == 0:
        return faces
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    face_normal = np.cross(b - a, c - a)
    mean_normal = normals[faces].sum(1)
    flip = np.einsum("ij,ij->i", face_normal, mean_normal) < 0
    faces = faces.copy()
    faces[flip] = faces[flip][:, ::-1]
    return faces


def component_labels(faces: np.ndarray, vertex_count: int) -> tuple[np.ndarray, int]:
    """Connected component of every face (faces sharing a vertex are connected)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(faces) == 0:
        return np.zeros(0, int), 0
    rows = np.concatenate((faces[:, 0], faces[:, 1]))
    cols = np.concatenate((faces[:, 1], faces[:, 2]))
    graph = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(vertex_count,) * 2)
    count, labels = connected_components(graph, directed=False)
    return labels[faces[:, 0]], count


def keep_components(vertices, faces, normals, min_faces: int):
    """Drop connected components with fewer than ``min_faces`` faces and unused vertices.
    Returns vertices, faces, normals, the kept vertex indices and a summary dict."""
    labels, count = component_labels(faces, len(vertices))
    sizes = np.bincount(labels, minlength=count) if count else np.zeros(0, int)
    keep_face = sizes[labels] >= min_faces if len(faces) else np.zeros(0, bool)
    faces = faces[keep_face]
    used = np.unique(faces) if len(faces) else np.zeros(0, int)
    remap = np.full(len(vertices), -1, np.int64)
    remap[used] = np.arange(len(used))
    summary = {
        "components": int(count),
        "components_kept": int((sizes >= min_faces).sum()),
        "faces_dropped": int((~keep_face).sum()),
        "min_faces": int(min_faces),
    }
    return vertices[used], remap[faces], normals[used], used, summary


@torch.no_grad()
def vertex_colours(
    vertices: np.ndarray,
    transform: FloorTransform,
    views: list[View],
    tolerance_m: float,
    device,
    chunk: int = 2_000_000,
) -> np.ndarray:
    """[N, 3] uint8: mean rendered colour over the views where the vertex is the visible
    surface (its depth within ``tolerance_m`` of the rendered depth). Grey when none."""
    total = np.zeros((len(vertices), 3), np.float64)
    count = np.zeros(len(vertices), np.float64)
    world_all = transform.to_world(vertices)
    for start in range(0, len(vertices), chunk):
        world = torch.tensor(world_all[start : start + chunk], dtype=torch.float32, device=device)
        acc = torch.zeros((len(world), 3), dtype=torch.float32, device=device)
        hits = torch.zeros(len(world), dtype=torch.float32, device=device)
        for view in views:
            if view.rgb is None:
                continue
            w2c = torch.tensor(view.camera.world_to_camera, dtype=torch.float32, device=device)
            k = torch.tensor(view.camera.intrinsics, dtype=torch.float32, device=device)
            local = world @ w2c[:3, :3].T + w2c[:3, 3]
            z = local[:, 2].clamp(min=1e-6)
            u = torch.round(local[:, 0] / z * k[0, 0] + k[0, 2]).long()
            r = torch.round(local[:, 1] / z * k[1, 1] + k[1, 2]).long()
            h, w = view.depth.shape
            inside = (local[:, 2] > 0) & (u >= 0) & (u < w) & (r >= 0) & (r < h)
            uc, rc = u.clamp(0, w - 1), r.clamp(0, h - 1)
            observed = view.depth[rc, uc]
            ok = inside & (observed > 0) & ((observed - z).abs() * transform.mpu < tolerance_m)
            rgb = torch.from_numpy(view.rgb).to(device)[rc, uc].float()
            acc += rgb * ok[:, None]
            hits += ok.float()
        total[start : start + len(world)] = acc.cpu().numpy()
        count[start : start + len(world)] = hits.cpu().numpy()
    colours = np.full((len(vertices), 3), 128.0)
    seen = count > 0
    colours[seen] = total[seen] / count[seen, None]
    return np.clip(np.round(colours), 0, 255).astype(np.uint8)
