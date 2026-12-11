"""Train one Gaussian splat on solved cameras.

Input: a `spacegen.sfm.Solution` (undistorted cameras + images + SfM points) and,
optionally, monocular depth (``<out>/depth``).

Output (``<out>/splat/`` or a block directory):
    scene.ply (+ scene.json)   standard 3DGS PLY, SfM world coordinates
    cameras.json               cameras with refined poses (train) or as solved (held out)
    checkpoint.pt              parameters, per-image corrections, step
    training.jsonl             loss, PSNR, Gaussian count, speed, GPU memory
    metrics.json               held-out PSNR / SSIM / LPIPS (+ colour-corrected PSNR)

What the trainer does, and why:
- **MCMC densification** (Kheradmand et al. 2024) with a fixed Gaussian budget. Its noise
  is lr × covariance in world units, so it is divided by radius². Coorg's radius of about 11
  otherwise made it about 120× too strong, and the scene fogged.
- **Screen-size pruning:** a Gaussian covering more than 15% of the image is relocated. It
  stops near-camera floaters and out-of-memory errors in tile intersection.
- **Per-image pose and colour (affine) corrections.** Phones auto-expose and white-balance
  every frame; without this the splat bakes exposure changes into the scene as fog.
- **Depth and normal priors:** L1 against monocular inverse depth fitted to the SfM
  points (`spacegen.depth.align_depth_maps`), and agreement of normals, weighted towards
  textureless pixels. A scale-free patch Pearson correlation, the earlier prior, cannot
  see a blob uniformly in front of a wall patch. Faded to zero at mid-training, it left
  blank walls bumpy and smeared off the filmed path (vyas-room). The weight now decays
  exponentially over the whole run.
- **Clipped pixels:** where the capture is saturated (blown-out windows), a brighter
  render is not penalized, so windows do not pull their surroundings into a grey haze.
- **Hard views:** 30% of the steps train a view drawn by its last error squared. A door
  leaf filmed in 3 of 344 frames otherwise got 1% of the steps and never filled in.
- **Anti-aliased rasterization** (Mip-Splatting's 2D filter in gsplat): no shimmering when
  the tour zooms out or the viewer moves away.

Held-out views never contribute gradients. They are scored with identity colour
correction (standard PSNR) and with a fitted affine colour map (``psnr_cc``), because
exposure belongs to the capture, not the scene.
"""

from __future__ import annotations

import json
import math
import time
import typing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config import SplatConfig
from ..contracts import Camera
from ..depth import depth_normals, near_inverse_depth, pearson_loss, read_rgb
from .model import SH_C0, GaussianModel, load_ply, render, save_ply, write_json


def ssim(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean SSIM of [H,W,3] images, 11×11 Gaussian window (separable)."""
    x, y = prediction.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]
    axis = torch.arange(11, dtype=x.dtype, device=x.device) - 5
    kernel = torch.exp(-(axis**2) / (2 * 1.5**2))
    kernel = kernel / kernel.sum()
    horizontal = kernel.view(1, 1, 1, 11).expand(3, 1, 1, 11)
    vertical = kernel.view(1, 1, 11, 1).expand(3, 1, 11, 1)

    def blur(value):
        return F.conv2d(F.conv2d(value, horizontal, groups=3), vertical, groups=3)

    mean_x, mean_y = blur(x), blur(y)
    var_x = blur(x * x) - mean_x.square()
    var_y = blur(y * y) - mean_y.square()
    covariance = blur(x * y) - mean_x * mean_y
    numerator = (2 * mean_x * mean_y + 0.01**2) * (2 * covariance + 0.03**2)
    denominator = (mean_x.square() + mean_y.square() + 0.01**2) * (var_x + var_y + 0.03**2)
    return (numerator / denominator).mean()


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(-10 * torch.log10((a - b).square().mean().clamp_min(1e-12)))


def wall_metric_errors(rendered_depth, alpha, reference_depth, mask) -> dict:
    """Wall-region metrics; depth is in SfM units and reference is a prior, not truth."""
    valid_reference = torch.isfinite(reference_depth) & (reference_depth > 0)
    wall = mask.bool()
    count = int(wall.sum())
    visible = wall & valid_reference & torch.isfinite(rendered_depth) & (rendered_depth > 0)
    visible &= torch.isfinite(alpha) & (alpha > 0.5)
    valid_count = int(visible.sum())
    return {
        "mask_pixels": count,
        "alpha_finite_pixels": int((wall & torch.isfinite(alpha)).sum()),
        "valid_pixels": valid_count,
        "coverage": valid_count / count if count else None,
        "rendered_alpha_mean": (
            float(alpha[wall & torch.isfinite(alpha)].mean())
            if (wall & torch.isfinite(alpha)).any()
            else None
        ),
        "depth_mae_sfm_units": (
            float(
                (rendered_depth[visible].double() - reference_depth[visible].double()).abs().mean()
            )
            if valid_count
            else None
        ),
    }


def wall_regions(config, paths):
    """Map image indices to conservative normalized rectangles or explicit mask files."""
    regions = {}
    if config.wall_roi_associations:
        data = json.loads(Path(config.wall_roi_associations).read_text())
        by_stem = {
            entry["stem"]: entry["wall_roi_xyxy_normalized"]
            for entry in data["frames"]
            if entry.get("wall_roi_xyxy_normalized") is not None
        }
        regions.update({i: by_stem[p.stem] for i, p in enumerate(paths) if p.stem in by_stem})
    if config.wall_mask_dir:
        folder = Path(config.wall_mask_dir)
        if not folder.is_dir():
            raise ValueError(f"wall mask directory not found: {folder}")
        regions.update(
            {
                i: folder / (p.stem + ".npy")
                for i, p in enumerate(paths)
                if (folder / (p.stem + ".npy")).exists()
            }
        )
    return regions


def wall_mask(region, height, width, device):
    if isinstance(region, Path):
        array = np.load(region, allow_pickle=False)
        if array.ndim != 2:
            raise ValueError(f"wall mask must be 2D: {region}")
        mask = torch.as_tensor(array.astype(bool), device=device)[None, None].float()
        return F.interpolate(mask, size=(height, width), mode="nearest")[0, 0].bool()
    x0, y0, x1, y1 = region
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"invalid normalized wall rectangle: {region}")
    ys = (torch.arange(height, device=device) + 0.5) / height
    xs = (torch.arange(width, device=device) + 0.5) / width
    return (ys[:, None] >= y0) & (ys[:, None] < y1) & (xs[None, :] >= x0) & (xs[None, :] < x1)


def wall_normal_metrics(depth, reference, alpha, mask, k):
    """Camera-facing depth normals, absolute component error, five-pixel valid stencil."""
    valid = mask & torch.isfinite(depth) & (depth > 0) & torch.isfinite(reference) & (reference > 0)
    valid &= torch.isfinite(alpha) & (alpha > 0.5)
    stencil = torch.zeros_like(valid)
    stencil[1:-1, 1:-1] = (
        valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:]
    )
    a = depth_normals(torch.nan_to_num(depth, nan=0, posinf=0, neginf=0), k)
    b = depth_normals(torch.nan_to_num(reference, nan=0, posinf=0, neginf=0), k)
    stencil &= (a.norm(dim=-1) > 0.5) & (b.norm(dim=-1) > 0.5)
    count = int(stencil.sum())
    return {
        "normal_valid_pixels": count,
        "normal_mae_components": float((a[stencil] - b[stencil]).abs().mean()) if count else None,
    }


def wall_primitive_selection(means, world_to_camera, k, mask, depth, reference, alpha):
    """Centers in ROI and within 5% of both expected rendered depth and prior.

    This is an approximate depth-occlusion filter, not rasterizer contribution or identity.
    It misses large splats whose centers lie outside the ROI and can include blended layers.
    """
    h, w = mask.shape
    xyz = means @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    z = xyz[:, 2]
    safe_z = torch.where(z > 0, z, torch.ones_like(z))
    u = torch.round(k[0, 0] * xyz[:, 0] / safe_z + k[0, 2]).long()
    v = torch.round(k[1, 1] * xyz[:, 1] / safe_z + k[1, 2]).long()
    inside = torch.isfinite(xyz).all(dim=1) & (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v = u.clamp(0, w - 1), v.clamp(0, h - 1)
    d, r, a = depth[v, u], reference[v, u], alpha[v, u]
    return (
        inside
        & mask[v, u]
        & torch.isfinite(d)
        & torch.isfinite(r)
        & (r > 0)
        & torch.isfinite(a)
        & (a > 0.5)
        & ((z - d).abs() <= 0.05 * d)
        & ((z - r).abs() <= 0.05 * r)
    )


@torch.no_grad()
def record_wall_diagnostics(
    step, model, cameras, paths, priors, regions, corrections, train_indices, config, output
):
    """Render each annotated camera sequentially, normally at the loaded prior grid."""
    rows = []
    selected = torch.zeros(model.count, dtype=torch.bool, device=model.device)
    for index, region in regions.items():
        prior = priors.get(index, model.device) if priors is not None else None
        has_prior = prior is not None and prior.metric is not None
        if has_prior:
            h, w = prior.metric.shape
        else:
            source = cameras[index]
            scale = min(1, 478 / max(source.width, source.height))
            w, h = max(1, round(source.width * scale)), max(1, round(source.height * scale))
        camera = cameras[index].resized(w, h)
        k = torch.tensor(camera.intrinsics, dtype=torch.float32, device=model.device)
        pose = torch.tensor(camera.camera_to_world, dtype=torch.float32, device=model.device)
        if config.pose_refinement and index in train_indices and step >= config.pose_start_step:
            pose = corrections.camera_to_world(index, pose)
        view = torch.linalg.inv(pose)
        _, depth, alpha, _ = render(model, view, k, w, h, mode=config.rasterize_mode)
        if has_prior:
            inverse = prior.metric
            reference = torch.where(
                torch.isfinite(inverse) & (inverse > 0), inverse.clamp_min(1e-12).reciprocal(), 0
            )
        else:
            reference = torch.zeros_like(depth)
        mask = wall_mask(region, h, w, model.device)
        picked = wall_primitive_selection(
            model.params["means"], view, k, mask, depth, reference, alpha
        )
        selected |= picked
        opacities = model.params["opacities"].sigmoid()[picked]
        opacities = opacities[torch.isfinite(opacities)]
        row = {
            "camera": camera.name,
            "image": str(paths[index]),
            "status": "ok" if has_prior else "missing_metric_prior",
            "camera_pose": "refined_train"
            if config.pose_refinement and index in train_indices and step >= config.pose_start_step
            else "solved",
            "width": w,
            "height": h,
            "mask_fraction_image": float(mask.float().mean()),
            **wall_metric_errors(depth, alpha, reference, mask),
            **wall_normal_metrics(depth, reference, alpha, mask, k),
            "associated_primitives": int(picked.sum()) if has_prior else None,
            "associated_opacity_finite_count": int(opacities.numel()),
            "associated_intrinsic_opacity_mean": float(opacities.mean())
            if opacities.numel()
            else None,
        }
        rows.append(row)
    opacity = model.params["opacities"].sigmoid()[selected]
    opacity = opacity[torch.isfinite(opacity)]

    def weighted(key, count_key):
        samples = sum(row.get(count_key, 0) for row in rows if row.get(key) is not None)
        value = (
            sum(row[key] * row[count_key] for row in rows if row.get(key) is not None) / samples
            if samples
            else None
        )
        return {"samples": samples, "mean": value}

    report = {
        "step": step,
        "roi": "conservative annotated ROI, not full wall",
        "reference": "loaded composite depth prior in SfM units, not ground truth",
        "normal_reference": "camera-facing normals of composite depth prior; component MAE",
        "primitive_mapping": (
            "center in ROI and within 5% of rendered expected depth and prior; "
            "approximate occlusion, not contribution or identity"
        ),
        "views": rows,
        "pixel_weighted_alpha": weighted("rendered_alpha_mean", "alpha_finite_pixels"),
        "pixel_weighted_depth_mae_sfm": weighted("depth_mae_sfm_units", "valid_pixels"),
        "pixel_weighted_normal_mae_components": weighted(
            "normal_mae_components", "normal_valid_pixels"
        ),
        "unique_associated_primitives": int(selected.sum()),
        "associated_scope": "union of cameras with metric priors; missing priors excluded",
        "unique_associated_opacity_finite_count": int(opacity.numel()),
        "unique_associated_intrinsic_opacity_mean": float(opacity.mean())
        if opacity.numel()
        else None,
    }
    with (output / "wall_metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(report, allow_nan=False) + "\n")


def rotation_6d(value: torch.Tensor) -> torch.Tensor:
    a, b = value[..., :3], value[..., 3:]
    x = F.normalize(a, dim=-1)
    y = F.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack((x, y, torch.cross(x, y, dim=-1)), dim=-1)


class Corrections(torch.nn.Module):
    """Per-image pose increment (camera frame) and colour map, both starting at identity.

    The colour map is one affine map per image (``colour`` [N,12]: 3×3 matrix and offset,
    as residuals from identity), or with ``grid`` = (depth, height, width) a bilateral
    grid of such maps per image (``grid`` [N,12,D,H,W]; Chen et al. 2007, as used for
    radiance fields by Wang et al. 2024): the map depends on pixel position and
    brightness, so it absorbs a phone's local tone mapping and vignetting, which one
    affine map per image cannot, and which the splat would otherwise bake into its
    colours as blotches.
    """

    def __init__(self, count: int, grid: tuple[int, int, int] | None = None):
        super().__init__()
        self.pose = torch.nn.Parameter(torch.zeros(count, 9))
        self.colour = torch.nn.Parameter(torch.zeros(count, 12))
        self.grid = torch.nn.Parameter(torch.zeros(count, 12, *grid)) if grid else None
        self.register_buffer("identity", torch.tensor([1.0, 0, 0, 0, 1, 0]))

    @classmethod
    def for_state(cls, state: dict) -> Corrections:
        """Empty corrections shaped like a saved ``state_dict``."""
        grid = state.get("grid")
        return cls(len(state["pose"]), tuple(grid.shape[2:]) if grid is not None else None)

    @property
    def colour_parameter(self) -> torch.nn.Parameter:
        return self.grid if self.grid is not None else self.colour

    def camera_to_world(self, index: int, base: torch.Tensor) -> torch.Tensor:
        delta = torch.eye(4, device=base.device)
        delta[:3, :3] = rotation_6d(self.pose[index, :6] + self.identity)
        delta[:3, 3] = self.pose[index, 6:]
        return base @ delta

    def apply_colour(self, index: int, rgb: torch.Tensor, constant: bool = False) -> torch.Tensor:
        """``rgb`` [H,W,3] through image ``index``'s colour map. ``constant`` uses the mean
        of a grid's cells as one affine map, so every cell gets the same gradient and the
        grid stays constant (the affine model) until it is let free."""
        if self.grid is None or constant:
            residual = self.colour[index] if self.grid is None else self.grid[index].mean((1, 2, 3))
            matrix = torch.eye(3, device=rgb.device) + residual[:9].view(3, 3)
            return rgb @ matrix.T + residual[9:]
        return bilateral_slice(self.grid[index], rgb)

    def colour_penalty(self, index: int, tv_weight: float) -> torch.Tensor:
        """L2 of the residual map, plus for grids ``tv_weight`` × total variation."""
        if self.grid is None:
            return self.colour[index].square().sum()
        cell = self.grid[index]
        variation = sum(cell.diff(dim=d).square().mean() for d in (1, 2, 3))
        return cell.square().mean() + tv_weight * variation

    def grid_variation(self, train: torch.Tensor) -> torch.Tensor:
        """gsplat's bilateral-grid total variation over the ``train`` images' grids: per
        grid axis (grey level, height, width), the mean squared difference of neighbouring
        cells over all images and coefficients, summed over the axes."""
        grids = self.grid[train]
        return sum(grids.diff(dim=d).square().mean() for d in (2, 3, 4))

    @torch.no_grad()
    def centre(self, train: torch.Tensor) -> None:
        """Zero-mean colour maps over the training images: a shared offset in every map is
        the same as a change of the Gaussians' colours, so this pins the canonical colours
        to the average training exposure, which viewers and held-out views render."""
        parameter = self.colour_parameter
        parameter[train] -= parameter[train].mean(0)


def bilateral_slice(residual: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
    """``rgb`` [H,W,3] through the bilateral grid ``residual`` [12,D,H',W'] of affine maps
    (residuals from identity), indexed by pixel position and grey level (trilinear)."""
    height, width = rgb.shape[:2]
    grey = (rgb.detach() @ rgb.new_tensor([0.299, 0.587, 0.114])).clamp(0, 1) * 2 - 1
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, height, device=rgb.device),
        torch.linspace(-1, 1, width, device=rgb.device),
        indexing="ij",
    )
    # grid_sample's last axis is (x, y, z) = (width, height, depth) of the grid.
    where = torch.stack((xs, ys, grey), -1)[None, None]  # [1,1,H,W,3]
    maps = F.grid_sample(residual[None], where, align_corners=True)[0, :, 0]  # [12,H,W]
    matrix = maps[:9].reshape(3, 3, height, width)
    return rgb + torch.einsum("ijhw,hwj->hwi", matrix, rgb) + maps[9:].permute(1, 2, 0)


def fit_colour(rendered: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Least-squares affine colour map rendered → target, applied to ``rendered``."""
    x = torch.cat((rendered.reshape(-1, 3), torch.ones_like(rendered[..., :1]).reshape(-1, 1)), 1)
    y = target.reshape(-1, 3)
    gram = (x.T @ x).double() + 1e-6 * torch.eye(4, device=x.device, dtype=torch.float64)
    solution = torch.linalg.solve(gram, (x.T @ y).double()).float()
    return (x @ solution).reshape(rendered.shape).clamp(0, 1)


def patch_pearson(depth: torch.Tensor, prior: torch.Tensor, valid: torch.Tensor, grid: int = 4):
    """Mean of global and per-patch Pearson losses (local shape matters more than global)."""
    height, width = prior.shape
    losses = [pearson_loss(depth, prior, valid)]
    for row in range(grid):
        for column in range(grid):
            rows = slice(row * height // grid, (row + 1) * height // grid)
            columns = slice(column * width // grid, (column + 1) * width // grid)
            if valid[rows, columns].sum() > 64:
                losses.append(
                    pearson_loss(depth[rows, columns], prior[rows, columns], valid[rows, columns])
                )
    return torch.stack(losses).mean()


class Images:
    """uint8 RGB per (image, downscale) in pinned CPU memory, loaded in parallel."""

    def __init__(
        self, paths: list[Path], long_side: int, levels: set[int], workers: int = 16, indices=None
    ):
        # Only ``indices`` (default: all) are loaded; a block uses a few hundred of a
        # capture's images, and pinned memory adds to the pressure systemd-oomd watches.
        self.images: dict[tuple[int, int], torch.Tensor] = {}
        chosen = range(len(paths)) if indices is None else sorted(set(indices))
        jobs = [(i, level) for level in sorted(levels) for i in chosen]
        with ThreadPoolExecutor(workers) as pool:
            loaded = pool.map(lambda job: read_rgb(paths[job[0]], long_side, job[1]), jobs)
            pin = torch.cuda.is_available()  # pinned memory needs CUDA
            for job, image in zip(jobs, loaded, strict=True):
                tensor = torch.from_numpy(image)
                self.images[job] = tensor.pin_memory() if pin else tensor

    def get(self, index: int, level: int, device) -> torch.Tensor:
        return self.images[index, level].to(device, non_blocking=True).float().div_(255)


class Prior(typing.NamedTuple):
    """One image's depth prior on the depth-map grid (`Priors.get`).

    - ``mono``: the relative monocular inverse depth (for the scale-free fallback);
    - ``metric``: the depth target as inverse depth in SfM units, 0 = none; None when the
      image has no fit and no stereo;
    - ``measured``: bool mask of the stereo pixels, or None;
    - ``planar``: bool mask of the plane pixels (`spacegen.planar`), or None;
    - ``confidence``: with depth fusion, the weight [0, 1] of each depth target
      (`spacegen.depth_fusion.FusedDepth.confidence`), else None;
    - ``normal_inverse``: with depth fusion, the seam-free inverse depth that prior
      normals come from, else None (normals then come from ``metric``).
    """

    mono: torch.Tensor
    metric: torch.Tensor | None
    measured: torch.Tensor | None
    planar: torch.Tensor | None
    confidence: torch.Tensor | None = None
    normal_inverse: torch.Tensor | None = None


class RefinementStrategy:
    """MCMC adapter that can suppress relocation while retaining its noise update."""

    def __init__(self, strategy, relocation_enabled: bool):
        self.strategy = strategy
        self.relocation_enabled = relocation_enabled
        self.last = {"relocated": 0, "added": 0}

    def __getattr__(self, name):
        return getattr(self.strategy, name)

    def step_post_backward(self, params, optimizers, state, step, info, lr):
        self.last = {"relocated": 0, "added": 0}
        original_relocate = self.strategy._relocate_gs
        original_add = self.strategy._add_new_gs

        def relocate(*args, **kwargs):
            count = original_relocate(*args, **kwargs) if self.relocation_enabled else 0
            self.last["relocated"] = int(count)
            return count

        def add(*args, **kwargs):
            count = original_add(*args, **kwargs)
            self.last["added"] = int(count)
            return count

        self.strategy._relocate_gs = relocate
        self.strategy._add_new_gs = add
        try:
            self.strategy.step_post_backward(params, optimizers, state, step, info, lr)
        finally:
            self.strategy._relocate_gs = original_relocate
            self.strategy._add_new_gs = original_add


def reset_diagnostic_logs(output: Path, first: int) -> None:
    """Remove stale rows on a fresh start or after the restored checkpoint."""
    for path in (
        output / "wall_metrics.jsonl",
        output / "refinement.jsonl",
        output / "screen_size.jsonl",
    ):
        if not first:
            path.unlink(missing_ok=True)
        elif path.exists():
            rows = [
                line for line in path.read_text().splitlines() if json.loads(line)["step"] < first
            ]
            path.write_text("".join(line + "\n" for line in rows))


class Priors:
    """Depth priors per image, loaded lazily; ``get`` returns a `Prior`.

    With ``fusion`` (`spacegen.depth_fusion.FusionSettings`, `SplatConfig.depth_fusion`),
    ``metric`` is the fused depth of `spacegen.depth_fusion.fused_prior` (monocular shape
    fitted to stereo in a sliding window, raw stereo on textured pixels), with its
    confidence and its seam-free normal source; ``measured`` marks the stereo pixels it
    kept (depth edges dropped).

    Without (the old prior): ``metric`` is the fitted monocular depth (``a · mono + b``
    from ``alignment.json``; nearer than the image's SfM points, the scaled metric depth,
    `spacegen.depth.near_inverse_depth`), replaced by the multi-view stereo depth
    (``mvs/<stem>.npy``) wherever that exists. Without a fit, only MVS pixels have a
    value and the rest are 0.

    Either way, the wall, floor and ceiling planes (``planar/<stem>.npz``,
    `spacegen.planar`) replace the target where they exist, and with ``masks``
    (`spacegen.transients.TransientMasks`), flagged pixels have no target.
    """

    def __init__(
        self, folder: Path, paths: list[Path], planar: bool = False, masks=None, fusion=None
    ):
        self.masks = masks
        self.folder = Path(folder)
        self.fusion = fusion
        self.image_paths = list(paths)
        self.paths = [Path(folder) / (p.stem + ".npy") for p in paths]
        self.mvs_paths = [Path(folder) / "mvs" / (p.stem + ".npy") for p in paths]
        self.metric_paths = [Path(folder) / "metric" / (p.stem + ".npy") for p in paths]
        self.planar_paths = [
            Path(folder) / "planar" / (p.stem + ".npz") if planar else None for p in paths
        ]
        fits_path = Path(folder) / "alignment.json"
        fits = json.loads(fits_path.read_text()) if fits_path.exists() else {}
        self.fits = [fits.get(p.stem) for p in paths]
        scales_path = Path(folder) / "metric" / "scale.json"
        scales = json.loads(scales_path.read_text()) if scales_path.exists() else {}
        self.scales = [scales.get(p.stem) for p in paths]
        self.cache: dict[int, tuple] = {}

    def _load_old(self, index: int) -> tuple:
        loaded = [np.load(self.paths[index])]
        for path in (self.mvs_paths[index], self.metric_paths[index]):
            loaded.append(np.load(path) if path.exists() else None)
        return tuple(loaded)

    def _load_fused(self, index: int) -> tuple:
        """``(mono, fused inverse depth, stereo mask, confidence, normal inverse depth)``."""
        from ..depth_fusion import fused_prior

        mono = np.load(self.paths[index])
        fused = fused_prior(
            self.folder,
            self.paths[index].stem,
            self.image_paths[index] if self.image_paths[index].exists() else None,
            fit=self.fits[index] or {},
            scale_entry=self.scales[index] or {},
            settings=self.fusion,
        )
        if fused is None:
            return mono, None, None, None, None

        def inverse(depth):
            return np.where(depth > 0, 1 / np.maximum(depth, 1e-12), 0).astype(np.float32)

        return (
            mono,
            inverse(fused.depth),
            fused.stereo_mask if fused.stereo_mask.any() else None,
            fused.confidence,
            inverse(fused.normals_source_depth),
        )

    def get(self, index: int, device) -> Prior | None:
        if index not in self.cache:
            if not self.paths[index].exists():
                return None
            loaded = list(self._load_fused(index) if self.fusion else self._load_old(index))
            plane_path = self.planar_paths[index]
            if plane_path is not None and plane_path.exists():
                with np.load(plane_path) as planes:
                    loaded.append(np.where(planes["planar"], planes["inverse"], 0.0))
            else:
                loaded.append(None)
            self.cache[index] = tuple(
                None
                if v is None
                else torch.from_numpy(v if v.dtype == bool else v.astype(np.float32))
                for v in loaded
            )
        values = [None if v is None else v.to(device, non_blocking=True) for v in self.cache[index]]
        if self.fusion:
            mono, metric, measured, confidence, normal_inverse, plane_inverse = values
        else:
            mono, mvs_depth, metres, plane_inverse = values
            confidence = normal_inverse = None
            fit = self.fits[index]
            metric = None
            if fit is not None:
                metric = near_inverse_depth(fit["a"] * mono + fit["b"], metres, self.scales[index])
            measured = None
            if mvs_depth is not None and (mvs_depth > 0).any():
                measured = mvs_depth > 0
                mvs_inverse = torch.where(measured, 1 / mvs_depth.clamp_min(1e-9), 0.0)
                metric = (
                    mvs_inverse if metric is None else torch.where(measured, mvs_inverse, metric)
                )
        planar = None
        if plane_inverse is not None and metric is not None and (plane_inverse > 0).any():
            planar = plane_inverse > 0
            metric = torch.where(planar, plane_inverse, metric)
            if normal_inverse is not None:
                normal_inverse = torch.where(planar, plane_inverse, normal_inverse)
        hidden = None if self.masks is None else self.masks.get(index, device)
        if hidden is not None and metric is not None:
            metric = torch.where(hidden, 0.0, metric)
            measured = None if measured is None else measured & ~hidden
            planar = None if planar is None else planar & ~hidden
            confidence = None if confidence is None else torch.where(hidden, 0.0, confidence)
        return Prior(mono, metric, measured, planar, confidence, normal_inverse)


def textureless_weight(rgb: torch.Tensor, scale: float, relative: bool = False) -> torch.Tensor:
    """Per pixel, exp(−(gradient magnitude / scale)²) of the grey image [H,W,3] → [H,W].

    ``relative`` takes the gradient of log(grey + 0.02) instead (relative contrast), so
    dark wood grain counts as texture as bright texture of the same contrast does.
    """
    grey = rgb.mean(-1)[None, None]
    if relative:
        grey = torch.log(grey.clamp_min(0) + 0.02)
    padded = F.pad(grey, (1, 1, 1, 1), mode="replicate")
    along_x = (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2]) / 2
    along_y = (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1]) / 2
    gradient = F.max_pool2d(torch.hypot(along_x, along_y), 3, stride=1, padding=1)[0, 0]
    return torch.exp(-((gradient / scale) ** 2))


def fusion_settings(config: SplatConfig):
    """`spacegen.depth_fusion.FusionSettings` for ``config``, or None for the old prior."""
    if not config.depth_fusion:
        return None
    from ..depth_fusion import FusionSettings

    return FusionSettings(stereo=config.stereo_source)


def prior_weights(prior: Prior, textureless: torch.Tensor):
    """``(valid, depth weight, normal weight, normal source)`` of a `Prior`, all [h,w] on
    the depth grid; ``textureless`` is `textureless_weight` of the image on that grid and
    ``normal source`` the inverse depth prior normals are taken from.

    Old prior: monocular depth smears across object edges, so it is compared only away
    from them; stereo (``measured``) and plane pixels everywhere they exist, at full
    weight; monocular depth gets full weight on blank surfaces and a fifth on texture,
    where the photometric loss knows better. Normals of the smooth monocular shape count
    on blank, non-stereo pixels, and the planes' normals on every plane pixel.

    Fused prior: the depth weight is the fusion's confidence (which already holds the
    texture and edge logic), planes at full weight; the normal prior stays on wherever
    the target is valid (stereo pixels too), weighted by textureless × confidence, and
    its normals come from the seam-free smooth map.
    """
    metric, measured, planar = prior.metric, prior.measured, prior.planar
    if measured is None:
        measured = torch.zeros_like(metric, dtype=torch.bool)
    if planar is None:
        planar = torch.zeros_like(metric, dtype=torch.bool)
    gy, gx = torch.gradient(metric)
    smooth = torch.hypot(gx, gy) / metric.clamp_min(1e-6) < 0.05
    if prior.confidence is not None:
        valid = (metric > 0) & ((prior.confidence > 0) | planar)
        depth_weight = torch.where(planar, 1.0, prior.confidence)
        normal_weight = torch.where(planar & smooth, 1.0, textureless * prior.confidence * valid)
        source = prior.normal_inverse if prior.normal_inverse is not None else metric
        return valid, depth_weight, normal_weight, source
    # MVS depths passed a multi-view check, and planes fit a wall's depth as a whole.
    trusted = measured | planar
    valid = (metric > 0) & (trusted | smooth)
    depth_weight = torch.where(trusted, 1.0, 0.2 + 0.8 * textureless)
    normal_weight = torch.where(planar & smooth, 1.0, textureless * (valid & ~measured & smooth))
    return valid, depth_weight, normal_weight, metric


def texture_scale(config: SplatConfig) -> tuple[float, bool]:
    """``(scale, relative)`` arguments of `textureless_weight` for ``config``."""
    if config.textureless_relative:
        return config.textureless_relative_gradient, True
    return config.textureless_gradient, False


def prior_losses(
    depth,
    alpha,
    target,
    intrinsics,
    prior: Prior,
    config: SplatConfig,
    surface=None,
    trusted_scale: float = 1.0,
):
    """``(depth loss, normal loss)`` of one render against its depth prior.

    ``depth`` and ``alpha`` are the render's, ``target`` the image, all at full size;
    ``prior`` is `Priors.get`'s `Prior`. The comparison runs at the prior's resolution.

    The normal prior is compared with the normals of the rendered depth and/or the
    rendered disc normals of ``surface`` (`spacegen.splat.surface.Surface`), as
    ``config.normal_prior_target`` says; without ``surface`` only depth normals are
    available. ``trusted_scale`` multiplies the weight of stereo and plane pixels (and
    of plane normals) without changing the normalisation, so a caller that fades the
    whole loss can keep those pixels at full weight.
    """
    mono, metric = prior.mono, prior.metric
    size = mono.shape
    small_depth = F.interpolate(depth[None, None], size=size, mode="area")[0, 0]
    small_alpha = F.interpolate(alpha[None, None], size=size, mode="area")[0, 0]
    opaque = small_alpha.detach() > 0.5
    if metric is None:
        return patch_pearson(small_depth, mono, opaque), small_depth.new_zeros(())
    small_target = F.interpolate(target.permute(2, 0, 1)[None], size=size, mode="area")[0]
    textureless = textureless_weight(small_target.permute(1, 2, 0), *texture_scale(config))
    valid, depth_weight, normal_weight, normal_source = prior_weights(prior, textureless)
    trusted = torch.zeros_like(valid)
    for mask in (prior.measured, prior.planar):
        if mask is not None:
            trusted = trusted | mask
    if valid.sum() < 64:
        zero = small_depth.new_zeros(())
        return zero, zero

    # Alpha-weighted inverse depth, on every pixel. With the normalized expected depth (and
    # only opaque pixels compared), a floater in front of a wall can satisfy the prior by
    # turning transparent, and the black background shows through; dark smudges under the
    # ceiling appeared that way on vyas-room. Here a hole costs as much as a wrong depth.
    inverse = small_alpha / small_depth.clamp_min(1e-6)
    residual = (inverse - metric)[valid].abs() / metric[valid].median()
    weight = depth_weight[valid]
    scaled = torch.where(trusted[valid], weight * trusted_scale, weight)
    depth_loss = (scaled * residual).sum() / weight.sum().clamp_min(1e-12)

    k = intrinsics.clone()
    k[:2] *= size[1] / depth.shape[1]
    prior_normals = depth_normals(1 / normal_source.clamp_min(1e-6), k)
    weight = normal_weight * opaque
    scaled = (
        weight
        if prior.planar is None
        else torch.where(prior.planar, weight * trusted_scale, weight)
    )
    if config.normal_prior_target == "gaussian" and surface is None:
        # Disc normals only exist on steps with a surface pass.
        return depth_loss, depth_loss.new_zeros(())
    rendered = []
    if config.normal_prior_target != "gaussian":
        rendered.append(depth_normals(small_depth, k))
    if config.normal_prior_target != "depth" and surface is not None:
        from .surface import downsampled_normals

        rendered.append(downsampled_normals(surface, size))
    disagreement = sum(1 - (normals * prior_normals).sum(-1) for normals in rendered) / len(
        rendered
    )
    normal_loss = (scaled * disagreement).sum() / weight.sum().clamp_min(1.0)
    return depth_loss, normal_loss


@torch.no_grad()
def drop_mirror_depths(prior, camera_to_world, intrinsics, width: int, reflectors: dict):
    """`Priors.get`'s `Prior` without depths that lie behind a reflector plane.

    Stereo and monocular depth both see a reflection as a room behind the mirror (or under
    the floor). There the reflection layer explains the image, and the surface itself
    gets no depth target rather than a wrong one.
    """
    metric, measured, planar = prior.metric, prior.measured, prior.planar
    if metric is None:
        return prior
    height, columns = metric.shape
    k = intrinsics.clone()
    k[:2] *= columns / width
    ys, xs = torch.meshgrid(
        torch.arange(height, device=metric.device, dtype=torch.float32),
        torch.arange(columns, device=metric.device, dtype=torch.float32),
        indexing="ij",
    )
    z = 1 / metric.clamp_min(1e-9)
    local = torch.stack(((xs - k[0, 2]) / k[0, 0] * z, (ys - k[1, 2]) / k[1, 1] * z, z), -1)
    world = local @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
    from .reflect import seen_through_opaque

    eye = camera_to_world[:3, 3]
    behind = seen_through_opaque(world.reshape(-1, 3), eye, reflectors).reshape(metric.shape)
    behind &= metric > 0
    if not behind.any():
        return prior
    metric = torch.where(behind, 0.0, metric)
    measured = None if measured is None else measured & ~behind
    planar = None if planar is None else planar & ~behind
    confidence = None if prior.confidence is None else torch.where(behind, 0.0, prior.confidence)
    return prior._replace(metric=metric, measured=measured, planar=planar, confidence=confidence)


def needle_penalty(log_scales: torch.Tensor, max_ratio: float) -> torch.Tensor:
    """Mean excess of log(largest / second-largest axis) over log(``max_ratio``).

    A needle (one long axis) streaks across the image as soon as the view moves off the
    training path. Flat discs on walls (two long axes, one short) are not penalized: only
    the ratio of the two longest axes counts, unlike the max/min ratio of PhysGaussian.
    """
    top = log_scales.topk(2, dim=-1).values
    return (top[:, 0] - top[:, 1] - math.log(max_ratio)).clamp_min(0).mean()


def photometric_l1(rgb: torch.Tensor, target: torch.Tensor, saturation_level: float):
    """Mean absolute error; where the capture is clipped, only a darker render counts."""
    error = rgb - target
    clipped = target >= saturation_level
    return torch.where(clipped, (-error).clamp_min(0), error.abs()).mean()


def hide_flagged(rgb: torch.Tensor, target: torch.Tensor, hidden: torch.Tensor | None):
    """``rgb`` [H,W,3] with the capture's own colour on the pixels flagged in ``hidden``
    (a `spacegen.transients` mask at any size, or None): there the losses see no error and
    send no gradient, and the view's hard-view error leaves them out."""
    if hidden is None:
        return rgb
    size = rgb.shape[:2]
    hidden = F.interpolate(hidden[None, None].float(), size=size, mode="nearest")[0, 0] > 0
    return torch.where(hidden[..., None], target, rgb)


def split_indices(count: int, holdout_every: int) -> tuple[list[int], list[int]]:
    if holdout_every <= 0:
        return list(range(count)), []
    val = [i for i in range(count) if i % holdout_every == 0]
    return [i for i in range(count) if i % holdout_every], val


def scene_radius(cameras: list[Camera]) -> float:
    """1.1 × the 95th-percentile camera distance from the median camera centre.

    A percentile, not the maximum: one badly registered camera must not scale every
    learning rate and the MCMC noise.
    """
    centres = np.stack([c.centre for c in cameras])
    distance = np.linalg.norm(centres - np.median(centres, axis=0), axis=1)
    return max(1.1 * float(np.percentile(distance, 95)), 1e-3)


def scene_extent(cameras: list[Camera], points: np.ndarray) -> float:
    centres = np.stack([c.centre for c in cameras])
    distance = np.linalg.norm(points - np.median(centres, axis=0), axis=1) if len(points) else [0]
    return max(scene_radius(cameras), float(np.percentile(distance, 90)))


def initial_model(points: np.ndarray, colors: np.ndarray, config: SplatConfig, device):
    """Gaussians at SfM points; size = RMS distance to the 3 nearest neighbours."""
    from scipy.spatial import cKDTree

    distances, _ = cKDTree(points).query(points, k=4)
    spacing = np.sqrt((distances[:, 1:] ** 2).mean(1)).clip(1e-7)
    count = len(points)
    quats = np.zeros((count, 4), np.float32)
    quats[:, 0] = 1
    opacity = config.initial_opacity
    degree = config.sh_degree
    tensors = {
        "means": torch.from_numpy(points),
        "scales": torch.from_numpy(np.log(spacing * config.initial_scale).repeat(3).reshape(-1, 3)),
        "quats": torch.from_numpy(quats),
        "opacities": torch.full((count,), math.log(opacity / (1 - opacity))),
        "sh0": torch.from_numpy((colors - 0.5) / SH_C0)[:, None, :],
        "shn": torch.zeros((count, (degree + 1) ** 2 - 1, 3)),
    }
    return GaussianModel(tensors, degree).to(device)


def _level(config: SplatConfig, step: int) -> int:
    factor = 1
    for start, value in config.resolution_schedule:
        if step >= start:
            factor = value
    return factor


_LPIPS = {}


@torch.no_grad()
def lpips_vgg(a: torch.Tensor, b: torch.Tensor) -> float:
    """LPIPS (VGG) of [H,W,3] images in 0..1, as reported by 3DGS and Mip-NeRF 360."""
    if "vgg" not in _LPIPS:
        import lpips

        _LPIPS["vgg"] = lpips.LPIPS(net="vgg", verbose=False).eval()
    # The network follows the images: a CPU evaluation may come before a GPU one.
    network = _LPIPS["vgg"].to(a.device)
    x = a.permute(2, 0, 1)[None] * 2 - 1
    y = b.permute(2, 0, 1)[None] * 2 - 1
    return float(network(x, y))


@torch.no_grad()
def evaluate(
    model,
    cameras,
    images,
    indices,
    corrections,
    config,
    output: Path,
    name: str,
    train,
    exposure=None,
):
    """Per-view metrics at full training resolution, plus side-by-side previews.

    Held-out views get ``psnr`` (identity colour map: the video's average exposure),
    ``psnr_cc`` (an affine colour map fitted to the view itself) and, with ``exposure``
    (`neighbour_exposure`), ``psnr_nb``: the colour map blended from the training
    cameras near the view, as tours render it.
    """
    device = model.device
    directory = output / "evaluation" / name
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, index in enumerate(indices):
        target = images.get(index, 1, device)
        height, width = target.shape[:2]
        camera = cameras[index].resized(width, height)
        camera_to_world = torch.tensor(camera.camera_to_world, dtype=torch.float32, device=device)
        if train and config.pose_refinement:
            camera_to_world = corrections.camera_to_world(index, camera_to_world)
        k = torch.tensor(camera.intrinsics, dtype=torch.float32, device=device)
        rgb, _, alpha, _ = render(
            model, torch.linalg.inv(camera_to_world), k, width, height, mode=config.rasterize_mode
        )
        neighbours = None
        if exposure is not None and not train:
            from ..exposure import apply_residual

            residual = exposure.residual(camera.world_to_camera).to(device)
            neighbours = apply_residual(residual, rgb).clamp(0, 1)
        rgb = rgb.clamp(0, 1)
        if train and config.appearance:
            rgb = corrections.apply_colour(index, rgb).clamp(0, 1)
        corrected = fit_colour(rgb, target)
        row = {
            "name": camera.name,
            "psnr": psnr(rgb, target),
            "psnr_cc": psnr(corrected, target),
            "ssim": float(ssim(rgb, target)),
            "lpips": lpips_vgg(rgb, target),
            "coverage": float((alpha > 0.5).float().mean()),
        }
        if neighbours is not None:
            row["psnr_nb"] = psnr(neighbours, target)
        rows.append(row)
        if number % max(1, len(indices) // 12) == 0:
            import cv2

            preview = torch.cat((target, rgb), dim=1).mul(255).round().byte().cpu().numpy()
            scale = 960 / preview.shape[1]
            preview = cv2.resize(preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(directory / f"{number:04d}.jpg"), preview[..., ::-1])
    keys = [k for k in rows[0] if k != "name"] if rows else []
    report = {
        "views": len(rows),
        "gaussians": model.count,
        "mean": {k: float(np.mean([r[k] for r in rows])) for k in keys},
        "frames": rows,
    }
    write_json(directory / "metrics.json", report)
    return report


def neighbour_exposure(cameras, corrections, train_indices, camera_height):
    """`spacegen.exposure.CaptureExposure` of the training cameras' current colour maps
    (``camera_height`` in world units), or None without a height."""
    from ..exposure import CaptureExposure

    if camera_height is None or not train_indices:
        return None
    chosen = [cameras[i] for i in train_indices]
    centres = np.stack([c.centre for c in chosen])
    forwards = np.stack([c.camera_to_world[:3, 2] for c in chosen])
    maps = corrections.colour_parameter.detach()[list(train_indices)]
    return CaptureExposure(centres, forwards, maps, camera_height)


def _camera_height(cameras, points) -> float | None:
    """`scene_frame.estimate_frame`'s camera height, or None when it cannot be found."""
    from ..scene_frame import estimate_frame

    try:
        height = float(estimate_frame(cameras, points).camera_height)
    except (ValueError, IndexError, np.linalg.LinAlgError):
        return None
    return height if np.isfinite(height) and height > 0 else None


def train_splat(
    cameras: list[Camera],
    image_paths: list[Path],
    points: np.ndarray,
    colors: np.ndarray,
    output_dir,
    config: SplatConfig | None = None,
    *,
    depth_dir: Path | None = None,
    train_indices: list[int] | None = None,
    val_indices: list[int] | None = None,
    initial: GaussianModel | str | Path | None = None,
    reflectors: dict | None = None,
    device: str = "cuda:0",
    log=print,
) -> dict:
    """Train and return ``metrics.json``; a finished run in ``output_dir`` is reused."""
    from gsplat.strategy import MCMCStrategy

    config = config or SplatConfig()
    output = Path(output_dir).resolve()
    metrics_path = output / "metrics.json"
    if metrics_path.exists() and (output / "scene.ply").exists():
        return json.loads(metrics_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    if train_indices is None:
        train_indices, val_indices = split_indices(len(cameras), config.holdout_every)
    val_indices = val_indices or []
    levels = {_level(config, s) for s, _ in config.resolution_schedule} | {1}
    images = Images(
        image_paths, config.max_long_side, levels, indices=[*train_indices, *val_indices]
    )
    radius = scene_radius([cameras[i] for i in train_indices])
    extent = scene_extent([cameras[i] for i in train_indices], points)
    # The scale of `neighbour_exposure` for held-out ``psnr_nb``.
    camera_height = _camera_height([cameras[i] for i in train_indices], points)
    scale_unit = _scale_unit(config, camera_height, radius, log)
    if config.normal_prior_target not in ("depth", "gaussian", "both"):
        raise ValueError(f"normal_prior_target {config.normal_prior_target!r}")
    if isinstance(initial, (str, Path)):
        model = load_ply(initial, device)
    elif isinstance(initial, GaussianModel):
        model = initial.to(device)
    else:
        model = initial_model(points, colors, config, device)
    if model.sh_degree != config.sh_degree:
        raise ValueError("Initial model SH degree differs from the configuration")
    if reflectors is not None and model.reflectors is None:
        # Planes from `spacegen.reflectors` (fields as in `reflect.make_reflectors`).
        from .reflect import INITIAL_LOGIT, reflectors_from_dict

        model.reflectors = reflectors_from_dict(reflectors, device)
        model.params["reflect"] = torch.nn.Parameter(
            torch.full((model.count, len(reflectors["planes"])), INITIAL_LOGIT, device=device)
        )
        if config.carve_reflections and initial is None:
            from .carve import mirror_surface, start_mirror_f0

            if "f0" not in reflectors:
                start_mirror_f0(model.reflectors, config.mirror_f0)
            surface = mirror_surface(model.reflectors, model.sh_degree, config.mirror_seeds, device)
            if surface is not None:
                log(f"reflectors: {surface.count} mirror-surface Gaussians")
                model = GaussianModel.concatenate([model, surface])
    carver = None
    if config.carve_reflections and model.reflectors is not None:
        from .carve import Carver

        carver = Carver(model.reflectors, cameras, train_indices, device)
    corrections = Corrections(len(cameras), config.bilateral_grid or None).to(device)
    masks = None
    if depth_dir and config.transient_views > 0:
        from ..transients import TransientMasks

        masks = TransientMasks(depth_dir, image_paths)
    priors = (
        Priors(depth_dir, image_paths, config.planar_prior, masks, fusion_settings(config))
        if depth_dir and config.depth_prior_weight > 0
        else None
    )
    diagnostic_priors = priors
    if config.joint_diagnostics and depth_dir and diagnostic_priors is None:
        diagnostic_priors = Priors(
            depth_dir, image_paths, config.planar_prior, masks, fusion_settings(config)
        )
    prior_decay = config.depth_prior_weight_final / max(config.depth_prior_weight, 1e-12)

    rates = {
        "means": config.means_lr * radius,
        "scales": config.scales_lr,
        "quats": config.quats_lr,
        "opacities": config.opacities_lr,
        "sh0": config.sh0_lr,
        "shn": config.shn_lr,
    }
    if "reflect" in model.params:
        rates["reflect"] = config.reflect_lr
    optimizers = {k: torch.optim.Adam([model.params[k]], lr=rates[k], eps=1e-15) for k in rates}
    fresnel_optimizer = None
    if model.reflectors is not None:
        model.reflectors["f0"] = model.reflectors["f0"].detach().requires_grad_(True)
        fresnel_optimizer = torch.optim.Adam([model.reflectors["f0"]], lr=config.reflect_lr)
    pose_optimizer = torch.optim.Adam([corrections.pose], lr=config.pose_lr)
    colour_rate = config.bilateral_lr if corrections.grid is not None else config.appearance_lr
    colour_optimizer = torch.optim.Adam([corrections.colour_parameter], lr=colour_rate)
    gsplat_grid = corrections.grid is not None and config.bilateral_gsplat
    decay = (config.means_lr_final / config.means_lr) ** (1 / config.steps)
    strategy = RefinementStrategy(
        MCMCStrategy(
            cap_max=max(config.max_gaussians, model.count),
            noise_lr=config.noise_lr,
            refine_start_iter=config.refine_start,
            refine_stop_iter=config.refine_stop,
            refine_every=config.refine_every,
            min_opacity=config.min_opacity,
        ),
        relocation_enabled=not config.disable_refinement_relocation,
    )
    strategy.check_sanity(model.params, optimizers)
    state = strategy.initialize_state()
    train_tensor = torch.tensor(train_indices, device=device)

    metadata = {
        "trainer": "spacegen.splat.train",
        "config": asdict(config),
        "scene_radius": radius,
        "scene_extent": extent,
        "train": [cameras[i].name for i in train_indices],
        "val": [cameras[i].name for i in val_indices],
        "initial_gaussians": model.count,
        "reflectors": None if reflectors is None else reflectors,
    }
    write_json(output / "run.json", metadata)
    order: list[int] = []
    # Last photometric L1 of each training view; NaN until the view has been trained once.
    view_error = torch.full((len(cameras),), float("nan"), device=device)
    # A killed run restarts from its last checkpoint: after its last step (while saving
    # or evaluating), or mid-run when the checkpoint holds the optimizer state of this
    # same run (configuration, cameras and split).
    run_key = json.dumps(
        {"config": asdict(config), "train": list(train_indices), "val": list(val_indices)},
        sort_keys=True,
        default=str,
    )
    trainers = {**optimizers, "pose": pose_optimizer, "colour": colour_optimizer}
    if fresnel_optimizer is not None:
        trainers["fresnel"] = fresnel_optimizer
    first = config.steps if _load_finished(output, model, corrections, config.steps) else 0
    if not first:
        resumed = _load_mid_run(output, model, corrections, trainers, run_key)
        if resumed is not None:
            first = resumed["step"]
            view_error = resumed["view_error"].to(device)
            order = list(resumed["order"])
            rng.bit_generator.state = resumed["rng"]
            log(f"resumed from the checkpoint at step {first}")
    log_path = output / "training.jsonl"
    if not first:
        log_path.unlink(missing_ok=True)
    elif log_path.exists():
        rows = [r for r in log_path.read_text().splitlines() if json.loads(r)["step"] < first]
        log_path.write_text("".join(row + "\n" for row in rows))
    regions = wall_regions(config, image_paths) if config.joint_diagnostics else {}
    if config.joint_diagnostics:
        if config.wall_diagnostics_every <= 0:
            raise ValueError("wall_diagnostics_every must be positive")
        if (config.wall_roi_associations or config.wall_mask_dir) and not regions:
            raise ValueError("no wall ROI matches the training camera image paths")
        if config.wall_roi_associations:
            association = json.loads(Path(config.wall_roi_associations).read_text())
            annotated = {
                f["stem"]
                for f in association["frames"]
                if f.get("wall_roi_xyxy_normalized") is not None
            }
            missing = sorted(annotated - {p.stem for p in image_paths})
            if missing:
                log(f"wall diagnostics: annotated cameras absent from solution: {missing}")
        reset_diagnostic_logs(output, first)
    started = time.perf_counter()
    for step in range(first, config.steps):
        if not order:
            order = list(rng.permutation(train_indices))
        errors = view_error[train_tensor]
        if rng.random() < config.hard_view_share and not errors.isnan().any():
            index = int(train_tensor[torch.multinomial(errors.square(), 1)])
        else:
            index = int(order.pop())
        level = _level(config, step)
        degree = min(config.sh_degree, step // config.sh_interval)

        target = images.get(index, level, device)
        height, width = target.shape[:2]
        camera = cameras[index].resized(width, height)
        base = torch.tensor(camera.camera_to_world, dtype=torch.float32, device=device)
        refine_pose = config.pose_refinement and step >= config.pose_start_step
        camera_to_world = corrections.camera_to_world(index, base) if refine_pose else base
        k = torch.tensor(camera.intrinsics, dtype=torch.float32, device=device)
        world_to_camera = torch.linalg.inv(camera_to_world)
        rgb, depth, alpha, info = render(
            model,
            world_to_camera,
            k,
            width,
            height,
            sh_degree=degree,
            mode=config.rasterize_mode,
        )
        if config.random_background:
            rgb = rgb + (1 - alpha)[..., None] * torch.rand(3, device=device)
        if config.appearance:
            constant = gsplat_grid and step < grid_start(config)
            rgb = corrections.apply_colour(index, rgb, constant)
        if masks is not None:
            rgb = hide_flagged(rgb, target, masks.get(index, device))

        l1 = photometric_l1(rgb, target, config.saturation_level)
        view_error[index] = l1.detach()
        structure = ssim(rgb, target)
        loss = (1 - config.ssim_weight) * l1 + config.ssim_weight * (1 - structure)
        loss = loss + config.opacity_regularization * model.params["opacities"].sigmoid().mean()
        loss = loss + config.scale_regularization * (
            model.params["scales"].exp().mean() / scale_unit
        )
        if config.needle_weight > 0:
            loss = loss + config.needle_weight * needle_penalty(
                model.params["scales"], config.needle_ratio
            )
        prior = priors.get(index, device) if priors is not None else None
        terms, surface = surface_losses(
            model, config, step, world_to_camera, k, width, height, prior is not None
        )
        loss = loss + sum(terms.values())
        if prior is not None and model.reflectors is not None:
            prior = drop_mirror_depths(prior, camera_to_world.detach(), k, width, model.reflectors)
        if prior is not None:
            fade = prior_decay ** (step / config.steps)
            depth_loss, normal_loss = prior_losses(
                depth,
                alpha,
                target,
                k,
                prior,
                config,
                surface,
                1 / fade if config.constant_trusted_prior else 1.0,
            )
            loss = loss + fade * (
                config.depth_prior_weight * depth_loss + config.normal_prior_weight * normal_loss
            )
        if config.appearance:
            if gsplat_grid:
                variation = corrections.grid_variation(train_tensor)
                loss = loss + config.bilateral_tv_weight * variation
            else:
                penalty = corrections.colour_penalty(index, config.bilateral_tv_weight)
                loss = loss + config.appearance_regularization * penalty
        loss.backward()

        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if fresnel_optimizer is not None:
            fresnel_optimizer.step()
            fresnel_optimizer.zero_grad(set_to_none=True)
        if refine_pose:
            pose_optimizer.step()
        pose_optimizer.zero_grad(set_to_none=True)
        if config.appearance:
            if gsplat_grid:
                colour_optimizer.param_groups[0]["lr"] = bilateral_rate(config, step)
            colour_optimizer.step()
            corrections.centre(train_tensor)
        colour_optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            model.params["scales"].clamp_(max=math.log(config.max_scale_fraction * extent))
        screen_event = _prune_screen_size(model, config, info, step, width, height, prior)
        if screen_event is not None:
            screen_event.update(
                step=step,
                camera=camera.name,
                width=width,
                height=height,
                timing="after optimizer and scale clamp, before carving and MCMC",
                geometry_source=(
                    "radii and projected centers from the pre-optimizer training render"
                ),
                semantics=(
                    "opacity set below threshold; primitives not removed; no wall attribution"
                ),
            )
            with (output / "screen_size.jsonl").open("a") as stream:
                stream.write(json.dumps(screen_event, allow_nan=False) + "\n")
        if carver is not None and step >= config.refine_start and step % config.refine_every == 0:
            carver.kill(model, config.min_opacity, rng)
        refining = (
            config.refine_start < step < config.refine_stop and step % config.refine_every == 0
        )
        if config.joint_diagnostics and refining:
            refinement_before = model.count
            opacity_before = model.params["opacities"].detach().sigmoid()
            dead_before = int((opacity_before <= config.min_opacity).sum())
        strategy.step_post_backward(
            model.params,
            optimizers,
            state,
            step,
            info,
            lr=optimizers["means"].param_groups[0]["lr"] / radius**2,
        )
        for group in optimizers["means"].param_groups:
            group["lr"] *= decay

        if config.joint_diagnostics and refining:
            opacity_after = model.params["opacities"].detach().sigmoid()
            dead_after = int((opacity_after <= config.min_opacity).sum())
            refinement_row = {
                "step": step,
                "gaussians_before_strategy": refinement_before,
                "dead_before_strategy_at_min_opacity": dead_before,
                "relocated_by_mcmc": strategy.last["relocated"],
                "removed_by_mcmc": 0,
                "new_gaussians_by_mcmc": strategy.last["added"],
                "gaussians_after_strategy": model.count,
                "dead_after_strategy_at_min_opacity": dead_after,
                "opacity_sigmoid_mean_intrinsic": (
                    float(opacity_after.mean()) if torch.isfinite(opacity_after).all() else None
                ),
                "relocation_enabled": strategy.relocation_enabled,
                "index_semantics": "row indices are not stable across MCMC relocation",
            }
            with (output / "refinement.jsonl").open("a") as stream:
                stream.write(json.dumps(refinement_row, allow_nan=False) + "\n")

        if (
            config.joint_diagnostics
            and regions
            and (step % config.wall_diagnostics_every == 0 or step == config.steps - 1)
        ):
            record_wall_diagnostics(
                step,
                model,
                cameras,
                image_paths,
                diagnostic_priors,
                regions,
                corrections,
                set(train_indices),
                config,
                output,
            )

        if step % config.log_every == 0 or step == config.steps - 1:
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "psnr": psnr(rgb.detach().clamp(0, 1), target),
                "gaussians": model.count,
                "downscale": level,
                "elapsed_s": time.perf_counter() - started,
                "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                "means_lr": optimizers["means"].param_groups[0]["lr"],
                **{name: float(value.detach()) for name, value in terms.items()},
            }
            with log_path.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            log(
                f"step {step} loss {row['loss']:.4f} psnr {row['psnr']:.2f} n {model.count} "
                f"x{level} {row['elapsed_s']:.0f}s {row['gpu_peak_gib']:.1f}G"
            )
        if step and step % config.checkpoint_every == 0:
            training = {
                "key": run_key,
                "trainers": {name: o.state_dict() for name, o in trainers.items()},
                "view_error": view_error.cpu(),
                "order": [int(i) for i in order],
                "rng": rng.bit_generator.state,
            }
            _save(output, model, corrections, step + 1, training)
        if step and step % config.evaluate_every == 0 and val_indices:
            report = evaluate(
                model,
                cameras,
                images,
                val_indices,
                corrections,
                config,
                output,
                f"{step:06d}",
                False,
                neighbour_exposure(cameras, corrections, train_indices, camera_height),
            )
            log(f"held-out at {step}: {report['mean']}")

    if carver is not None:
        virtual = carver.virtual(model)
        if virtual.any():
            log(f"reflectors: removed {int(virtual.sum())} Gaussians behind mirrors/floor")
            model = model.subset(~virtual)
    _save(output, model, corrections, config.steps)
    save_ply(output / "scene.ply", model, metadata)
    if carver is not None:
        from .carve import bake_reflections

        # Standard viewers ignore the reflection layer: bake mirrors back for them.
        save_ply(output / "scene_viewer.ply", bake_reflections(model, carver.eyes[::4]))
    _write_cameras(output, cameras, corrections, config, set(train_indices))
    every = max(1, len(train_indices) // 40)
    train_report = evaluate(
        model, cameras, images, train_indices[::every], corrections, config, output, "train", True
    )
    exposure = neighbour_exposure(cameras, corrections, train_indices, camera_height)
    val_report = (
        evaluate(
            model, cameras, images, val_indices, corrections, config, output, "val", False, exposure
        )
        if val_indices
        else None
    )
    metrics = {
        "steps": config.steps,
        "gaussians": model.count,
        "train_seconds": time.perf_counter() - started,
        "train": train_report["mean"],
        "val": val_report["mean"] if val_report else None,
    }
    write_json(metrics_path, metrics)
    return metrics


def grid_start(config: SplatConfig) -> int:
    """First step at full resolution (0 when the schedule never reaches it): with
    ``bilateral_gsplat`` the grid is one affine map per image before it."""
    return next((start for start, factor in config.resolution_schedule if factor == 1), 0)


def bilateral_rate(config: SplatConfig, step: int) -> float:
    """Grid learning rate with ``bilateral_gsplat``: the affine rate while the grid is held
    constant, then gsplat's schedule from `grid_start`: linear warm-up from 1% over 1000
    steps, times an exponential decay to 1% at the last step."""
    start = grid_start(config)
    if step < start:
        return config.appearance_lr
    since = step - start
    warm_up = 0.01 + 0.99 * min(since / 1000, 1.0)
    return config.bilateral_lr * warm_up * 0.01 ** (since / max(config.steps - start, 1))


def _scale_unit(config: SplatConfig, camera_height, radius: float, log) -> float:
    """Length that ``scale_regularization`` divides the scales by (world units)."""
    if config.scale_regularization_unit == "world":
        return 1.0
    if config.scale_regularization_unit != "camera_height":
        raise ValueError(f"scale_regularization_unit {config.scale_regularization_unit!r}")
    if camera_height is None:
        log("no camera height: scale regularisation in scene radii instead")
        return radius
    return camera_height


def surface_losses(model, config: SplatConfig, step, world_to_camera, k, width, height, prior):
    """``(weighted terms, surface)`` of the surface model (`spacegen.splat.surface`) at
    ``step``: a dict of the active terms (already multiplied by their scheduled weights)
    and the surface pass, or None when this step has none. ``prior`` says whether the
    view has a depth prior, whose normal term may need the pass."""
    from .surface import (
        depth_normal_loss,
        depth_spread_loss,
        flatten_penalty,
        ramp,
        render_surface,
    )

    def weight(value, start):
        return value * ramp(step, config.steps, start, config.surface_ramp) if value > 0 else 0.0

    terms = {}
    flatten = weight(config.flatten_weight, config.flatten_start)
    if flatten > 0:
        terms["flatten"] = flatten * flatten_penalty(model.params["scales"])
    consistency = weight(config.depth_normal_weight, config.depth_normal_start)
    spread = weight(config.depth_spread_weight, config.depth_spread_start)
    wanted = consistency > 0 or spread > 0 or (prior and config.normal_prior_target != "depth")
    if not wanted or step % max(config.surface_every, 1):
        return terms, None
    surface = render_surface(model, world_to_camera, k, width, height, config.rasterize_mode)
    if consistency > 0:
        terms["depth_normal"] = consistency * depth_normal_loss(surface, k)
    if spread > 0:
        terms["depth_spread"] = spread * depth_spread_loss(surface)
    return terms, surface


@torch.no_grad()
def _prune_screen_size(model, config: SplatConfig, info, step, width, height, prior=None):
    """Hand Gaussians covering a large part of the image to MCMC relocation.

    A large splat whose centre lies on the depth prior's surface is kept: a door leaf a
    hand's width from the lens needs large splats (vyas-room lost its door this way).
    """
    refining = config.refine_start <= step < config.refine_stop and step % config.refine_every == 0
    if config.max_screen_fraction <= 0 or not refining:
        return
    radii = info["radii"]
    if radii.dim() == 3:
        radii = radii.max(dim=-1).values
    oversize = radii.max(dim=0).values > max(config.max_screen_fraction * max(width, height), 64)
    metric = None if prior is None else prior[1]
    if oversize.any() and metric is not None:
        candidates = oversize.nonzero()[:, 0]
        x, y = info["means2d"][0, candidates].unbind(-1)
        z = info["depths"][0, candidates]
        rows = (y * metric.shape[0] / height).long()
        columns = (x * metric.shape[1] / width).long()
        inside = (
            (rows >= 0) & (rows < metric.shape[0]) & (columns >= 0) & (columns < metric.shape[1])
        )
        found = metric[rows.clamp(0, metric.shape[0] - 1), columns.clamp(0, metric.shape[1] - 1)]
        on_surface = (
            inside
            & (found > 0)
            & (z > 0)
            & ((1 / z.clamp_min(1e-6) - found).abs() <= config.screen_keep_depth * found)
        )
        oversize[candidates[on_surface]] = False
    event = None
    if config.joint_diagnostics:
        opacity = model.params["opacities"].sigmoid()
        selected = int(oversize.sum())
        newly_dead = int((oversize & (opacity > config.min_opacity)).sum())
        already_dead = int((oversize & (opacity <= config.min_opacity)).sum())
        event = {
            "selected_for_opacity_reset": selected,
            "newly_below_min_opacity": newly_dead,
            "already_at_or_below_min_opacity": already_dead,
            "nonfinite_opacity_before": selected - newly_dead - already_dead,
            "min_opacity": config.min_opacity,
            "screen_radius_threshold_pixels": max(
                config.max_screen_fraction * max(width, height), 64
            ),
        }
    if oversize.any():
        dead = math.log(config.min_opacity / 2 / (1 - config.min_opacity / 2))
        model.params["opacities"][oversize] = dead
    return event


def _save(output: Path, model, corrections, step: int, training: dict | None = None) -> None:
    """``checkpoint.pt`` after ``step`` steps. Mid-run checkpoints add ``training`` (the
    optimizer states, view order and random state needed to continue); the final one
    leaves it out, which keeps it a third of the size."""
    payload = {
        "step": step,
        "sh_degree": model.sh_degree,
        "params": {k: v.detach().cpu() for k, v in model.params.items()},
        "corrections": {k: v.detach().cpu() for k, v in corrections.state_dict().items()},
        "f0": None if model.reflectors is None else model.reflectors["f0"].detach().cpu(),
        "training": training,
    }
    temporary = output / "checkpoint.pt.tmp"
    torch.save(payload, temporary)
    temporary.replace(output / "checkpoint.pt")


@torch.no_grad()
def _load_finished(output: Path, model, corrections, steps: int) -> bool:
    """Load ``checkpoint.pt`` into the model if it holds the last step of this run."""
    path = output / "checkpoint.pt"
    if not path.exists():
        return False
    state = torch.load(path, map_location=model.device, weights_only=True)
    if state["step"] < steps or set(state["params"]) != set(model.params):
        return False
    for key, value in state["params"].items():
        model.params[key] = torch.nn.Parameter(value.to(model.device))
    corrections.load_state_dict(state["corrections"])
    if state.get("f0") is not None and model.reflectors is not None:
        model.reflectors["f0"] = state["f0"].to(model.device)
    return True


@torch.no_grad()
def _load_mid_run(output: Path, model, corrections, trainers: dict, run_key: str) -> dict | None:
    """Load a mid-run ``checkpoint.pt`` of this same run into the model, corrections and
    optimizers (``trainers``, built on the current parameters); returns its training
    state with ``step``, or None when there is none to continue from."""
    path = output / "checkpoint.pt"
    if not path.exists():
        return None
    state = torch.load(path, map_location=model.device, weights_only=True)
    training = state.get("training")
    if (
        training is None
        or training["key"] != run_key
        or set(state["params"]) != set(model.params)
        or set(training["trainers"]) != set(trainers)
    ):
        return None

    for key, value in state["params"].items():
        model.params[key] = torch.nn.Parameter(value.to(model.device))
        trainers[key].param_groups[0]["params"] = [model.params[key]]
    corrections.load_state_dict(state["corrections"])
    if "fresnel" in trainers:
        model.reflectors["f0"] = state["f0"].to(model.device).requires_grad_(True)
        trainers["fresnel"].param_groups[0]["params"] = [model.reflectors["f0"]]
    trainers["pose"].param_groups[0]["params"] = [corrections.pose]
    trainers["colour"].param_groups[0]["params"] = [corrections.colour_parameter]
    for name, trainer in trainers.items():
        trainer.load_state_dict(training["trainers"][name])
    return {**training, "step": int(state["step"])}


@torch.no_grad()
def _write_cameras(output: Path, cameras, corrections, config, train: set[int]) -> None:
    entries = []
    for index, camera in enumerate(cameras):
        camera_to_world = torch.tensor(
            camera.camera_to_world, dtype=torch.float32, device=corrections.pose.device
        )
        if config.pose_refinement and index in train:
            camera_to_world = corrections.camera_to_world(index, camera_to_world)
        entry = camera.moved(np.linalg.inv(camera_to_world.double().cpu().numpy())).to_dict()
        entry["split"] = "train" if index in train else "val"
        entries.append(entry)
    write_json(
        output / "cameras.json", {"camera_convention": "opencv_world_to_camera", "cameras": entries}
    )


def load_cameras(path) -> tuple[list[Camera], list[str]]:
    listing = json.loads(Path(path).read_text())["cameras"]
    return [Camera.from_dict(c) for c in listing], [c.get("split", "train") for c in listing]
