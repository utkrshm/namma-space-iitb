"""CUDA 3DGS training from SfM cameras, RGB frames and selected camera-Z depth priors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .model import SH_C0, GaussianModel, render, save_ply


def load_selected_prior(depth_root: Path, image_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Load only depth/selected/<stem>.npz; depth is camera-Z in SfM units."""
    path = Path(depth_root) / "selected" / f"{Path(image_path).stem}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        if "depth" not in data:
            raise ValueError(f"selected depth file has no depth array: {path}")
        depth = np.asarray(data["depth"], dtype=np.float32)
        confidence = (
            np.asarray(data["confidence"], dtype=np.float32)
            if "confidence" in data
            else np.isfinite(depth).astype(np.float32)
        )
    if depth.ndim != 2 or confidence.shape != depth.shape:
        raise ValueError(f"selected depth and confidence must be matching 2D arrays: {path}")
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence) & (confidence > 0)
    return np.where(valid, depth, 0), np.where(valid, confidence.clip(0, 1), 0)


def validate_training_priors(depth_root, image_paths):
    """Require every file, but allow explicitly unsupported views for RGB training."""
    supervised = 0
    for path in tqdm(image_paths, desc="Validate selected training priors", unit="view"):
        prior = load_selected_prior(depth_root, Path(path))
        if prior is None:
            raise ValueError(f"missing or empty selected depth prior file: {path}")
        supervised += bool((prior[1] > 0).any())
    if not supervised:
        raise ValueError("scene has no valid confident depth prior")
    return supervised, len(image_paths) - supervised


def _rgb(path: Path, width: int, height: int, device: torch.device) -> torch.Tensor:
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(image, copy=True)).to(device).float() / 255


def _initial_model(points, colors, count: int, degree: int, device) -> GaussianModel:
    """Seed unique SfM points; MCMC, not duplicate sampling, grows towards the cap.

    Initialization uses SfM points and three-neighbour spacing.
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, np.float32)
    colors = np.asarray(colors, np.float32)
    if len(points) == 0 or count < 1:
        raise ValueError("cannot initialize a splat without SfM points")
    if points.shape != colors.shape or points.shape[1:] != (3,):
        raise ValueError("SfM points and colors must have matching [N,3] shapes")
    if not np.isfinite(points).all() or not np.isfinite(colors).all():
        raise ValueError("SfM points and colors must be finite")
    if colors.max(initial=0) > 1:
        colors = colors / 255
    rng = np.random.default_rng(0)
    count = min(count, len(points))
    indices = rng.choice(len(points), count, replace=False)
    means = points[indices].copy()
    extent = max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-3)
    if count > 1:
        distances, _ = cKDTree(means).query(means, k=min(4, count))
        spacing = np.sqrt(np.square(distances[:, 1:]).mean(axis=1))
    else:
        spacing = np.full(count, extent * 0.01)
    scales = np.log(np.maximum(spacing, extent * 1e-5)).astype(np.float32)
    values = {
        "means": torch.tensor(means, device=device),
        "scales": torch.tensor(np.repeat(scales[:, None], 3, axis=1), device=device),
        "quats": torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(count, 1),
        "opacities": torch.full((count,), -2.0, device=device),
        "sh0": torch.tensor((colors[indices] - 0.5) / SH_C0, device=device)[:, None],
        "shn": torch.zeros((count, (degree + 1) ** 2 - 1, 3), device=device),
    }
    return GaussianModel(values, degree)


def validate_config(config: dict, steps: int | None = None) -> None:
    """Reject unsupported/invalid options before allocating GPU memory."""
    if float(config.get("normal_weight", 0)) != 0:
        raise ValueError("training.normal_weight must be 0; normal supervision is unsupported")
    if int(config.get("gaussian_count", 1_500_000)) < 1:
        raise ValueError("training.gaussian_count must be positive")
    if int(steps if steps is not None else config.get("steps", 30_000)) < 1:
        raise ValueError("training.steps must be positive")
    if not 0 <= int(config.get("sh_degree", 3)) <= 3:
        raise ValueError("training.sh_degree must be between 0 and 3")
    if float(config.get("resolution", 1)) <= 0 or int(config.get("refine_every", 100)) <= 0:
        raise ValueError("training.resolution and refine_every must be positive")
    if float(config.get("depth_weight", 0.06)) < 0:
        raise ValueError("training.depth_weight cannot be negative")


def depth_prior_loss(depth, alpha, reference, confidence):
    """Compare rendered expected camera-Z with selected SfM-unit depth.

    The renderer's depth output is already alpha-normalized. Compare inverse depths
    directly; applying alpha again incorrectly biases partially covered pixels.
    """
    size = reference.shape
    small_depth = F.interpolate(depth[None, None], size=size, mode="area")[0, 0]
    small_alpha = F.interpolate(alpha[None, None], size=size, mode="area")[0, 0]
    valid = (reference > 0) & torch.isfinite(reference) & (confidence > 0)
    if not valid.any():
        raise ValueError("selected prior has no valid confident depth")
    inverse_reference = reference[valid].reciprocal()
    supported = valid & torch.isfinite(small_depth) & (small_alpha > 1e-6)
    if not supported.any():
        raise ValueError("render has no supported pixels for selected depth prior")
    inverse_reference = reference[supported].reciprocal()
    inverse_rendered = small_depth[supported].clamp_min(1e-6).reciprocal()
    residual = (inverse_rendered - inverse_reference).abs() / inverse_reference.median()
    weight = confidence[supported]
    depth_loss = (residual * weight).sum() / weight.sum().clamp_min(1e-12)
    # A distinct coverage term discourages opacity from disappearing without
    # contaminating the expected-depth comparison with alpha a second time.
    coverage_loss = ((1 - small_alpha[valid]).abs() * confidence[valid]).sum() / confidence[
        valid
    ].sum().clamp_min(1e-12)
    return depth_loss + 0.1 * coverage_loss


def ssim(prediction, target):
    """11-pixel Gaussian-window SSIM."""
    x, y = prediction.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]
    window = min(11, x.shape[-1], x.shape[-2])
    axis = torch.arange(window, device=x.device, dtype=x.dtype) - (window - 1) / 2
    kernel = torch.exp(-axis.square() / (2 * 1.5**2))
    kernel /= kernel.sum()
    horizontal = kernel.view(1, 1, 1, window).expand(3, 1, 1, window)
    vertical = kernel.view(1, 1, window, 1).expand(3, 1, window, 1)

    def blur(image):
        return F.conv2d(F.conv2d(image, horizontal, groups=3), vertical, groups=3)

    mx, my = blur(x), blur(y)
    vx, vy = blur(x * x) - mx.square(), blur(y * y) - my.square()
    covariance = blur(x * y) - mx * my
    return (
        ((2 * mx * my + 0.01**2) * (2 * covariance + 0.03**2))
        / ((mx.square() + my.square() + 0.01**2) * (vx + vy + 0.03**2))
    ).mean()


def _make_strategy(config, cap, scene_scale, total_steps, fixed_count):
    """Fixed-count refinement never creates or invokes a gsplat strategy."""
    if fixed_count:
        return None

    from gsplat.strategy import MCMCStrategy

    class SelectedMCMCStrategy(MCMCStrategy):
        def _relocate_gs(self, params, optimizers, binoms):
            if not config.get("mcmc_relocation", False):
                return 0
            return super()._relocate_gs(params, optimizers, binoms)

    return SelectedMCMCStrategy(
        cap_max=cap,
        noise_lr=float(config.get("noise_lr", 5e5)) / scene_scale**2,
        refine_start_iter=int(config.get("refine_start", 500)),
        refine_stop_iter=int(config.get("refine_stop", total_steps * 0.8)),
        refine_every=int(config.get("refine_every", 100)),
        min_opacity=float(config.get("min_opacity", 0.005)),
    )


def _se3(delta):
    """4x4 rigid transform from a small 6-vector (rotation vector, translation).

    Second-order rotation series: corrections stay well under a few degrees, and this
    form has well-defined gradients at zero (unlike normalising the axis)."""
    w, translation = delta[:3], delta[3:]
    zero = torch.zeros((), device=delta.device)
    skew = torch.stack([zero, -w[2], w[1], w[2], zero, -w[0], -w[1], w[0], zero]).view(3, 3)
    rotation = torch.eye(3, device=delta.device) + skew + 0.5 * (skew @ skew)
    top = torch.cat([rotation, translation[:, None]], dim=1)
    bottom = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=delta.device)
    return torch.cat([top, bottom], dim=0)


def train_splat(
    cameras,
    image_paths,
    points,
    colors,
    output: Path,
    config: dict,
    depth_root: Path | None,
    *,
    initial: GaussianModel | None = None,
    steps: int | None = None,
    fixed_count: bool = False,
    logger=print,
) -> GaussianModel:
    """Optimize original RGB with gsplat and weighted inverse camera-Z supervision."""
    validate_config(config, steps)
    if not cameras or len(cameras) != len(image_paths):
        raise ValueError("need matching nonempty cameras and RGB paths")
    if fixed_count and initial is None:
        raise ValueError("fixed-count refinement requires an initial model")
    depth_weight = float(config.get("depth_weight", 0.06))
    supervised, rgb_only = 0, len(image_paths)
    if depth_weight > 0:
        if depth_root is None:
            raise ValueError("selected depth provider is required when depth_weight > 0")
        supervised, rgb_only = validate_training_priors(depth_root, image_paths)
    logger(f"training views: {supervised} depth-supervised, {rgb_only} RGB-only")
    if not torch.cuda.is_available():
        raise RuntimeError("3DGS training requires CUDA and gsplat's CUDA rasterizer")
    torch.manual_seed(int(config.get("seed", 0)))
    device = torch.device("cuda")
    output.mkdir(parents=True, exist_ok=True)
    total_steps = int(steps if steps is not None else config.get("steps", 30_000))
    degree = int(config.get("sh_degree", 3))
    model = (
        initial.to(device)
        if initial is not None
        else _initial_model(
            points, colors, int(config.get("gaussian_count", 1_500_000)), degree, device
        )
    )
    if model.degree != degree:
        raise ValueError("initial model SH degree does not match training.sh_degree")
    camera_indices = list(range(len(cameras)))
    camera_centres = np.stack([camera.centre for camera in cameras])
    scene_scale = max(
        float(
            np.percentile(
                np.linalg.norm(camera_centres - np.median(camera_centres, axis=0), axis=1), 95
            )
        ),
        1e-3,
    )
    if scene_scale <= 1e-3:
        scene_scale = max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-3)
    scene_extent = max(
        scene_scale,
        float(
            np.percentile(
                np.linalg.norm(np.asarray(points) - np.median(camera_centres, axis=0), axis=1), 90
            )
        ),
    )
    learning_rates = {
        "means": float(config.get("means_lr", 1.6e-4)) * scene_scale,
        "scales": float(config.get("scales_lr", 5e-3)),
        "quats": float(config.get("quats_lr", 1e-3)),
        "opacities": float(config.get("opacity_lr", 5e-2)),
        "sh0": float(config.get("sh_lr", 2.5e-3)),
        "shn": float(config.get("sh_lr", 2.5e-3)) / 20,
    }
    optimizers = {
        name: torch.optim.Adam([parameter], lr=learning_rates[name], eps=1e-15)
        for name, parameter in model.params.items()
    }
    cap = int(config.get("gaussian_count", 1_500_000))
    if model.count > cap:
        raise ValueError("initial Gaussian count exceeds training.gaussian_count")
    initial_count = model.count
    strategy = _make_strategy(config, cap, scene_scale, total_steps, fixed_count)
    if strategy is not None:
        strategy.check_sanity(model.params, optimizers)
        strategy_state = strategy.initialize_state()
    # Optional per-camera refinements (both off by default):
    # pose_opt: a small SE(3) correction left-multiplied onto each world-to-camera matrix,
    #   absorbing residual pose error (metres / radians in the camera frame).
    # appearance_opt: a per-image affine colour transform applied to the render only during
    #   training, absorbing phone auto-exposure/white-balance changes; the saved splat is neutral.
    pose_opt = bool(config.get("pose_opt", False))
    appearance_opt = bool(config.get("appearance_opt", False))
    pose_delta = torch.zeros(len(cameras), 6, device=device, requires_grad=True)
    colour_affine = torch.zeros(len(cameras), 12, device=device, requires_grad=True)
    extra_optimizers = []
    if pose_opt:
        extra_optimizers.append(
            (torch.optim.Adam([pose_delta], lr=float(config.get("pose_opt_lr", 5e-5))),
             int(config.get("pose_opt_start", 2000)))
        )
    if appearance_opt:
        extra_optimizers.append(
            (torch.optim.Adam([colour_affine], lr=float(config.get("appearance_lr", 1e-3))),
             int(config.get("appearance_start", 1000)))
        )
    rng = np.random.default_rng(int(config.get("seed", 0)))
    progress = tqdm(range(total_steps), desc="Gaussian training", unit="step")
    initial_loss = None
    for step in progress:
        index = int(rng.choice(camera_indices))
        camera = cameras[index]
        resolution = float(config.get("resolution", 960))
        factor = (
            resolution
            if resolution <= 1
            else min(1.0, resolution / max(camera.width, camera.height))
        )
        width, height = max(1, round(camera.width * factor)), max(1, round(camera.height * factor))
        rgb_target = _rgb(Path(image_paths[index]), width, height, device)
        small_camera = camera.resized(width, height)
        k = torch.tensor(small_camera.intrinsics, dtype=torch.float32, device=device)
        pose = torch.tensor(camera.world_to_camera, dtype=torch.float32, device=device)
        if pose_opt:
            pose = _se3(pose_delta[index]) @ pose
        rgb, rendered_depth, alpha, render_info = render(
            model,
            pose,
            k,
            width,
            height,
            near_plane=scene_scale * 0.001,
            sh_degree=min(degree, step // max(1, int(config.get("sh_interval", 1000)))),
        )
        if appearance_opt:
            affine = colour_affine[index]
            matrix = torch.eye(3, device=device) + affine[:9].view(3, 3)
            rgb = rgb @ matrix.T + affine[9:]
        loss = 0.8 * F.l1_loss(rgb, rgb_target) + 0.2 * (1 - ssim(rgb, rgb_target))
        if pose_opt:
            loss = loss + 1e-3 * pose_delta[index].square().sum()
        loss = loss + 0.01 * model.params["opacities"].sigmoid().mean()
        loss = loss + 0.01 * model.params["scales"].exp().mean() / scene_scale
        prior = (
            load_selected_prior(depth_root, Path(image_paths[index])) if depth_weight > 0 else None
        )
        if depth_weight > 0 and prior is None:
            raise ValueError(f"required selected prior disappeared: {image_paths[index]}")
        if prior is not None and depth_weight > 0 and (prior[1] > 0).any():
            depth_array, confidence_array = prior
            loss = loss + depth_weight * depth_prior_loss(
                rendered_depth,
                alpha,
                torch.from_numpy(depth_array).to(device),
                torch.from_numpy(confidence_array).to(device),
            )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite training loss at step {step}")
        if initial_loss is None:
            initial_loss = float(loss.detach())
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for optimizer, start in extra_optimizers:
            if step >= start:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            model.params["quats"].copy_(F.normalize(model.params["quats"], dim=-1))
            model.params["scales"].clamp_(max=float(np.log(scene_extent * 0.1)))
        # MCMC densification follows gsplat's own optimizer-state-aware parameter resizing.
        if strategy is not None:
            strategy.step_post_backward(
                model.params,
                optimizers,
                strategy_state,
                step,
                render_info,
                optimizers["means"].param_groups[0]["lr"],
            )
        if fixed_count and model.count != initial_count:
            raise RuntimeError("Gaussian count changed during fixed-count refinement")
        for name, optimizer in optimizers.items():
            if optimizer.param_groups[0]["params"][0] is not model.params[name]:
                raise RuntimeError("MCMC optimizer parameter handoff is inconsistent")
        # Exponential means learning-rate decay, matching the original trainer.
        optimizers["means"].param_groups[0]["lr"] = learning_rates["means"] * 0.01 ** (
            (step + 1) / total_steps
        )
        if step % 10 == 0:
            progress.set_postfix(loss=f"{loss.item():.4f}", gaussians=model.count)
    logger(f"training completed {total_steps} steps, {model.count} Gaussians (cap {cap})")
    save_ply(output / "scene.ply", model)
    camera_rows = []
    for index, camera in enumerate(cameras):
        camera_to_world = np.asarray(camera.camera_to_world, dtype=np.float64)
        if pose_opt:
            with torch.no_grad():
                delta = _se3(pose_delta[index]).double().cpu().numpy()
            camera_to_world = camera_to_world @ np.linalg.inv(delta)
        camera_rows.append(
            {
                "name": camera.name,
                "width": camera.width,
                "height": camera.height,
                "intrinsics": np.asarray(camera.intrinsics).tolist(),
                "camera_to_world": camera_to_world.tolist(),
            }
        )
    (output / "cameras.json").write_text(json.dumps(camera_rows, indent=2) + "\n")
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "gaussians": model.count,
                "steps": total_steps,
                "depth_prior": "selected depth files only"
                if depth_weight
                else "disabled explicitly",
                "depth_supervised_views": supervised,
                "rgb_only_views": rgb_only,
                "gaussian_cap": cap,
                "final_loss": float(loss.detach()),
                "initial_loss": initial_loss,
                "coordinate_units": "SfM units",
            },
            indent=2,
        )
        + "\n"
    )
    return model
