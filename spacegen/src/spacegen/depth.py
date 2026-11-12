"""Monocular depth for every undistorted image (Depth Anything V2 Small, Apache-2.0).

Photometric loss cannot place a surface without texture (blank walls, ceilings, glossy
floors): any depth renders the same colour. The network's *relative inverse depth* gives
those regions a shape. The prediction has an unknown scale and shift per image, so each
map is fitted to the SfM points its image observes (`align_depth_maps`). Training then
compares the render with *metric* inverse depth, and with the normals of that depth.
Images without a usable fit fall back to a Pearson correlation, which ignores scale and
shift (as in FSGS and DNGaussian).

Outputs:
- ``<out>/depth/<image stem>.npy``: float16 relative inverse depth on the image grid
  divided by ``downscale``;
- ``<out>/depth/alignment.json``: per image stem, ``a`` and ``b`` with inverse depth in
  SfM units = a · mono + b, the number of SfM points used and the median relative error.
  Files written since the tilt fit also hold, per image, ``tilt``: ``{"a", "b", "c", "d",
  "error", "heldout_error"}`` with inverse depth = a · mono + b + c · u + d · v
  (`tilted_inverse_depth`), or ``null`` when that fit failed its checks, and
  ``heldout_error`` / ``nonpositive`` for the plain fit. Older files lack these keys and
  still load; ``a`` and ``b`` always keep their meaning;
- ``<out>/depth/metric/<image stem>.npy``: float16 metric depth in metres (Depth Anything
  V2 Metric Indoor) on the same grid, and ``metric/scale.json``: per image stem, ``scale``
  (SfM units per metre) and ``near`` (the inverse depth of its nearest SfM points, 98th
  percentile). See `near_inverse_depth`.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import DepthConfig
from .contracts import write_atomic, write_text_atomic


def read_rgb(path: Path, long_side: int | None = None, downscale: int = 1) -> np.ndarray:
    """uint8 RGB, area-resized to ``long_side`` and/or by an integer factor."""
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    scale = 1.0
    if long_side is not None and max(height, width) > long_side:
        scale = long_side / max(height, width)
    scale /= downscale
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return image


@torch.no_grad()
def compute_depth(
    image_paths: list[Path], output_dir, config: DepthConfig, device="cuda:0", model_name=None
):
    """Write one ``.npy`` per image (``model_name`` defaults to ``config.model``); existing
    files are kept."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    model_name = model_name or config.model
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    processor = model = None
    for path in image_paths:
        output = target / (Path(path).stem + ".npy")
        if output.exists():
            continue
        if model is None:
            processor = AutoImageProcessor.from_pretrained(model_name)
            model = AutoModelForDepthEstimation.from_pretrained(model_name).eval().to(device)
        rgb = read_rgb(path, downscale=config.downscale)
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        predicted = model(**inputs).predicted_depth[None]
        resized = torch.nn.functional.interpolate(
            predicted, size=rgb.shape[:2], mode="bilinear", align_corners=False
        )[0, 0]
        depth = resized.cpu().numpy().astype(np.float16)
        write_atomic(output, lambda stream, depth=depth: np.save(stream, depth))
    del model
    return target


_MODELS: dict[str, tuple] = {}


@torch.no_grad()
def predict_depth(rgb: np.ndarray, model_name: str, device="cuda:0") -> np.ndarray:
    """Relative inverse depth of one RGB image (used by the fill stage)."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    if model_name not in _MODELS:
        _MODELS[model_name] = (
            AutoImageProcessor.from_pretrained(model_name),
            AutoModelForDepthEstimation.from_pretrained(model_name).eval().to(device),
        )
    processor, model = _MODELS[model_name]
    inputs = processor(images=rgb, return_tensors="pt").to(device)
    predicted = model(**inputs).predicted_depth[None]
    return (
        torch.nn.functional.interpolate(
            predicted, size=rgb.shape[:2], mode="bilinear", align_corners=False
        )[0, 0]
        .cpu()
        .numpy()
    )


def fit_inverse_depth(mono: np.ndarray, inverse: np.ndarray, rounds: int = 2):
    """``a, b`` with inverse depth ≈ a · mono + b, and the median relative residual.

    Least squares, refitted ``rounds`` times on the best 80% of the points: monocular
    depth is wrong at object edges and on some materials, and those points must not tilt
    the fit.
    """
    a, b = np.polyfit(mono, inverse, 1)
    for _ in range(rounds):
        residual = np.abs(a * mono + b - inverse)
        keep = residual <= np.percentile(residual, 80)
        a, b = np.polyfit(mono[keep], inverse[keep], 1)
    error = np.abs(a * mono + b - inverse) / np.maximum(inverse, 1e-9)
    return float(a), float(b), float(np.median(error))


def pixel_tilt(pixel_x, pixel_y, width: int, height: int):
    """``(u, v)`` of integer pixel centres on a ``width`` × ``height`` grid, the tilt
    coordinates of `fit_tilted_inverse_depth`: x / width − 0.5 and y / height − 0.5, so
    they run from −0.5 to 0.5 across the image whatever its resolution."""
    return pixel_x / width - 0.5, pixel_y / height - 0.5


def fit_tilted_inverse_depth(mono, u, v, inverse, rounds: int = 2):
    """``(a, b, c, d)`` with inverse depth ≈ a · mono + b + c · u + d · v, and the median
    relative residual.

    A plane's inverse depth is linear in the pixel, so the two tilt terms keep planes
    planar while absorbing the network's tilt and field-of-view bias, which one scale and
    shift cannot (held-out error at SfM points fell by about a third on three captures).
    Robust as `fit_inverse_depth`: refitted ``rounds`` times on the best 80% of the points.
    Residuals are relative (weighted by depth), as the error is measured.
    """
    design = np.stack((mono, np.ones_like(mono), u, v), 1).astype(np.float64)
    weight = 1 / np.maximum(inverse, 1e-9)
    keep = np.ones(len(mono), bool)
    for _ in range(rounds + 1):
        coefficients, *_ = np.linalg.lstsq(
            design[keep] * weight[keep, None], inverse[keep] * weight[keep], rcond=None
        )
        residual = np.abs(design @ coefficients - inverse) * weight
        keep = residual <= np.percentile(residual, 80)
    return tuple(float(c) for c in coefficients), float(np.median(residual))


def tilted_inverse_depth(mono, entry: dict):
    """Fitted inverse depth (SfM units) of a monocular map [H,W] from an `alignment.json`
    entry: its ``tilt`` fit when present, else ``a · mono + b``. Works on numpy arrays and
    torch tensors."""
    tilt = entry.get("tilt")
    if not tilt:
        return entry["a"] * mono + entry["b"]
    height, width = mono.shape
    if isinstance(mono, torch.Tensor):
        ys = torch.arange(height, device=mono.device, dtype=mono.dtype)[:, None]
        xs = torch.arange(width, device=mono.device, dtype=mono.dtype)[None]
    else:
        ys = np.arange(height, dtype=np.float32)[:, None]
        xs = np.arange(width, dtype=np.float32)[None]
    u, v = pixel_tilt(xs, ys, width, height)
    return tilt["a"] * mono + tilt["b"] + tilt["c"] * u + tilt["d"] * v


def nonpositive_share(inverse) -> float:
    """Share of pixels whose fitted inverse depth is ≤ 0 (points at or behind infinity)."""
    return float((inverse <= 0).mean())


def _image_fits(mono, pixel, z, stem: str, max_error: float, max_nonpositive: float):
    """Plain and tilted fits of one image (see `align_depth_maps`)."""
    height, width = mono.shape
    sampled = mono[pixel[:, 1], pixel[:, 0]]
    u, v = pixel_tilt(pixel[:, 0].astype(np.float64), pixel[:, 1].astype(np.float64), width, height)
    inverse = 1 / z

    # Held-out error: fit on 80% of the points (fixed per image), score the other 20%.
    rng = np.random.default_rng(sum(map(ord, stem)))
    held = rng.random(len(z)) < 0.2
    fit_on = ~held
    a, b, error = fit_inverse_depth(sampled, inverse)
    entry = {"a": a, "b": b, "points": len(z), "error": error}
    entry["nonpositive"] = nonpositive_share(a * mono + b)
    if held.sum() >= 5 and fit_on.sum() >= 10:
        a_h, b_h, _ = fit_inverse_depth(sampled[fit_on], inverse[fit_on])
        predicted = 1 / np.maximum(a_h * sampled[held] + b_h, 1e-9)
        entry["heldout_error"] = float(np.median(np.abs(predicted - z[held]) / z[held]))

    coefficients, tilt_error = fit_tilted_inverse_depth(sampled, u, v, inverse)
    tilt = dict(zip("abcd", coefficients, strict=True))
    tilt["error"] = tilt_error
    if held.sum() >= 5 and fit_on.sum() >= 10:
        held_out, _ = fit_tilted_inverse_depth(
            sampled[fit_on], u[fit_on], v[fit_on], inverse[fit_on]
        )
        predicted = np.stack((sampled[held], np.ones(held.sum()), u[held], v[held]), 1) @ held_out
        tilt["heldout_error"] = float(
            np.median(np.abs(1 / np.maximum(predicted, 1e-9) - z[held]) / z[held])
        )
    tilt_share = nonpositive_share(tilted_inverse_depth(mono, {"tilt": tilt}))
    # A fit that puts pixels at or behind infinity has extrapolated out of its points'
    # range (m-block 00209–00214 had 13–65% such pixels); it is no target.
    usable = tilt["a"] > 0 and tilt_error <= max_error and tilt_share <= max_nonpositive
    entry["tilt"] = tilt if usable else None
    return entry


def observed_points(camera, points: np.ndarray, size: tuple[int, int]):
    """Pixels (x, y) and depths of world ``points`` that land inside an image of ``size`` (w, h)."""
    width, height = size
    local = points @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
    z = local[:, 2]
    k = camera.resized(width, height).intrinsics
    uv = local[:, :2] / np.maximum(z[:, None], 1e-9) * np.diag(k)[:2] + k[:2, 2]
    pixel = np.round(uv).astype(int)
    inside = (
        (z > 0)
        & (pixel[:, 0] >= 0)
        & (pixel[:, 0] < width)
        & (pixel[:, 1] >= 0)
        & (pixel[:, 1] < height)
    )
    return pixel[inside], z[inside]


def align_depth_maps(
    solution,
    depth_dir,
    min_points: int = 30,
    max_error: float = 0.15,
    max_nonpositive: float = 0.005,
) -> dict:
    """Fit each image's monocular inverse depth to the SfM points that image observes.

    Output: ``<depth_dir>/alignment.json``, ``{image stem: entry}`` (see the module
    docstring). Per image:
    - ``a``, ``b``: the plain fit, inverse depth (SfM units) = a · mono + b, as before;
    - ``tilt``: the fit with tilt terms (`fit_tilted_inverse_depth`), or None when its
      a ≤ 0, its error is above ``max_error`` or more than ``max_nonpositive`` of the
      image's pixels get inverse depth ≤ 0;
    - ``heldout_error`` (plain) and ``tilt.heldout_error``: median relative error at the
      20% of the SfM points left out of a second fit;
    - ``nonpositive``: the plain fit's share of pixels with inverse depth ≤ 0.

    Images with fewer than ``min_points`` points get no entry. So does an image when
    neither fit is usable (the plain fit as before: a ≤ 0 or error above ``max_error``;
    files written since the tilt fit also reject a plain fit with more than
    ``max_nonpositive`` non-positive pixels unless its tilt fit is usable). Training falls
    back to a scale-free comparison for those. An existing file is kept; one written
    before the tilt fit gets ``tilt`` added to its entries (``a`` and ``b`` unchanged, no
    entries added or removed), so a run's old prior stays reproducible.
    """
    target = Path(depth_dir) / "alignment.json"
    old = json.loads(target.read_text()) if target.exists() else None
    if old is not None and all("tilt" in e or e.get("source") for e in old.values()):
        return old
    per_camera: list[list[int]] = [[] for _ in solution.cameras]
    for point, views in enumerate(solution.point_views):
        for view in views:
            per_camera[view].append(point)

    fits = {} if old is None else dict(old)
    for index, path in enumerate(solution.image_paths):
        stem = path.stem
        if old is not None and (stem not in old or "tilt" in old[stem] or old[stem].get("source")):
            continue
        depth_path = Path(depth_dir) / (stem + ".npy")
        if not depth_path.exists() or len(per_camera[index]) < min_points:
            continue
        mono = np.load(depth_path).astype(np.float32)
        height, width = mono.shape
        pixel, z = observed_points(
            solution.cameras[index], solution.points[per_camera[index]], (width, height)
        )
        if len(z) < min_points:
            continue
        entry = _image_fits(mono, pixel, z, stem, max_error, max_nonpositive)
        if old is not None:
            # Upgrade: keep the old plain fit exactly, only add the new fields.
            fits[stem] = {**old[stem], **{k: v for k, v in entry.items() if k not in old[stem]}}
            continue
        plain = entry["a"] > 0 and entry["error"] <= max_error
        if plain and (entry["nonpositive"] <= max_nonpositive or entry["tilt"] is not None):
            fits[stem] = entry
    for entry in fits.values():
        # Entries the upgrade could not refit (too few points now) are marked as checked.
        if not entry.get("source"):
            entry.setdefault("tilt", None)
    write_text_atomic(target, json.dumps(fits, indent=1) + "\n")
    return fits


def depth_normals(depth: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Unit normals [H,W,3] (camera frame, facing the camera) of a z-depth map [H,W].

    Back-projects every pixel and crosses the central differences along x and y; border
    pixels repeat their neighbour.
    """
    height, width = depth.shape
    ys, xs = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=depth.dtype),
        torch.arange(width, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    points = torch.stack(
        (
            (xs - intrinsics[0, 2]) / intrinsics[0, 0] * depth,
            (ys - intrinsics[1, 2]) / intrinsics[1, 1] * depth,
            depth,
        ),
        dim=-1,
    )
    padded = torch.nn.functional.pad(points.permute(2, 0, 1)[None], (1, 1, 1, 1), mode="replicate")[
        0
    ]
    along_x = (padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2]).permute(1, 2, 0)
    along_y = (padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1]).permute(1, 2, 0)
    normals = torch.nn.functional.normalize(torch.cross(along_x, along_y, dim=-1), dim=-1)
    facing = (normals * points).sum(-1, keepdim=True) > 0
    return torch.where(facing, -normals, normals)


def pearson_loss(rendered_depth: torch.Tensor, prior: torch.Tensor, valid: torch.Tensor):
    """1 − correlation between rendered inverse depth and the prior over valid pixels."""
    if valid.sum() < 16:
        return rendered_depth.new_zeros(())
    inverse = 1 / rendered_depth.clamp_min(1e-6)
    x, y = inverse[valid], prior[valid]
    x, y = x - x.mean(), y - y.mean()
    correlation = (x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-8)
    return 1 - correlation


def align_metric_depth(solution, depth_dir, min_points: int = 30) -> dict:
    """Scale of each image's metric depth to SfM units, and where its SfM points end.

    Output: ``<depth_dir>/metric/scale.json``, ``{image stem: {"scale", "near"}}`` (see the
    module docstring). Images that observe too few SfM points (re-sliced extra frames) take
    the entry of the image whose camera centre is nearest. Existing entries are kept.
    """
    folder = Path(depth_dir) / "metric"
    target = folder / "scale.json"
    entries = json.loads(target.read_text()) if target.exists() else {}
    stems = [p.stem for p in solution.image_paths]
    if all(s in entries or not (folder / f"{s}.npy").exists() for s in stems):
        return entries

    per_camera: list[list[int]] = [[] for _ in solution.cameras]
    for point, views in enumerate(solution.point_views):
        for view in views:
            per_camera[view].append(point)
    missing = []
    for index, stem in enumerate(stems):
        path = folder / f"{stem}.npy"
        if stem in entries or not path.exists():
            continue
        metric = np.load(path).astype(np.float32)
        height, width = metric.shape
        pixel, z = observed_points(
            solution.cameras[index], solution.points[per_camera[index]], (width, height)
        )
        metres = metric[pixel[:, 1], pixel[:, 0]] if len(z) else np.zeros(0)
        usable = metres > 0
        if usable.sum() < min_points:
            missing.append(index)
            continue
        entries[stem] = {
            "scale": float(np.median(z[usable] / metres[usable])),
            "near": float(np.percentile(1 / z[usable], 98)),
        }

    known = [i for i, s in enumerate(stems) if s in entries]
    if known:
        centres = np.stack([solution.cameras[i].centre for i in known])
        for index in missing:
            gap = np.linalg.norm(centres - solution.cameras[index].centre, axis=1)
            entries[stems[index]] = dict(entries[stems[known[int(np.argmin(gap))]]])
    write_text_atomic(target, json.dumps(entries, indent=1) + "\n")
    return entries


def near_inverse_depth(inverse, metric, entry):
    """Fitted inverse depth (``a · mono + b``, SfM units) with near surfaces from metric depth.

    The affine fit is only constrained between an image's SfM points. A surface nearer than
    all of them, such as a door leaf passed on the way through a doorway, is extrapolated:
    on vyas-room 00038–00041 the fit put the same door at 5.3, 1.0, 1.0 and 1.7 units,
    while metric depth said 0.84, 0.67, 0.77 and 0.65 m. Where either depth is nearer than
    the image's nearest SfM points (``entry["near"]``), the metric depth × ``entry["scale"]``
    is used. Works on numpy arrays and torch tensors; ``metric`` in metres, 0 = none.
    """
    if metric is None or entry is None:
        return inverse
    metric_inverse = (metric > 0) / (entry["scale"] * metric + (metric <= 0))
    near = ((metric_inverse > entry["near"]) | (inverse > entry["near"])) & (metric > 0)
    return metric_inverse * near + inverse * ~near
