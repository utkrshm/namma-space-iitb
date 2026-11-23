"""One depth prior per image from monocular and stereo depth (`fused_prior`).

Every consumer of a per-image depth target (training's depth and normal priors, seed
points) should take it from here, so that they agree.

Why fuse:
- Fitted monocular depth (`spacegen.depth`) is smooth and has a shape on blank walls,
  but bends: 2–4% median error at SfM points, and neighbouring frames disagree by 2.3%.
- Stereo depth (own plane sweep `spacegen.mvs`, or MVSAnywhere in ``depth/mvsa``) is
  accurate (0.6% and 1.1–1.3% median error) but either sparse (own MVS: 13–25% of
  pixels, the textured ones) or noisy where the image is blank (MVSAnywhere's normals
  scatter 6–7° on blank walls, monocular 1.6°). Window stereo also fattens foregrounds at
  depth edges.

What `fuse` does, on the depth grid, in inverse depth (a plane's inverse depth is linear
in the pixel, so local affine maps keep walls flat):
1. *Guide*: the monocular map fitted globally, to the stereo depth when the image has
   enough of it (scale, shift and tilt, robust), else to the SfM points
   (`depth.tilted_inverse_depth`).
2. *Stereo pixels at depth edges are dropped*: within ``edge_ring`` pixels of a guide
   edge (relative gradient > ``edge_gradient``) or of a jump in the stereo map itself.
   The guide is rescaled to the stereo by their median ratio, and own-MVS stereo more
   than ``max_disagreement`` from it is dropped too (a cluster of mismatches on a blank
   wall otherwise bends the local fit into a dome).
3. *Sliding-window fit* (a masked guided filter, He et al. 2013, with Gaussian windows
   of standard deviation ``window_sigma``): in every window the guide is mapped onto the
   stereo inverse depth by an affine map (regularized towards identity), and each pixel
   averages the maps of the windows around it. The result has stereo's accuracy at low
   frequencies and the guide's smooth shape, without seams. Where a window has little
   stereo, the map falls back to identity (the global fit). Metric depth
   (``depth/metric``) is a weaker target where no stereo exists and a surface is nearer
   than the image's SfM points, which replaces the old hard swap
   (`depth.near_inverse_depth`) by a feathered one.
4. *Texture-gated detail*: where the image has texture and stereo was kept, the raw
   stereo value is trusted (weight 1 − ``textureless``); on blank pixels the smooth fit.

Contract
--------
Inputs (all on the monocular depth grid, ``depth/<stem>.npy``'s shape [H,W], integer
pixel centres as in `spacegen.contracts`): relative inverse depth ``depth/<stem>.npy``,
its fit in ``depth/alignment.json``, stereo z-depth in SfM units (``depth/mvs`` or
``depth/mvsa``, 0 = none), metric depth in metres (``depth/metric``) with
``metric/scale.json``, and optionally the RGB image (resized to the grid by area).

Output `FusedDepth`, all [H,W] on the same grid, camera frame of the image (OpenCV axes):
- ``depth``: float32 z-depth (not ray length) in SfM units; 0 = no target;
- ``confidence``: float32 in [0, 1], the weight a depth target deserves (1 where stereo
  supports it, 0.2 + 0.8 · textureless where only the global fit does, as the old
  monocular weight; 0 on depth edges without stereo and where ``depth`` is 0);
- ``normals_source_depth``: float32 z-depth of the smooth fit (step 3) alone, the one
  seam-free map normals are to be taken from;
- ``source_map``: uint8 per pixel, `SOURCE_NAMES` (diagnostics);
- ``stereo_mask``: bool, the stereo pixels kept after the edge test (seed candidates);
- ``stereo``: name of the stereo source used, or None.

Without stereo the result is the fitted monocular depth (with the feathered metric near
part); without a monocular fit but with stereo, the guide is fitted to the stereo alone;
with neither, `fused_prior` returns None.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .depth import fit_tilted_inverse_depth, pixel_tilt, read_rgb, tilted_inverse_depth

# Stereo sources: setting value → folder under ``depth/``.
STEREO_FOLDERS = {"mvs": "mvs", "mvsanywhere": "mvsa"}
STEREO_SOURCES = ("auto", "mvs", "mvsanywhere", "none")

# ``source_map`` codes.
NONE, GLOBAL_FIT, STEREO_FIT, STEREO_DETAIL, METRIC_NEAR = range(5)
SOURCE_NAMES = {
    NONE: "no target",
    GLOBAL_FIT: "globally fitted monocular depth",
    STEREO_FIT: "monocular shape fitted to stereo in a sliding window",
    STEREO_DETAIL: "raw stereo (textured pixel)",
    METRIC_NEAR: "monocular shape fitted to metric depth (near surface)",
}


@dataclass(frozen=True)
class FusionSettings:
    """Parameters of `fuse`. Lengths are in depth-grid pixels; depths are relative."""

    # ``auto``: MVSAnywhere (``depth/mvsa``) where it has the image, else own MVS.
    stereo: str = "auto"
    # Sliding window of the local fit (Gaussian, standard deviation in depth-grid pixels;
    # 15 is about 1/30 of the long side at the default depth downscale), and its
    # regularization towards the global fit (a variance in relative inverse depth: guide
    # variation below about sqrt(regularization) inside a window is treated as noise).
    window_sigma: float = 15.0
    regularization: float = 1e-3
    # Share of a window that must hold stereo before its local fit counts half.
    half_support: float = 0.02
    # Depth edges: relative inverse-depth gradient of the guide, and a 3×3 jump in the
    # stereo depth; stereo within edge_ring pixels of either is dropped.
    edge_gradient: float = 0.05
    stereo_jump: float = 0.10
    edge_ring: int = 2
    # Without an SfM fit, the guide is fitted to the stereo depth when the image has at
    # least this share of it. With ``guide_from_stereo``, also when it has an SfM fit (on
    # vyas-room, own MVS: worse, 2.3% against 1.4% blank-wall disagreement between
    # frames, as stereo clusters on a few textured objects and the tilt extrapolates).
    min_stereo_share: float = 0.02
    guide_from_stereo: bool = False
    # As training's textureless weight: exp(−(grey gradient / texture_gradient)²).
    texture_gradient: float = 0.05
    # Own window stereo differing from the (globally rescaled) guide by more than this is
    # dropped. Not MVSAnywhere: it is dense and accurate where the guide is wrong, and
    # the check raised its p90 errors (m-block, held-out SfM points: 5.6% → 11.1%).
    max_disagreement: float = 0.10
    # Weight of metric depth as a target (only where no stereo exists, near surfaces).
    metric_weight: float = 0.3

    def __post_init__(self):
        if self.stereo not in STEREO_SOURCES:
            raise ValueError(f"stereo must be one of {STEREO_SOURCES}, not {self.stereo!r}")


@dataclass
class FusedDepth:
    depth: np.ndarray
    confidence: np.ndarray
    normals_source_depth: np.ndarray
    source_map: np.ndarray
    stereo_mask: np.ndarray
    stereo: str | None


@dataclass
class SplatDepth:
    """WP3 camera-Z depth in SfM units on the native integer-centre grid.

    Camera axes are x-right, y-down, z-forward. Zero denotes invalid depth.
    """

    depth: np.ndarray
    confidence: np.ndarray
    stereo_mask: np.ndarray
    fallback_mask: np.ndarray
    fallback_activated: bool

    def report(self) -> dict:
        return {
            "fallback_activated": self.fallback_activated,
            "raw_pixels": int(self.stereo_mask.sum()),
            "filled_pixels": int(self.fallback_mask.sum()),
            "unresolved_pixels": int((self.depth == 0).sum()),
        }


def independent_splat_depth(raw, guide, blank, sigma=12.0, min_support=0.01):
    """Independent experiment's stereo-first inverse-depth local fit, on one grid."""
    valid = np.isfinite(raw) & (raw > 0)
    gvalid = np.isfinite(guide) & (guide > 0)
    measured = np.where(valid, raw, 0).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    count = cv2.boxFilter(valid.astype(np.float32), -1, (3, 3), normalize=False)
    nearest = cv2.erode(np.where(valid, measured, 1e30).astype(np.float32), kernel)
    farthest = cv2.dilate(measured, kernel)
    trusted = valid & (count >= 3) & (farthest <= 1.12 * nearest)
    reliable = trusted & gvalid
    scale = float(np.median(guide[gvalid])) if gvalid.any() else 1.0
    x = np.where(gvalid, guide / max(scale, 1e-12), 0).astype(np.float32)
    y = np.where(valid, 1 / np.maximum(measured * scale, 1e-12), 0).astype(np.float32)
    weight = reliable.astype(np.float32) * (0.25 + 0.75 * (1 - blank))

    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)

    support = blur(weight)
    denominator = np.maximum(support, 1e-8)
    mx, my = blur(weight * x) / denominator, blur(weight * y) / denominator
    cov = blur(weight * x * y) / denominator - mx * my
    var = np.maximum(blur(weight * x * x) / denominator - mx * mx, 0)
    slope = np.clip((cov + 0.01) / (var + 0.01), 0.25, 4)
    local = slope * x + (my - slope * mx)
    blend = support / (support + min_support)
    local = np.maximum(np.nan_to_num(local, nan=0, posinf=0, neginf=0), 0)
    aligned = (1 - blend) * x + blend * local
    stereo_share = np.where(trusted, 1 - blank, 0).astype(np.float32)
    inverse = np.where(gvalid, (1 - stereo_share) * aligned + stereo_share * y, y * valid)
    good = np.isfinite(inverse) & (inverse > 0)
    depth = np.where(good, 1 / np.maximum(inverse * scale, 1e-12), 0).astype(np.float32)
    confidence = np.where(good, 0.2 + 0.8 * blend + (0.8 - 0.8 * blend) * stereo_share, 0)
    return depth, confidence.astype(np.float32)


def splat_depth_prior(depth_dir, stem: str, image=None, *, fit=None) -> SplatDepth | None:
    """Load raw MVSA; fill only its holes using SfM-fitted relative DA2, never metric.

    Raw and mono must already share the same grid; no resampling of depth is performed.
    Returns None only when neither file supplies a grid. Diagnostics are silent.
    """
    folder = Path(depth_dir)
    raw_path, mono_path = folder / "mvsa" / f"{stem}.npy", folder / f"{stem}.npy"
    raw = np.load(raw_path) if raw_path.exists() else None
    mono = _load(mono_path) if mono_path.exists() else None
    if raw is None and mono is None:
        return None
    if raw is not None and (raw.ndim != 2 or (mono is not None and raw.shape != mono.shape)):
        raise ValueError("MVSA and monocular depth must share a 2D depth grid")
    if mono is not None and mono.ndim != 2:
        raise ValueError("monocular depth must be a 2D depth grid")
    if raw is None:
        raw = np.zeros_like(mono)
    valid = np.isfinite(raw) & (raw > 0)
    depth = np.where(valid, raw, 0).astype(np.result_type(raw.dtype, np.float32))
    fallback = np.zeros(raw.shape, dtype=bool)
    confidence = valid.astype(np.float32)
    if not valid.all() and mono is not None:
        if fit is None:
            path = folder / "alignment.json"
            fit = json.loads(path.read_text()).get(stem) if path.exists() else None
        coefficients = (fit.get("tilt") or fit) if fit else {}
        required = "abcd" if fit and fit.get("tilt") else "ab"
        if (
            all(k in coefficients and np.isfinite(coefficients[k]) for k in required)
            and coefficients.get("a", 0) > 0
        ):
            guide = tilted_inverse_depth(mono, fit).astype(np.float32)
            guide[~np.isfinite(mono) | (mono <= 0)] = 0
            blank = np.ones(raw.shape, np.float32)
            if image is not None:
                rgb = read_rgb(Path(image)) if isinstance(image, (str, Path)) else np.asarray(image)
                if rgb.shape[:2] != raw.shape:
                    rgb = cv2.resize(rgb, raw.shape[::-1], interpolation=cv2.INTER_AREA)
                blank = textureless_map(rgb, 0.05)
            candidate, conf = independent_splat_depth(raw, guide, blank)
            fallback = (
                ~valid & np.isfinite(candidate) & (candidate > 0) & np.isfinite(guide) & (guide > 0)
            )
            depth[fallback] = candidate[fallback]
            confidence[fallback] = conf[fallback]
    return SplatDepth(depth, confidence, valid, fallback, bool((~valid).any()))


def textureless_map(rgb: np.ndarray, scale: float) -> np.ndarray:
    """exp(−(gradient magnitude / scale)²) of the grey image (uint8 or [0,1] RGB [H,W,3]),
    the gradient max-pooled over 3×3: the numpy twin of `splat.train.textureless_weight`."""
    grey = rgb.astype(np.float32).mean(-1)
    if rgb.dtype == np.uint8:
        grey /= 255
    padded = np.pad(grey, 1, mode="edge")
    along_x = (padded[1:-1, 2:] - padded[1:-1, :-2]) / 2
    along_y = (padded[2:, 1:-1] - padded[:-2, 1:-1]) / 2
    gradient = cv2.dilate(np.hypot(along_x, along_y), np.ones((3, 3), np.uint8))
    return np.exp(-((gradient / scale) ** 2)).astype(np.float32)


def stereo_file(depth_dir, stem: str, source: str) -> tuple[Path | None, str | None]:
    """``(path, source name)`` of an image's stereo depth for a `FusionSettings.stereo`
    value, or ``(None, None)``."""
    if source == "none":
        return None, None
    names = ["mvsanywhere", "mvs"] if source == "auto" else [source]
    for name in names:
        path = Path(depth_dir) / STEREO_FOLDERS[name] / f"{stem}.npy"
        if path.exists():
            return path, name
    return None, None


def _window(value: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-weighted local mean: a box window's hard rim makes the local fit change
    abruptly as single stereo pixels enter or leave it, which shows as ripples."""
    return cv2.GaussianBlur(value, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def _global_fit_to_stereo(mono, stereo_inverse, keep):
    """The monocular map fitted to the kept stereo pixels (scale, shift, tilt)."""
    height, width = mono.shape
    ys, xs = np.nonzero(keep)
    if len(ys) > 20_000:
        pick = np.random.default_rng(0).choice(len(ys), 20_000, replace=False)
        ys, xs = ys[pick], xs[pick]
    u, v = pixel_tilt(xs.astype(np.float64), ys.astype(np.float64), width, height)
    (a, b, c, d), _ = fit_tilted_inverse_depth(
        mono[ys, xs].astype(np.float64), u, v, stereo_inverse[ys, xs].astype(np.float64)
    )
    if a <= 0:
        return None
    return tilted_inverse_depth(mono, {"tilt": {"a": a, "b": b, "c": c, "d": d}})


def _edges(guide: np.ndarray, stereo: np.ndarray | None, settings: FusionSettings):
    gy, gx = np.gradient(guide)
    edge = np.hypot(gx, gy) / np.maximum(np.abs(guide), 1e-9) > settings.edge_gradient
    if stereo is not None:
        measured = stereo > 0
        nearest = cv2.erode(
            np.where(measured, stereo, 1e30).astype(np.float32), np.ones((3, 3), np.uint8)
        )
        farthest = cv2.dilate(
            np.where(measured, stereo, 0).astype(np.float32), np.ones((3, 3), np.uint8)
        )
        edge |= measured & (farthest > (1 + settings.stereo_jump) * nearest)
    size = 2 * settings.edge_ring + 1
    return cv2.dilate(edge.astype(np.uint8), np.ones((size, size), np.uint8)) > 0


def fuse(
    mono: np.ndarray,
    fitted: np.ndarray | None,
    stereo: np.ndarray | None,
    *,
    textureless: np.ndarray | None = None,
    metric_inverse: np.ndarray | None = None,
    near: float | None = None,
    settings: FusionSettings | None = None,
    stereo_name: str | None = None,
) -> FusedDepth | None:
    """Fuse one image's depths (see the module docstring); arrays on the depth grid.

    ``mono``: relative inverse depth; ``fitted``: its global fit in inverse depth (SfM
    units) or None; ``stereo``: z-depth (SfM units, 0 = none) or None; ``textureless``:
    `textureless_map` of the image or None (then every pixel counts as blank and no raw
    stereo detail is used); ``metric_inverse``: metric depth as inverse depth in SfM
    units (0 = none) and ``near``: the inverse depth of the image's nearest SfM points
    (`depth.align_metric_depth`), both optional.
    """
    settings = settings or FusionSettings()
    mono = mono.astype(np.float64)
    height, width = mono.shape
    if stereo is not None:
        if stereo.shape != mono.shape:
            raise ValueError(f"stereo depth {stereo.shape} is not on the depth grid {mono.shape}")
        stereo = np.where(np.isfinite(stereo) & (stereo > 0), stereo, 0).astype(np.float64)
        if not (stereo > 0).any():
            stereo, stereo_name = None, None
    blank = np.ones_like(mono) if textureless is None else textureless.astype(np.float64)

    # 1. Guide: fitted to the stereo when there is enough of it, else to the SfM points.
    stereo_inverse = None
    if stereo is not None:
        stereo_inverse = np.where(stereo > 0, 1 / np.maximum(stereo, 1e-12), 0)
    guide = None
    refit = settings.guide_from_stereo or fitted is None
    if refit and stereo is not None and (stereo > 0).mean() >= settings.min_stereo_share:
        first = fitted if fitted is not None else mono
        keep = (stereo > 0) & ~_edges(first, None, settings)
        if keep.sum() >= 200:
            guide = _global_fit_to_stereo(mono, stereo_inverse, keep)
    if guide is None:
        guide = fitted.astype(np.float64) if fitted is not None else None
    if guide is None:
        return None
    usable = guide > 0
    if not usable.any():
        return None
    scale = float(np.median(guide[usable]))
    guide_n = np.where(usable, guide, 0) / scale

    # 2. Stereo at depth edges is dropped. The guide is rescaled to the stereo by their
    # median ratio, and own stereo far from it (reflections, glass, mismatches) is
    # dropped: on a blank wall a small cluster of such pixels otherwise bends the local
    # fit into a dome (new_home).
    edge = _edges(guide, stereo, settings)
    kept = np.zeros_like(usable) if stereo is None else (stereo > 0) & ~edge & usable
    if kept.any():
        ratio = stereo_inverse[kept] / scale / guide_n[kept]
        median_ratio = float(np.median(ratio))
        guide_n = guide_n * median_ratio
        if stereo_name != "mvsanywhere":
            agree = np.zeros_like(kept)
            agree[kept] = np.abs(ratio / median_ratio - 1) <= settings.max_disagreement
            kept &= agree

    # 3. Sliding-window fit of the guide to stereo (weight 1) and, where no stereo exists
    # and the surface is nearer than the SfM points, to metric depth (weaker).
    weight = kept.astype(np.float64)
    target = np.zeros_like(mono)
    if stereo is not None:
        target = np.where(kept, stereo_inverse / scale, 0)
    metric_near = np.zeros_like(usable)
    if metric_inverse is not None and near is not None:
        metric_inverse = metric_inverse.astype(np.float64)
        metric_near = (metric_inverse > 0) & ((metric_inverse > near) | (guide > near))
        metric_near &= ~kept & ~edge & usable
        weight = np.where(metric_near, settings.metric_weight, weight)
        target = np.where(metric_near, metric_inverse / scale, target)

    sigma, epsilon = settings.window_sigma, settings.regularization
    amount = _window(weight, sigma)
    safe = np.maximum(amount, 1e-12)
    mean_guide = _window(weight * guide_n, sigma) / safe
    mean_target = _window(weight * target, sigma) / safe
    covariance = _window(weight * guide_n * target, sigma) / safe - mean_guide * mean_target
    variance = _window(weight * guide_n * guide_n, sigma) / safe - mean_guide**2
    slope = (covariance + epsilon) / (np.maximum(variance, 0) + epsilon)
    offset = mean_target - slope * mean_guide
    support = amount / (amount + settings.half_support)
    slope = support * slope + (1 - support)
    offset = support * offset
    smooth = _window(slope, sigma) * guide_n + _window(offset, sigma)
    valid = usable & (smooth > 0)

    # 4. Raw stereo detail where the image has texture.
    detail = np.where(kept, 1 - blank, 0)
    fused = smooth + detail * (target - smooth)
    valid &= fused > 0

    # Confidence: stereo support (stereo pixels only), else the old monocular weight.
    stereo_support = _window(kept.astype(np.float64), sigma)
    stereo_support = stereo_support / (stereo_support + settings.half_support)
    confidence = stereo_support + (1 - stereo_support) * (0.2 + 0.8 * blank)
    confidence = np.where(edge & ~kept, 0, confidence)
    confidence = np.where(valid, np.clip(confidence, 0, 1), 0)

    source = np.full((height, width), GLOBAL_FIT, np.uint8)
    source[stereo_support >= 0.5] = STEREO_FIT
    metric_support = _window(metric_near.astype(np.float64), sigma)
    source[(metric_support > 0.5) & (stereo_support < 0.5)] = METRIC_NEAR
    source[detail >= 0.5] = STEREO_DETAIL
    source[~valid] = NONE

    def z_depth(inverse):
        return np.where(valid, 1 / np.maximum(inverse * scale, 1e-12), 0).astype(np.float32)

    return FusedDepth(
        depth=z_depth(fused),
        confidence=confidence.astype(np.float32),
        normals_source_depth=z_depth(smooth),
        source_map=source,
        stereo_mask=kept & valid,
        stereo=stereo_name,
    )


def _load(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32)


def fused_prior(
    depth_dir,
    stem: str,
    image=None,
    *,
    fit: dict | None = None,
    scale_entry: dict | None = None,
    settings: FusionSettings | None = None,
) -> FusedDepth | None:
    """The fused depth prior of image ``stem`` from the files of ``depth_dir``.

    ``image``: the undistorted image (path or RGB array) for the texture gate, or None.
    ``fit`` / ``scale_entry``: the image's ``alignment.json`` / ``metric/scale.json``
    entries; read from ``depth_dir`` when None (pass ``{}`` to use none). Returns None
    when the image has no monocular depth, or neither a fit nor stereo depth.
    """
    settings = settings or FusionSettings()
    folder = Path(depth_dir)
    mono_path = folder / f"{stem}.npy"
    if not mono_path.exists():
        return None
    mono = _load(mono_path)
    height, width = mono.shape

    if fit is None:
        fits_path = folder / "alignment.json"
        fit = json.loads(fits_path.read_text()).get(stem) if fits_path.exists() else None
    if scale_entry is None:
        scales_path = folder / "metric" / "scale.json"
        scales = json.loads(scales_path.read_text()) if scales_path.exists() else {}
        scale_entry = scales.get(stem)
    fitted = tilted_inverse_depth(mono, fit) if fit else None

    path, name = stereo_file(folder, stem, settings.stereo)
    stereo = _load(path) if path is not None else None

    metric_inverse = near = None
    metric_path = folder / "metric" / f"{stem}.npy"
    if scale_entry and metric_path.exists():
        metres = _load(metric_path)
        metric_inverse = np.where(
            metres > 0, 1 / np.maximum(scale_entry["scale"] * metres, 1e-12), 0
        )
        near = scale_entry["near"]

    textureless = None
    if image is not None:
        rgb = read_rgb(Path(image)) if isinstance(image, (str, Path)) else np.asarray(image)
        if rgb.shape[:2] != (height, width):
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        textureless = textureless_map(rgb, settings.texture_gradient)

    return fuse(
        mono,
        fitted,
        stereo,
        textureless=textureless,
        metric_inverse=metric_inverse,
        near=near,
        settings=settings,
        stereo_name=name,
    )
