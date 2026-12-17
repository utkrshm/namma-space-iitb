"""Depth stage orchestration; intermediate maps and provenance remain inspectable."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm

from ..models.registry import get_model_paths
from .fusion import apply_fit, fit_inverse_depth, fuse_depth
from .geometry import choose_sources, model_camera, observed_points


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def release_memory():
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compute_depth(solution, folder, config, logger):
    from .inference import Monocular, MultiView, Reflective, configure_torch, read_rgb

    cfg, assets = config.get("depth", {}), config.get("models", {})
    registry = get_model_paths()
    device = config.get("runtime", {}).get("device", "cuda")
    configure_torch(device)
    paths = {
        "da2_weights": Path(assets.get("da2_weights") or registry.weights("da2")),
        "mvsa_repo": Path(assets.get("mvsa_repo") or registry.code("mvsanywhere")),
        "mvsa_weights": Path(assets.get("mvsa_weights") or registry.weights("mvsanywhere")),
        "silica_weights": Path(
            assets.get("silica_weights") or assets.get("silica_model") or registry.weights("silica")
        ),
    }
    for name, path in paths.items():
        if not path.is_dir():
            raise FileNotFoundError(
                f"{name} assets absent: {path}; run setup or configure [models].{name}"
            )
    unit = float(cfg.get("metres_per_unit", 1.0))
    long_side = int(cfg.get("max_long_side", 640))
    if not np.isfinite(unit) or unit <= 0 or long_side < 32:
        raise ValueError("positive metres_per_unit and max_long_side >= 32 required")
    if not solution.cameras or len(solution.cameras) != len(solution.image_paths):
        raise ValueError("depth requires registered cameras and matching undistorted images")
    stems = [p.stem for p in solution.image_paths]
    if len(set(stems)) != len(stems):
        raise ValueError("duplicate depth image stems")
    folder = Path(folder)
    # Remove the completion marker before recomputation. Never resume stale maps
    # across changed cameras, source selection, model weights, or settings.
    (folder / "manifest.json").unlink(missing_ok=True)
    for name in ("mono", "mvsa", "silica", "selected"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    shapes = []
    for path, camera in zip(solution.image_paths, solution.cameras, strict=True):
        rgb = read_rgb(path)
        if rgb.shape[:2] != (camera.height, camera.width):
            raise ValueError(f"undistorted image/camera dimensions disagree: {path}")
        scale = min(1.0, long_side / max(rgb.shape[:2]))
        shapes.append(tuple(max(32, round(n * scale / 32) * 32) for n in rgb.shape[:2]))
    logger.info("Inferring DA2, Niantic MVSAnywhere and SILICA for %d cameras", len(stems))

    model = Monocular(paths["da2_weights"], device)
    for i in tqdm(range(len(stems)), desc="DA2 raw inverse depth"):
        prediction = model(read_rgb(solution.image_paths[i]), shapes[i])
        save_npz(folder / "mono" / f"{stems[i]}.npz", inverse_depth=prediction)
    del model
    release_memory()

    plan = choose_sources(
        solution,
        int(cfg.get("sources", 7)),
        float(cfg.get("min_angle_deg", 1)),
        float(cfg.get("max_angle_deg", 45)),
    )
    cameras = [model_camera(c, unit) for c in solution.cameras]
    model = MultiView(paths["mvsa_repo"], paths["mvsa_weights"], device)
    for i in tqdm(range(len(stems)), desc="MVSAnywhere posed multi-view depth"):
        sources = plan[i]
        if len(sources) < 2:
            # Explicit geometric unavailability, NOT a missing-model fallback.
            raw = np.full(shapes[i], np.nan, np.float32)
        else:
            indices = [i, *sources]
            raw = model(
                [read_rgb(solution.image_paths[j]) for j in indices],
                [cameras[j][0] for j in indices],
                [cameras[j][1] for j in indices],
                shapes[i],
                unit,
            )
        save_npz(folder / "mvsa" / f"{stems[i]}.npz", depth=raw)
    del model
    release_memory()

    model = Reflective(
        paths["silica_weights"],
        device,
        resolution=int(cfg.get("silica_resolution", 768)),
        threshold=float(cfg.get("silica_threshold", 0.5)),
        seed=int(cfg.get("seed", 42)),
    )
    for i in tqdm(range(len(stems)), desc="SILICA masks and disparity"):
        disparity, mask = model(read_rgb(solution.image_paths[i]))
        disparity = cv2.resize(disparity, shapes[i][::-1], interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize(
            mask.astype(np.uint8), shapes[i][::-1], interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        save_npz(folder / "silica" / f"{stems[i]}.npz", disparity=disparity, reflective_mask=mask)
    del model
    release_memory()

    return fuse_cached_depth(solution, folder, config, logger, shapes, plan, paths)


def fuse_cached_depth(solution, folder, config, logger, shapes, plan, paths):
    """Fuse already inferred maps; caller must validate their provenance first."""
    folder = Path(folder)
    cfg = config.get("depth", {})
    unit = float(cfg.get("metres_per_unit", 1.0))
    stems = [p.stem for p in solution.image_paths]
    (folder / "selected").mkdir(parents=True, exist_ok=True)
    per_camera = [[] for _ in stems]
    for point, views in enumerate(solution.point_views):
        for view in views:
            per_camera[int(view)].append(point)
    records = []
    for i in tqdm(range(len(stems)), desc="SfM alignment and conservative depth fusion"):
        stem = stems[i]
        with np.load(folder / "mono" / f"{stem}.npz") as data:
            prediction = data["inverse_depth"]
        with np.load(folder / "mvsa" / f"{stem}.npz") as data:
            raw = data["depth"]
        with np.load(folder / "silica" / f"{stem}.npz") as data:
            disparity, mask = data["disparity"], data["reflective_mask"]
        pixels, z = observed_points(solution.cameras[i], solution.points[per_camera[i]], shapes[i])
        outside = ~mask[pixels[:, 1], pixels[:, 0]]
        pixels, z = pixels[outside], z[outside]
        try:
            mono_fit = fit_inverse_depth(
                prediction[pixels[:, 1], pixels[:, 0]], 1 / z, int(cfg.get("min_support", 32))
            )
            mono = apply_fit(prediction, mono_fit)
        except ValueError as exc:
            mono_fit = {"failure": str(exc)}
            mono = np.full(shapes[i], np.nan, np.float32)
            logger.warning("%s: DA2 SfM alignment unavailable: %s", stem, exc)
        selected, silica_fit = fuse_depth(
            raw,
            mono,
            disparity,
            mask,
            min_support=int(cfg.get("min_support", 32)),
            radius=int(cfg.get("reflective_fill_radius", 16)),
        )
        if not np.isfinite(selected["depth"]).any():
            logger.warning("%s: no valid depth; retaining unsupported view", stem)
        save_npz(folder / "selected" / f"{stem}.npz", **selected)
        records.append(
            {
                "stem": stem,
                "image": str(solution.image_paths[i]),
                "image_sha256": sha256(solution.image_paths[i]),
                "shape": list(shapes[i]),
                "sources": [stems[j] for j in plan[i]],
                "source_missing": len(plan[i]) < 2,
                "mono_fit": mono_fit,
                "silica_fit": silica_fit,
                "valid": int(np.isfinite(selected["depth"]).sum()),
                "unsupported_reason": (
                    "no valid stereo or aligned monocular/reflective support"
                    if not np.isfinite(selected["depth"]).any()
                    else None
                ),
                "counts": {str(code): int((selected["source"] == code).sum()) for code in range(5)},
                "selected_sha256": sha256(folder / "selected" / f"{stem}.npz"),
            }
        )
    provenance = {}
    for name, path in paths.items():
        entry = {"path": str(path.resolve())}
        if name.endswith("repo") and (path / ".git").exists():
            import subprocess

            entry["commit"] = subprocess.check_output(
                ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
            ).strip()
        if name.endswith("weights"):
            entry["files"] = {
                str(p.relative_to(path)): sha256(p)
                for p in sorted(path.rglob("*"))
                if p.is_file() and p.suffix in {".ckpt", ".safetensors", ".bin", ".json"}
            }
        provenance[name] = entry
    manifest = {
        "backend": {
            "mono": "Depth Anything V2",
            "stereo": "Niantic MVSAnywhere",
            "reflective": "SILICA",
        },
        "depth_units": "SfM units",
        "depth_axis": "OpenCV camera Z",
        "invalid": "NaN",
        "metres_per_unit": unit,
        "scale_source": "configured"
        if "metres_per_unit" in cfg
        else "unit gauge assumed, not metric calibration",
        "no_planes": True,
        "rgb": "original undistorted RGB, no painting or replacement",
        "selection": (
            "raw MVSA outside SILICA; invalid exterior uses SfM-aligned DA2; "
            "masked SILICA aligned only to exterior raw MVSA; "
            "supported local interpolation or invalid inside masks"
        ),
        "confidence": "heuristic validity/source score, not calibrated probability",
        "source_codes": {
            "0": "invalid",
            "1": "raw MVSA",
            "2": "SfM-aligned DA2 fallback",
            "3": "aligned SILICA",
            "4": "supported local reflective interpolation",
        },
        "models": provenance,
        "config": cfg,
        "frames": records,
        "unsupported_views": sum(record["valid"] == 0 for record in records),
    }
    temporary = folder / "manifest.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temporary.replace(folder / "manifest.json")
    return manifest
