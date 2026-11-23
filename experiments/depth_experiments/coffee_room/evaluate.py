"""Evaluate camera-Z depth for the coffee-room capture, without test-set fitting.

Predictions: predictions/<arm>/frame_XXXXX.npy, positive finite camera-Z;
zero/nonfinite is invalid. Arrays must cover the same uncropped image as the
reference. Optional predictions/<arm>/manifest.json may declare units as
"m", "mm", or "arbitrary". Unknown units are never treated as metric.
Choose an explicit calibration policy; see --help for its required inputs.
Optional sidecars: ARM/confidence/frame_XXXXX.npy, ARM/normals/frame_XXXXX.npy
(camera XYZ, HxWx3), and ARM/intervention/frame_XXXXX.npy (boolean mask).
Sidecars must use the native prediction grid. Confidence is summarized, not
thresholded. Intervention masks must be produced by the method, not inferred.
Calibration JSON requires policy, provenance and train_frame_ids (stems):
  shared: also scale_m_per_unit and arm_scene_units_per_unit mapping every arm
  to its documented conversion into the shared scene coordinate units.
  independent_train: fit each arm against only the listed reference frames.
  absolute: use each arm's documented metric manifest units, without fitting.
Supplied provenance must describe how the scale was obtained without test labels.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def valid(depth):
    return np.isfinite(depth) & (depth > 0)


def resize_depth(depth, shape):
    """Pixel-center nearest-exact sampling; no interpolation across invalid values."""
    if depth.ndim != 2:
        raise ValueError(f"Expected 2D depth, got {depth.shape}")
    if depth.shape == shape:
        return depth.astype(np.float32, copy=False)
    if abs(depth.shape[1] * shape[0] / depth.shape[0] - shape[1]) > 1:
        raise ValueError(f"Depth aspect ratio differs: {depth.shape} vs {shape}")
    return cv2.resize(
        depth.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST_EXACT
    )


def read_reference(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype != np.uint16:
        raise ValueError(f"Expected uint16 single-channel reference: {path}")
    return image.astype(np.float32) / 1000.0


def read_prediction(path, shape):
    return resize_depth(np.load(path, allow_pickle=False), shape)


def fit_scale(prediction_dir, reference_dir, test_ids, max_per_tile=256, train_ids=None):
    """Median of per-image medians of spatially stratified reference/pred ratios.

    Equal quotas per occupied tile and equal image weight avoid pixel-rich frames
    dominating calibration. No held-out ID is ever read for this fit.
    """
    medians, used, skipped = [], [], []
    for path in sorted(prediction_dir.glob("frame_*.npy")):
        if path.stem in test_ids or (train_ids is not None and path.stem not in train_ids):
            continue
        ref_path = reference_dir / (path.stem + ".png")
        if not ref_path.exists():
            continue
        try:
            ref = read_reference(ref_path)
            pred = read_prediction(path, ref.shape)
            ratios = []
            for ys in np.array_split(np.arange(ref.shape[0]), 4):
                for xs in np.array_split(np.arange(ref.shape[1]), 4):
                    if not len(ys) or not len(xs):
                        continue
                    r, p = ref[np.ix_(ys, xs)], pred[np.ix_(ys, xs)]
                    mask = valid(r) & valid(p)
                    values = (r[mask] / p[mask]).astype(np.float64)
                    if values.size:
                        # Evenly distributed positions in the tile, deterministic.
                        idx = np.linspace(
                            0, values.size - 1, min(max_per_tile, values.size), dtype=int
                        )
                        ratios.extend(values[idx])
            if ratios:
                medians.append(float(np.median(ratios)))
                used.append(path.stem)
            else:
                skipped.append(path.stem)
        except (ValueError, OSError) as exc:
            skipped.append(f"{path.stem}: {exc}")
    return {
        "scale_m_per_unit": float(np.median(medians)) if medians else None,
        "source": "non-test reference; median of image medians, 4x4 spatial tiles",
        "train_frame_ids": used,
        "train_frame_median_scales": medians,
        "skipped": skipped,
        "max_samples_per_tile": max_per_tile,
    }


def metrics(pred, ref, mask):
    p, r = pred[mask].astype(np.float64), ref[mask].astype(np.float64)
    if not p.size:
        return {"count": 0}
    error = np.abs(p - r)
    relative = error / r
    ratio = np.maximum(p / r, r / p)
    return {
        "count": int(p.size),
        "mean_abs_rel": float(relative.mean()),
        "median_abs_rel": float(np.median(relative)),
        "rmse_m": float(np.sqrt(np.mean((p - r) ** 2))),
        "delta_1_25": float(np.mean(ratio < 1.25)),
        "delta_1_25_squared": float(np.mean(ratio < 1.25**2)),
        "delta_1_25_cubed": float(np.mean(ratio < 1.25**3)),
        "abs_error_m_quantiles": dict(
            zip(("p50", "p90", "p95"), map(float, np.quantile(error, [0.5, 0.9, 0.95])))
        ),
        "abs_rel_quantiles": dict(
            zip(("p50", "p90", "p95"), map(float, np.quantile(relative, [0.5, 0.9, 0.95])))
        ),
    }


def normals(z, intrinsics, max_relative_jump=0.1):
    """Pinhole camera XYZ normals; central differences require valid neighbours."""
    # Normals and relative jump validity must not depend on the depth gauge.
    positive = z[valid(z)]
    if not positive.size:
        return np.zeros((*z.shape, 3), dtype=np.float32), np.zeros(z.shape, dtype=bool)
    z = z.astype(np.float64) / np.median(positive)
    fx, fy, cx, cy = intrinsics
    yy, xx = np.indices(z.shape, dtype=np.float32)
    points = np.stack(((xx - cx) * z / fx, (yy - cy) * z / fy, z), axis=-1)
    dx = points[1:-1, 2:] - points[1:-1, :-2]
    dy = points[2:, 1:-1] - points[:-2, 1:-1]
    cross = np.cross(dx, dy)
    length = np.linalg.norm(cross, axis=-1)
    good = valid(z[1:-1, 1:-1]) & valid(z[1:-1, 2:]) & valid(z[1:-1, :-2])
    good &= valid(z[2:, 1:-1]) & valid(z[:-2, 1:-1]) & (length > 1e-12)
    center = z[1:-1, 1:-1]
    for neighbour in (z[1:-1, 2:], z[1:-1, :-2], z[2:, 1:-1], z[:-2, 1:-1]):
        good &= np.abs(neighbour - center) <= max_relative_jump * center
    out = np.zeros_like(points)
    out[1:-1, 1:-1] = cross / np.maximum(length[..., None], 1e-12)
    mask = np.zeros(z.shape, dtype=bool)
    mask[1:-1, 1:-1] = good
    return out, mask


def normal_metrics(pred, ref, mask, intrinsics):
    if not mask.any():
        return {"count": 0}
    pn, pm = normals(pred, intrinsics)
    rn, rm = normals(ref, intrinsics)
    # All four neighbouring pixels must also belong to the comparison support.
    support = np.zeros_like(mask)
    support[1:-1, 1:-1] = (
        mask[1:-1, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:] & mask[:-2, 1:-1] & mask[2:, 1:-1]
    )
    dot = np.sum(pn[support & pm & rm] * rn[support & pm & rm], axis=-1)
    if not dot.size:
        return {"count": 0}
    angles = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    return {
        "count": int(dot.size),
        "mean_deg": float(np.mean(angles)),
        "median_deg": float(np.median(angles)),
        "p90_deg": float(np.quantile(angles, 0.9)),
    }


def native_normal_metrics(pred, ref, mask, camera, source_normals=None):
    """Compute predicted normals on the native grid before nearest-exact transfer."""
    if source_normals is None:
        pn, pm = normals(pred, intrinsics_for_grid(camera, pred.shape))
        # Require every reference-grid pixel in each native footprint to be in
        # the region, then require the full native central-difference stencil.
        native_support = (
            cv2.resize(
                mask.astype(np.float32),
                (pred.shape[1], pred.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
            >= 1.0 - 1e-6
        )
        stencil = np.zeros_like(native_support)
        stencil[1:-1, 1:-1] = (
            native_support[1:-1, 1:-1]
            & native_support[1:-1, :-2]
            & native_support[1:-1, 2:]
            & native_support[:-2, 1:-1]
            & native_support[2:, 1:-1]
        )
        pm &= stencil
    else:
        if source_normals.shape != (*pred.shape, 3):
            raise ValueError("Normal sidecar must be HxWx3 on the prediction grid")
        length = np.linalg.norm(source_normals, axis=-1)
        pm = valid(pred) & np.isfinite(source_normals).all(axis=-1) & (length > 0)
        pn = np.where(pm[..., None], source_normals / np.maximum(length[..., None], 1e-30), 0)
    if pred.shape != ref.shape:
        size = (ref.shape[1], ref.shape[0])
        pn = cv2.resize(pn, size, interpolation=cv2.INTER_NEAREST_EXACT)
        pm = cv2.resize(pm.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT).astype(
            bool
        )
    rn, rm = normals(ref, intrinsics_for_grid(camera, ref.shape))
    support = np.zeros_like(mask)
    support[1:-1, 1:-1] = (
        mask[1:-1, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:] & mask[:-2, 1:-1] & mask[2:, 1:-1]
    )
    dot = np.sum(pn[support & pm & rm] * rn[support & pm & rm], axis=-1)
    if not dot.size:
        return {"count": 0}
    angles = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    return {
        "count": int(dot.size),
        "mean_deg": float(np.mean(angles)),
        "median_deg": float(np.median(angles)),
        "p90_deg": float(np.quantile(angles, 0.9)),
    }


def strata(ref, rgb):
    """Fixed metre thresholds and image-gradient thresholds, independent of methods."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    return {
        "near_lt_2m": ref < 2,
        "far_ge_2m": ref >= 2,
        "textureless_gradient_lt_20": magnitude < 20,
        "rgb_edge_gradient_ge_100": magnitude >= 100,
    }


def load_scale_options(items):
    scales = {}
    for item in items:
        name, value = item.split("=", 1)
        number = float(value)
        if not np.isfinite(number) or number <= 0:
            raise ValueError(f"Invalid scale: {item}")
        scales[name] = number
    return scales


def intrinsics_for_grid(camera, shape):
    sx, sy = shape[1] / camera["w"], shape[0] / camera["h"]
    return (
        camera["fl_x"] * sx,
        camera["fl_y"] * sy,
        (camera["cx"] + 0.5) * sx - 0.5,
        (camera["cy"] + 0.5) * sy - 0.5,
    )


def save_visual(path, rgb, ref, preds, scale_max, error_max):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(preds) + 1, figsize=(4 * (len(preds) + 1), 8), squeeze=False)
    axes[0, 0].imshow(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("RGB")
    axes[1, 0].imshow(np.ma.masked_where(~valid(ref), ref), vmin=0, vmax=scale_max, cmap="viridis")
    axes[1, 0].set_title(f"Reference Z (m), 0–{scale_max:g}")
    for i, (name, pred) in enumerate(preds.items(), 1):
        axes[0, i].imshow(
            np.ma.masked_where(~valid(pred), pred), vmin=0, vmax=scale_max, cmap="viridis"
        )
        axes[0, i].set_title(f"{name}: aligned Z (m)")
        mask = valid(pred) & valid(ref)
        axes[1, i].imshow(
            np.ma.masked_where(~mask, np.abs(pred - ref)), vmin=0, vmax=error_max, cmap="magma"
        )
        axes[1, i].set_title(f"|error| m, 0–{error_max:g}")
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate(
    capture,
    predictions,
    output,
    supplied_scales=None,
    support_arm=None,
    visual_count=3,
    calibration=None,
):
    capture, predictions, output = map(Path, (capture, predictions, output))
    test_ids = [
        Path(line.strip()).stem
        for line in (capture / "test.txt").read_text().splitlines()
        if line.strip()
    ]
    if len(test_ids) != len(set(test_ids)):
        raise ValueError("Duplicate test IDs")
    test_set = set(test_ids)
    if supplied_scales:
        raise ValueError("Legacy --scale is ambiguous; provide an explicit calibration policy")
    if not isinstance(calibration, dict) or calibration.get("policy") not in {
        "shared",
        "independent_train",
        "absolute",
    }:
        raise ValueError(
            "Explicit calibration policy required: shared, independent_train, or absolute"
        )
    policy = calibration["policy"]
    if not isinstance(calibration.get("provenance"), str) or not calibration["provenance"].strip():
        raise ValueError("Calibration requires nonempty provenance")
    train_ids = calibration.get("train_frame_ids")
    if not isinstance(train_ids, list) or any(
        not isinstance(x, str) or Path(x).stem != x for x in train_ids
    ):
        raise ValueError("Calibration requires explicit train_frame_ids as frame stems")
    if len(set(train_ids)) != len(train_ids) or test_set.intersection(train_ids):
        raise ValueError("Calibration train IDs must be unique and disjoint from held-out IDs")
    if policy == "independent_train" and not train_ids:
        raise ValueError("Independent calibration requires training IDs")
    if policy == "shared":
        scale = calibration.get("scale_m_per_unit")
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (float, int))
            or not np.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("Shared calibration requires a positive finite scale_m_per_unit")
    camera = json.loads((capture / "transformations_colmap.json").read_text())
    arms = {p.name: p for p in sorted(predictions.iterdir()) if p.is_dir()}
    if not arms:
        raise ValueError(f"No arm directories in {predictions}")
    if policy == "shared":
        conversions = calibration.get("arm_scene_units_per_unit")
        if not isinstance(conversions, dict) or set(conversions) != set(arms):
            raise ValueError("Shared policy requires arm_scene_units_per_unit for every arm")
        if any(
            isinstance(v, bool) or not isinstance(v, (float, int)) or not np.isfinite(v) or v <= 0
            for v in conversions.values()
        ):
            raise ValueError("Shared unit conversions must be positive and finite")
    if support_arm and support_arm not in arms:
        raise ValueError("Support arm not found")
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "capture": str(capture.resolve()),
        "predictions": str(predictions.resolve()),
        "test_ids": test_ids,
        "calibration_policy": calibration,
        "reference_frame_count": len(list((capture / "reference_depth").glob("frame_*.png"))),
        "reference_missing": [],
        "arms": {},
        "frames": {},
        "comparison": {
            "support_arm": support_arm,
            "common_mask": "reference and all arms valid; missing arm means empty common mask",
            "support_mask": "reference and support arm valid, intersected with each evaluated arm; missing support means unknown",
        },
        "conventions": {
            "reference": "Faro mesh render, camera Z uint16 millimetres; zero invalid",
            "prediction": "camera Z, positive finite valid; full uncropped reference field of view",
            "resize": "pixel-center nearest-exact depth and support (source pixel footprints, not new measurements); RGB area/linear; pixel-center scaled intrinsics",
            "strata": "near <2 m, far >=2 m; RGB Sobel magnitude <20 textureless, >=100 edge (8-bit)",
            "normal": "native-grid camera XYZ central differences with 10% neighbour depth-jump rejection and conservative native region stencil, nearest-exact transferred; reference four-neighbour comparison support; supplied camera-XYZ normals use their own validity without a predicted-depth stencil",
            "aggregation": "per-frame metrics; summary image-weighted median and range, not independent-pixel confidence intervals",
        },
        "limitations": [
            "Rendered Faro mesh is an imperfect reference; occlusions, pose/intrinsics and interpolation affect errors.",
            "Missing predictions and support bias comparisons. Common support can favor sparse methods.",
            "Frame metrics are correlated; image-level ranges are descriptive, not statistical confidence intervals.",
            "Independent train-reference fits can conceal per-arm scale errors; shared calibration relies on documented per-arm unit conversions. Supplied provenance is not independently verifiable.",
            "Nearest-exact support represents source pixel footprints, not independent high-resolution MVS measurements; gap boundaries are resolution dependent.",
        ],
    }
    for name, folder in arms.items():
        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        unit = manifest.get("units", manifest.get("unit", "unknown"))
        absolute = {"m": 1.0, "meter": 1.0, "meters": 1.0, "metres": 1.0, "mm": 0.001}.get(unit)
        if policy == "independent_train":
            arm_calibration = fit_scale(
                folder, capture / "reference_depth", test_set, train_ids=set(train_ids)
            )
            arm_calibration["requested_train_frame_ids"] = train_ids
            arm_calibration["unused_train_frame_ids"] = sorted(
                set(train_ids) - set(arm_calibration["train_frame_ids"])
            )
            if arm_calibration["scale_m_per_unit"] is None:
                raise ValueError(f"No usable training calibration for {name}")
        else:
            factor = scale * conversions[name] if policy == "shared" else absolute
            if factor is None:
                raise ValueError(f"Absolute policy requires documented metric units for {name}")
            arm_calibration = {
                "scale_m_per_unit": factor,
                "train_frame_ids": train_ids,
                "source": calibration["provenance"],
            }
            if policy == "shared":
                arm_calibration["scene_units_per_unit"] = conversions[name]
                arm_calibration["shared_scale_m_per_scene_unit"] = scale
        arm_calibration["policy"] = policy
        arm_calibration["provenance"] = calibration["provenance"]
        report["arms"][name] = {
            "manifest": manifest,
            "absolute_m_per_unit": absolute,
            "calibration": arm_calibration,
            "test_prediction_files_missing": [
                frame for frame in test_ids if not (folder / f"{frame}.npy").is_file()
            ],
            "missing_predictions": [],
            "invalid_predictions": [],
        }
    frame_metrics = {name: {} for name in arms}
    available_refs = [
        frame for frame in test_ids if (capture / "reference_depth" / f"{frame}.png").is_file()
    ]
    visual_ids = {
        available_refs[i]
        for i in np.linspace(
            0, len(available_refs) - 1, min(visual_count, len(available_refs)), dtype=int
        )
    }
    for frame in test_ids:
        ref_path = capture / "reference_depth" / f"{frame}.png"
        if not ref_path.exists():
            report["reference_missing"].append(frame)
            continue
        try:
            ref = read_reference(ref_path)
        except ValueError as exc:
            report["reference_missing"].append(f"{frame}: {exc}")
            continue
        refmask = valid(ref)
        rgb = cv2.imread(str(capture / "images" / f"{frame}.jpg"))
        if rgb is not None and rgb.shape[:2] != ref.shape:
            interpolation = cv2.INTER_AREA if rgb.shape[0] > ref.shape[0] else cv2.INTER_LINEAR
            rgb = cv2.resize(rgb, (ref.shape[1], ref.shape[0]), interpolation=interpolation)
        frame_strata = strata(ref, rgb) if rgb is not None else None
        aligned, raw, native, sidecars = {}, {}, {}, {}
        for name, folder in arms.items():
            path = folder / f"{frame}.npy"
            if not path.exists():
                report["arms"][name]["missing_predictions"].append(frame)
                continue
            try:
                native[name] = np.load(path, allow_pickle=False)
                raw[name] = resize_depth(native[name], ref.shape)
                sidecars[name] = {}
                for kind in ("confidence", "normals", "intervention"):
                    sidepath = folder / kind / f"{frame}.npy"
                    if sidepath.is_file():
                        value = np.load(sidepath, allow_pickle=False)
                        expected = (
                            (*native[name].shape, 3) if kind == "normals" else native[name].shape
                        )
                        if value.shape != expected:
                            raise ValueError(
                                f"Invalid {kind} sidecar shape: {value.shape}, expected {expected}"
                            )
                        sidecars[name][kind] = value
            except (OSError, ValueError) as exc:
                raw.pop(name, None)
                native.pop(name, None)
                sidecars.pop(name, None)
                report["arms"][name]["invalid_predictions"].append(f"{frame}: {exc}")
                continue
            factor = report["arms"][name]["calibration"]["scale_m_per_unit"]
            if factor is not None:
                aligned[name] = raw[name] * factor
        common = refmask.copy()
        for name in arms:
            common &= valid(raw[name]) if name in raw else False
        support = valid(raw[support_arm]) & refmask if support_arm in raw else None
        dense_common = refmask.copy()
        for name in arms:
            if name != support_arm:
                dense_common &= valid(raw[name]) if name in raw else False
        entry = {
            "reference_valid_pixels": int(refmask.sum()),
            "common_pixels": int(common.sum()),
            "dense_common_pixels": int(dense_common.sum()),
            "support_known": support is not None,
            "rgb_available": rgb is not None,
            "arms": {},
        }
        for name in arms:
            if name not in raw:
                entry["arms"][name] = {"status": "missing_or_invalid"}
                continue
            own = refmask & valid(raw[name])
            item = {
                "status": "ok",
                "valid_prediction_pixels": int(valid(raw[name]).sum()),
                "overlap_pixels": int(own.sum()),
                "reference_coverage": float(own.sum() / refmask.sum()) if refmask.any() else None,
                "optional_outputs": sorted(sidecars[name]),
            }
            if "confidence" in sidecars[name]:
                confidence = cv2.resize(
                    sidecars[name]["confidence"].astype(np.float32),
                    (ref.shape[1], ref.shape[0]),
                    interpolation=cv2.INTER_NEAREST_EXACT,
                )
                values = confidence[own & np.isfinite(confidence)]
                item["confidence"] = {
                    "count": int(values.size),
                    "mean": float(values.mean()) if values.size else None,
                }
            variants = {}
            if name in aligned:
                variants["aligned"] = aligned[name]
            absolute = report["arms"][name]["absolute_m_per_unit"]
            if absolute is not None:
                variants["absolute"] = raw[name] * absolute
            for variant, pred in variants.items():
                masks = {"full_valid": own, "common_all": common}
                if name != support_arm:
                    masks["dense_common"] = dense_common
                if support is not None:
                    masks["support_limited"] = own & support
                    masks["mvs_measured"] = own & support
                    masks["mvs_gap"] = own & refmask & ~support
                    if name != support_arm:
                        masks["dense_common_mvs_measured"] = dense_common & support
                        masks["dense_common_mvs_gap"] = dense_common & ~support
                if "intervention" in sidecars[name]:
                    intervention = cv2.resize(
                        sidecars[name]["intervention"].astype(np.uint8),
                        (ref.shape[1], ref.shape[0]),
                        interpolation=cv2.INTER_NEAREST_EXACT,
                    ).astype(bool)
                    masks["intervention"] = own & intervention
                    masks["non_intervention"] = own & ~intervention
                results = {}
                for maskname, mask in masks.items():
                    result = metrics(pred, ref, mask)
                    result["normals"] = native_normal_metrics(
                        native[name], ref, mask, camera, sidecars[name].get("normals")
                    )
                    result["normal_source"] = (
                        "sidecar" if "normals" in sidecars[name] else "native_depth"
                    )
                    result["strata"] = (
                        {
                            key: metrics(pred, ref, mask & smask)
                            for key, smask in frame_strata.items()
                        }
                        if rgb is not None
                        else None
                    )
                    results[maskname] = result
                item[variant] = results
            entry["arms"][name] = item
            frame_metrics[name][frame] = item
        report["frames"][frame] = entry
        if frame in visual_ids and rgb is not None and aligned:
            save_visual(output / f"{frame}.png", rgb, ref, aligned, 8.0, 2.0)
    for name, arm in report["arms"].items():
        arm["summary"] = {}
        for variant in ("aligned", "absolute"):
            for maskname in (
                "full_valid",
                "common_all",
                "support_limited",
                "dense_common",
                "mvs_measured",
                "mvs_gap",
                "dense_common_mvs_measured",
                "dense_common_mvs_gap",
                "intervention",
                "non_intervention",
            ):
                results = [
                    item[variant][maskname]
                    for item in frame_metrics[name].values()
                    if variant in item
                    and maskname in item[variant]
                    and item[variant][maskname]["count"]
                ]
                if results:
                    summary = {"frames": len(results), "pixels": sum(r["count"] for r in results)}
                    for key in (
                        "mean_abs_rel",
                        "median_abs_rel",
                        "rmse_m",
                        "delta_1_25",
                        "delta_1_25_squared",
                        "delta_1_25_cubed",
                    ):
                        values = [result[key] for result in results]
                        summary[f"frame_{key}_median"] = float(np.median(values))
                        summary[f"frame_{key}_range"] = [
                            float(np.min(values)),
                            float(np.max(values)),
                        ]
                    arm["summary"][f"{variant}_{maskname}"] = summary
        coverages = [
            x["reference_coverage"]
            for x in frame_metrics[name].values()
            if x["reference_coverage"] is not None
        ]
        arm["median_frame_coverage"] = float(np.median(coverages)) if coverages else None
        arm["frames_with_predictions"] = len(frame_metrics[name])
        total_reference = sum(
            frame["reference_valid_pixels"] for frame in report["frames"].values()
        )
        total_overlap = sum(x["overlap_pixels"] for x in frame_metrics[name].values())
        arm["overall_reference_coverage"] = (
            total_overlap / total_reference if total_reference else None
        )
    report["paired_comparisons"] = {}
    from itertools import combinations

    for left, right in combinations(arms, 2):
        paired = {}
        for maskname in (
            "common_all",
            "dense_common",
            "dense_common_mvs_measured",
            "dense_common_mvs_gap",
        ):
            values = []
            for frame, entry in report["frames"].items():
                a = entry["arms"].get(left, {}).get("aligned", {}).get(maskname, {})
                b = entry["arms"].get(right, {}).get("aligned", {}).get(maskname, {})
                if a.get("count") and a.get("count") == b.get("count"):
                    values.append((frame, a["count"], a["mean_abs_rel"] - b["mean_abs_rel"]))
            paired[maskname] = {
                "frame_ids": [v[0] for v in values],
                "frames": len(values),
                "pixels": sum(v[1] for v in values),
                "median_frame_mean_abs_rel_difference_left_minus_right": float(
                    np.median([v[2] for v in values])
                )
                if values
                else None,
            }
        report["paired_comparisons"][f"{left} vs {right}"] = paired
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Capture depth evaluation",
        "",
        f"Test IDs: {len(test_ids)}; reference available: {len(report['frames'])}.",
        f"Missing references: {', '.join(report['reference_missing']) or 'none'}.",
        "",
        "## Implementation and coverage",
        "",
    ]
    for name, arm in report["arms"].items():
        lines += [
            f"### {name}",
            f"- Predictions available: {arm['frames_with_predictions']}/{len(report['frames'])} reference frames.",
            f"- Median per-frame reference coverage: {arm['median_frame_coverage']}.",
            f"- Overall reference-pixel coverage including missing predictions: {arm['overall_reference_coverage']}.",
            f"- Scale provenance: `{json.dumps(arm['calibration'])}`.",
            f"- Missing predictions: {', '.join(arm['missing_predictions']) or 'none'}.",
            f"- Invalid predictions: {', '.join(arm['invalid_predictions']) or 'none'}.",
            f"- Summary: `{json.dumps(arm['summary'])}`.",
            "",
        ]
    lines += [
        "## Interpretation and uncertainty",
        "",
        *[f"- {x}" for x in report["limitations"]],
        "- See report.json for per-frame, support-specific, normal and stratum metrics. Visualizations use a fixed 0–8 m depth and 0–2 m error scale.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    return report


def main():
    from paths import protect_configured_inputs, require_absent, validate_output

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help="JSON: policy (shared, independent_train, absolute), provenance, train_frame_ids; shared also requires scale_m_per_unit and arm_scene_units_per_unit",
    )
    parser.add_argument(
        "--support-arm", help="Name of the MVS arm defining optional support-limited comparisons"
    )
    parser.add_argument("--visual-count", type=int, default=3)
    args = parser.parse_args()
    if args.visual_count < 0:
        parser.error("--visual-count must be nonnegative")
    outputs_root = (Path(__file__).resolve().parents[3] / "outputs").resolve()
    if not args.output.resolve().is_relative_to(outputs_root):
        parser.error("--output must be inside this repository's outputs/")
    protect_configured_inputs(args.output)
    for source in (args.capture, args.predictions, args.calibration):
        validate_output(args.output, source)
    require_absent(args.output)
    evaluate(
        args.capture,
        args.predictions,
        args.output,
        None,
        args.support_arm,
        args.visual_count,
        calibration=json.loads(args.calibration.read_text()),
    )


if __name__ == "__main__":
    main()
