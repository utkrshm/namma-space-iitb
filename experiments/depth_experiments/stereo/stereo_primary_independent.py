"""Independent stereo-primary CPU experiment on cached stereo and relative mono.

Depths are camera-z in arbitrary SfM units on integer-centre mono grids. No WP2 fusion
output enters the independent algorithm; WP2 is evaluated separately as a baseline.
"""

import argparse
import builtins
import io
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from spacegen.depth import (
    fit_tilted_inverse_depth,
    observed_points,
    pixel_tilt,
    tilted_inverse_depth,
)
from spacegen.depth_fusion import FusionSettings, fuse, fused_prior, textureless_map
from spacegen.sfm import load_solution

# Support direct execution and file-based imports without sharing the legacy module name.
repo = str(Path(__file__).resolve().parents[3])
if repo not in sys.path:
    sys.path.insert(0, repo)
from experiments.depth_experiments.stereo.stereo_first_experiment import (
    OUT,
    ROOT,
    SCENES,
    cross_view,
    normal_scatter,
    prepare_target,
)

TARGET = OUT / "independent_v2"
FRESH = Path(os.environ.get("STEREO_FIRST_FRESH_ROOT", ROOT / "r2/wp2/review_fix")).expanduser()
BACKENDS = {"mvs": "mvs", "mvsanywhere": "mvsa"}
METHODS = ("raw", "mono_first", "independent")
REGIONS = {
    "all_common": METHODS,
    "present_textureless": METHODS,
    "dense_pair": METHODS[1:],
    "gap_pair": METHODS[1:],
    "textureless_pair": METHODS[1:],
    "gap_textureless_pair": METHODS[1:],
}


def install_access_guard():
    """Block known metric/metadata Python opens; not an OS sandbox or native-I/O audit."""
    original_builtin, original_io = builtins.open, io.open

    def check(file):
        if not isinstance(file, (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(file))
        if "metric" in path.parts or path.name in {
            "alignment.json",
            "scene_frame.json",
            "scale.json",
        }:
            raise RuntimeError(f"forbidden metric/alignment access: {path}")

    def guarded_builtin(file, *args, **kwargs):
        check(file)
        return original_builtin(file, *args, **kwargs)

    def guarded_io(file, *args, **kwargs):
        check(file)
        return original_io(file, *args, **kwargs)

    builtins.open, io.open = guarded_builtin, guarded_io


def grouped_fit(mono, pixels, z, seed):
    """Fit on 80% of unique depth-grid pixels; all points at a pixel stay together."""
    _, groups = np.unique(pixels, axis=0, return_inverse=True)
    order = np.random.default_rng(seed).permutation(groups.max() + 1)
    held_groups = order[: max(1, len(order) // 5)]
    held = np.isin(groups, held_groups)
    if held.sum() < 5 or (~held).sum() < 30:
        return None, held
    h, w = mono.shape
    x, y = pixels[~held].T
    u, v = pixel_tilt(x, y, w, h)
    coefficients, _ = fit_tilted_inverse_depth(mono[y, x], u, v, 1 / z[~held])
    if coefficients[0] <= 0:
        return None, held
    return {"tilt": dict(zip("abcd", coefficients, strict=True))}, held


def observed_by_camera(point_views, selected):
    """Each camera sees a point at most once, even with duplicate track elements."""
    observed = {i: [] for i in selected}
    for point_id, views in enumerate(point_views):
        for view in set(views):
            if view in observed:
                observed[view].append(point_id)
    return observed


def independent_depth(raw, guide, blank, sigma=12.0, min_support=0.01):
    """Stereo-first local inverse-depth fit; returns depth, confidence, support, trusted.

    A raw pixel is stable if at least 3 positive samples exist in its 3x3 and the
    maximum depth jump there is <= 12%. Stable stereo anchors local least-squares
    affine fits of the relative-mono guide, weighted 1 on texture, 0.25 in blank areas.
    Gaussian sigma is in grid pixels. In texture, stable stereo is preserved/blended;
    elsewhere the stereo-aligned local mono fills/smooths. Blend continuously to the
    training-SfM mono fallback using support / (support + min_support), and let
    confidence approach 0.2 without stereo. Confidence is a heuristic, not a calibrated
    probability. No metric depth or WP2 data is used.
    """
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
    # Regularize slope toward one, preventing unstable fits on flat mono regions.
    slope = np.clip((cov + 0.01) / (var + 0.01), 0.25, 4)
    local = slope * x + (my - slope * mx)
    blend = support / (support + min_support)
    local = np.maximum(np.nan_to_num(local, nan=0, posinf=0, neginf=0), 0)
    aligned = (1 - blend) * x + blend * local
    # Trust stable stereo increasingly with texture, preserving textured raw pixels.
    stereo_share = np.where(trusted, 1 - blank, 0).astype(np.float32)
    inverse = np.where(gvalid, (1 - stereo_share) * aligned + stereo_share * y, y * valid)
    good = np.isfinite(inverse) & (inverse > 0)
    depth = np.where(good, 1 / np.maximum(inverse * scale, 1e-12), 0).astype(np.float32)
    support_conf = 0.2 + 0.8 * blend
    confidence = np.where(good, support_conf + (1 - support_conf) * stereo_share, 0)
    return depth, confidence.astype(np.float32), support.astype(np.float32), trusted


def regions(methods, blank):
    raw, mono, independent = (methods[k] for k in METHODS)
    present = np.isfinite(raw) & (raw > 0)
    pair = np.isfinite(mono) & (mono > 0) & np.isfinite(independent) & (independent > 0)
    textureless = blank > 0.8
    return {
        "all_common": pair & present,
        "present_textureless": pair & present & textureless,
        "dense_pair": pair,
        "gap_pair": pair & ~present,
        "textureless_pair": pair & textureless,
        "gap_textureless_pair": pair & ~present & textureless,
    }


def score_image(methods, masks, pixels, z, camera):
    result = {}
    for region, mask in masks.items():
        held = mask[pixels[:, 1], pixels[:, 0]]
        record = {
            "mask_pixels": int(mask.sum()),
            "mask_share": float(mask.mean()),
            "heldout_points": int(held.sum()),
            "methods": {},
        }
        for name in REGIONS[region]:
            depth = methods[name]
            error = np.abs(depth[pixels[held, 1], pixels[held, 0]] / z[held] - 1)
            record["methods"][name] = {
                "sfm_median": float(np.median(error)) if len(error) else None,
                "sfm_p90": float(np.percentile(error, 90)) if len(error) else None,
                "normal_scatter_deg": normal_scatter(depth, camera, mask),
            }
        result[region] = record
    return result


def summarize(report, backends):
    summary = {}
    for scene, frames in report.items():
        summary[scene] = {}
        for backend in backends:
            data = [f["backends"][backend] for f in frames if backend in f["backends"]]
            if not data:
                summary[scene][backend] = {"frames": 0, "regions": {}}
                continue
            result = {"frames": len(data), "regions": {}}
            for key, names in REGIONS.items():
                entries = [item["regions"][key] for item in data]
                region = {
                    "mask_share_median": float(np.median([e["mask_share"] for e in entries])),
                    "heldout_points": sum(e["heldout_points"] for e in entries),
                    "cross_view_pixels": sum(e.get("cross_view_common_pixels", 0) for e in entries),
                    "methods": {},
                }
                for name in names:
                    metrics = {
                        "coverage_median": float(np.median([e["coverage"][name] for e in data]))
                    }
                    for metric in (
                        "sfm_median",
                        "sfm_p90",
                        "normal_scatter_deg",
                        "cross_view_median",
                    ):
                        values = [e["methods"][name].get(metric) for e in entries]
                        values = [v for v in values if v is not None]
                        metrics[metric] = float(np.median(values)) if values else None
                        metrics[metric + "_n"] = len(values)
                    region["methods"][name] = metrics
                result["regions"][key] = region
            for field in ("trusted_share", "low_support_share", "confidence_median"):
                result[field + "_median"] = float(np.median([item[field] for item in data]))
            summary[scene][backend] = result
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fresh", action="store_true", help="evaluate the 12 fresh Niantic frames")
    args = parser.parse_args()
    target = TARGET / ("fresh_matched" if args.fresh else "full")
    prepare_target(target, ROOT, FRESH)
    install_access_guard()
    backends = dict(BACKENDS)
    if args.fresh:
        backends["fresh_mvsa"] = None
    report = {}
    for scene in SCENES:
        run = ROOT / scene
        solution = load_solution(run / "sfm", run / "frames")
        if args.fresh:
            stems = {p.name.removesuffix("_mvsa.npz") for p in (FRESH / scene).glob("*_mvsa.npz")}
            selected = [i for i, path in enumerate(solution.image_paths) if path.stem in stems]
            starts = [i for i in selected if i + 2 in selected]
            if len(selected) != 12 or len(starts) != 6:
                raise RuntimeError(f"{scene}: expected 12 fresh references in 6 offset-2 pairs")
            pair_offset = 2
        else:
            starts = sorted({int(i) for i in np.linspace(0, len(solution.cameras) - 2, 20)})
            selected = sorted(set(starts + [i + 1 for i in starts]))
            pair_offset = 1
        observed = observed_by_camera(solution.point_views, selected)
        computed = {}
        out = target / scene
        out.mkdir(exist_ok=True)
        for i in selected:
            camera, image = solution.cameras[i], solution.image_paths[i]
            mono = np.load(run / "depth" / f"{image.stem}.npy").astype(np.float32)
            pixels, z = observed_points(camera, solution.points[observed[i]], mono.shape[::-1])
            if len(z) < 40:
                continue
            fit, held = grouped_fit(mono, pixels, z, i)
            if fit is None:
                continue
            guide = tilted_inverse_depth(mono, fit).astype(np.float32)
            rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, mono.shape[::-1], interpolation=cv2.INTER_AREA)
            blank = textureless_map(rgb, 0.05)
            record = {
                "frame": solution.frames[i],
                "heldout_total": int(held.sum()),
                "train_total": int((~held).sum()),
                "backends": {},
            }
            arrays = {
                "blank": blank,
                "held_pixels": pixels[held],
                "held_z": z[held],
                "train_pixels": pixels[~held],
            }
            computed[i] = {"record": record, "camera": camera, "data": {}}
            for backend, folder in backends.items():
                path = (
                    FRESH / scene / f"{image.stem}_mvsa.npz"
                    if folder is None
                    else run / "depth" / folder / f"{image.stem}.npy"
                )
                if not path.exists():
                    continue
                if folder is None:
                    with np.load(path) as fresh:
                        raw = fresh["grid_depth"].astype(np.float32)
                else:
                    raw = np.load(path).astype(np.float32)
                if raw.shape != mono.shape:
                    raise ValueError(f"grid mismatch for {path}: {raw.shape} != {mono.shape}")
                if not np.any(np.isfinite(raw) & (raw > 0)):
                    continue
                # Compute independently before WP2 baseline: no WP2 data enters this function.
                independent, confidence, support, trusted = independent_depth(raw, guide, blank)
                if backend == "fresh_mvsa":
                    fusion = fuse(
                        mono,
                        guide,
                        raw,
                        textureless=blank,
                        settings=FusionSettings(stereo="mvsanywhere", metric_weight=0),
                        stereo_name="mvsanywhere",
                        metric_inverse=None,
                        near=None,
                    )
                else:
                    fusion = fused_prior(
                        run / "depth",
                        image.stem,
                        image,
                        fit=fit,
                        scale_entry={},
                        settings=FusionSettings(stereo=backend, metric_weight=0),
                    )
                if fusion is None:
                    continue
                methods = {"raw": raw, "mono_first": fusion.depth, "independent": independent}
                masks = regions(methods, blank)
                scores = score_image(methods, masks, pixels[held], z[held], camera)
                record["backends"][backend] = {
                    "coverage": {
                        n: float((np.isfinite(d) & (d > 0)).mean()) for n, d in methods.items()
                    },
                    "trusted_share": float(trusted.mean()),
                    "low_support_share": float((support < 0.01).mean()),
                    "confidence_median": float(np.median(confidence)),
                    "regions": scores,
                }
                computed[i]["data"][backend] = (methods, masks)
                arrays.update({f"{backend}_{n}": d for n, d in methods.items()})
                arrays.update({f"{backend}_mask_{n}": m for n, m in masks.items()})
                arrays.update(
                    {
                        f"{backend}_confidence": confidence,
                        f"{backend}_support": support,
                        f"{backend}_trusted": trusted,
                    }
                )
            np.savez_compressed(out / f"{image.stem}.npz", **arrays)
        for i in starts:
            if i not in computed or i + pair_offset not in computed:
                continue
            first, second = computed[i], computed[i + pair_offset]
            first["record"]["cross_view_target"] = solution.image_paths[i + pair_offset].stem
            for backend in backends:
                if backend not in first["data"] or backend not in second["data"]:
                    continue
                methods, masks = first["data"][backend]
                other, _ = second["data"][backend]
                for key, names in REGIONS.items():
                    checks = {
                        name: cross_view(
                            methods[name],
                            other[name],
                            first["camera"],
                            second["camera"],
                            masks[key],
                        )
                        for name in names
                    }
                    common = np.logical_and.reduce([v[0] for v in checks.values()])
                    result = first["record"]["backends"][backend]["regions"][key]
                    result["cross_view_common_pixels"] = int(common.sum())
                    for name, (_, error) in checks.items():
                        result["methods"][name]["cross_view_median"] = (
                            float(np.median(error[common])) if common.any() else None
                        )
        report[scene] = [item["record"] for item in computed.values()]
        print(scene, len(computed), "frames", flush=True)
    (target / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (target / "summary.json").write_text(json.dumps(summarize(report, backends), indent=2) + "\n")


if __name__ == "__main__":
    main()
