"""Expanded CPU comparison of cached MVS and MVSAnywhere, with dense pair masks.

All depths are camera-z in SfM units. This imports the original experiment's guarded
loader, fitting and scoring functions, without using saved metric or alignment files.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from spacegen.depth import observed_points
from spacegen.depth_fusion import FusionSettings, fused_prior, textureless_map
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
    fit_guide,
    forbid_metric_loads,
    normal_scatter,
    prepare_target,
    shared_guide_detail,
)

TARGET = OUT / "expanded"
BACKENDS = {"mvs": "mvs", "mvsanywhere": "mvsa"}
METHODS = ("raw", "mono_first", "stereo_first")
REGIONS = ("all_methods", "all_methods_textureless", "fused_pair", "fused_textureless")


def masks(methods, blank):
    valid = {key: np.isfinite(value) & (value > 0) for key, value in methods.items()}
    pair = valid["mono_first"] & valid["stereo_first"]
    all_methods = pair & valid["raw"]
    return {
        "all_methods": all_methods,
        "all_methods_textureless": all_methods & (blank > 0.8),
        "fused_pair": pair,
        "fused_textureless": pair & (blank > 0.8),
    }


def image_scores(methods, masks_by_region, pixel, held_z, camera):
    scores = {}
    for region, mask in masks_by_region.items():
        use = mask[pixel[:, 1], pixel[:, 0]]
        record = {
            "mask_pixels": int(mask.sum()),
            "mask_share": float(mask.mean()),
            "heldout_points": int(use.sum()),
            "methods": {},
        }
        names = METHODS if region.startswith("all_methods") else METHODS[1:]
        for name in names:
            depth = methods[name]
            err = np.abs(depth[pixel[use, 1], pixel[use, 0]] / held_z[use] - 1)
            record["methods"][name] = {
                "sfm_median": float(np.median(err)) if len(err) else None,
                "sfm_p90": float(np.percentile(err, 90)) if len(err) else None,
                "normal_scatter_deg": normal_scatter(depth, camera, mask),
            }
        scores[region] = record
    return scores


def add_cross_view(first, second, camera1, camera2, masks_by_region, record):
    for region, mask in masks_by_region.items():
        names = METHODS if region.startswith("all_methods") else METHODS[1:]
        checks = {
            name: cross_view(first[name], second[name], camera1, camera2, mask) for name in names
        }
        shared = np.logical_and.reduce([item[0] for item in checks.values()])
        record[region]["cross_view_common_pixels"] = int(shared.sum())
        for name, (_, error) in checks.items():
            record[region]["methods"][name]["cross_view_median"] = (
                float(np.median(error[shared])) if shared.any() else None
            )


def summarize(report):
    summary = {}
    for scene, frames in report.items():
        summary[scene] = {}
        for backend in BACKENDS:
            available = [f["backends"][backend] for f in frames if backend in f["backends"]]
            bsum = {"frames": len(available), "regions": {}}
            for region in REGIONS:
                records = [entry["regions"][region] for entry in available]
                entry = {
                    "mask_share_median": float(np.median([r["mask_share"] for r in records])),
                    "heldout_points": sum(r["heldout_points"] for r in records),
                    "cross_view_pixels": sum(r.get("cross_view_common_pixels", 0) for r in records),
                    "methods": {},
                }
                names = METHODS if region.startswith("all_methods") else METHODS[1:]
                for name in names:
                    metrics = {}
                    for key in ("sfm_median", "sfm_p90", "normal_scatter_deg", "cross_view_median"):
                        values = [r["methods"][name].get(key) for r in records]
                        values = [v for v in values if v is not None]
                        metrics[key] = float(np.median(values)) if values else None
                        metrics[key + "_n"] = len(values)
                    coverages = [a["coverage"][name] for a in available]
                    metrics["coverage"] = float(np.median(coverages))
                    entry["methods"][name] = metrics
                bsum["regions"][region] = entry
            summary[scene][backend] = bsum
        comparable = [f["cross_backend"] for f in frames if "cross_backend" in f]
        if comparable:
            summary[scene]["cross_backend"] = {
                "frames": len(comparable),
                "mask_share_median": float(np.median([c["mask_share"] for c in comparable])),
                "heldout_points": sum(c["heldout_points"] for c in comparable),
                "cross_view_pixels": sum(c.get("cross_view_common_pixels", 0) for c in comparable),
                "methods": {},
            }
            for name in comparable[0]["methods"]:
                metrics = {}
                for key in ("sfm_median", "sfm_p90", "normal_scatter_deg", "cross_view_median"):
                    values = [c["methods"][name].get(key) for c in comparable]
                    values = [v for v in values if v is not None]
                    metrics[key] = float(np.median(values)) if values else None
                    metrics[key + "_n"] = len(values)
                summary[scene]["cross_backend"]["methods"][name] = metrics
    return summary


def main():
    prepare_target(TARGET, ROOT)
    forbid_metric_loads()
    report = {}
    for scene in SCENES:
        run = ROOT / scene
        solution = load_solution(run / "sfm", run / "frames")
        starts = sorted({int(i) for i in np.linspace(0, len(solution.cameras) - 2, 20)})
        selected = sorted(set(starts + [i + 1 for i in starts]))
        observed = {i: [] for i in selected}
        for point_id, views in enumerate(solution.point_views):
            for view in views:
                if view in observed:
                    observed[view].append(point_id)
        computed = {}
        out = TARGET / scene
        out.mkdir(exist_ok=True)
        for i in selected:
            camera, image = solution.cameras[i], solution.image_paths[i]
            stem = image.stem
            mono = np.load(run / "depth" / f"{stem}.npy").astype(np.float32)
            pixel, z = observed_points(camera, solution.points[observed[i]], mono.shape[::-1])
            if len(z) < 40:
                continue
            fit, held = fit_guide(mono, pixel, z, i)
            if fit is None:
                continue
            rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, mono.shape[::-1], interpolation=cv2.INTER_AREA)
            blank = textureless_map(rgb, 0.05)
            record = {"frame": solution.frames[i], "heldout_total": len(held), "backends": {}}
            arrays = {"blank": blank, "held_pixels": pixel[held], "held_z": z[held]}
            computed[i] = {"record": record, "camera": camera, "data": {}}
            for backend, folder in BACKENDS.items():
                stereo_path = run / "depth" / folder / f"{stem}.npy"
                if not stereo_path.exists():
                    continue
                raw = np.load(stereo_path).astype(np.float32)
                if not np.any(np.isfinite(raw) & (raw > 0)):
                    continue
                # Empty entry is essential: None would load metric/scale.json implicitly.
                fusion = fused_prior(
                    run / "depth",
                    stem,
                    image,
                    fit=fit,
                    scale_entry={},
                    settings=FusionSettings(stereo=backend, metric_weight=0),
                )
                if fusion is None:
                    continue
                methods = {
                    "raw": raw,
                    "mono_first": fusion.depth,
                    # Legacy key: this is a shared-WP2-guide detail ablation.
                    "stereo_first": shared_guide_detail(raw, fusion.normals_source_depth, blank),
                }
                region_masks = masks(methods, blank)
                scores = image_scores(methods, region_masks, pixel[held], z[held], camera)
                record["backends"][backend] = {
                    "coverage": {n: float((d > 0).mean()) for n, d in methods.items()},
                    "regions": scores,
                }
                computed[i]["data"][backend] = (methods, region_masks)
                arrays.update({f"{backend}_{name}": value for name, value in methods.items()})
                arrays.update(
                    {f"{backend}_mask_{name}": value for name, value in region_masks.items()}
                )
            if len(computed[i]["data"]) == len(BACKENDS):
                data = computed[i]["data"]
                combined = {
                    f"{backend}_{name}": depth
                    for backend, (methods, _) in data.items()
                    for name, depth in methods.items()
                }
                common = np.logical_and.reduce(
                    [np.isfinite(d) & (d > 0) for d in combined.values()]
                )
                p = pixel[held]
                use = common[p[:, 1], p[:, 0]]
                record["cross_backend"] = {
                    "mask_share": float(common.mean()),
                    "heldout_points": int(use.sum()),
                    "methods": {},
                }
                for name, depth in combined.items():
                    error = np.abs(depth[p[use, 1], p[use, 0]] / z[held][use] - 1)
                    record["cross_backend"]["methods"][name] = {
                        "sfm_median": float(np.median(error)) if len(error) else None,
                        "sfm_p90": float(np.percentile(error, 90)) if len(error) else None,
                        "normal_scatter_deg": normal_scatter(depth, camera, common),
                    }
                arrays["cross_backend_common"] = common
                computed[i]["combined"] = (combined, common)
            np.savez_compressed(out / f"{stem}.npz", **arrays)
        for i in starts:
            if i not in computed or i + 1 not in computed:
                continue
            first, second = computed[i], computed[i + 1]
            for backend in BACKENDS:
                if backend not in first["data"] or backend not in second["data"]:
                    continue
                methods, region_masks = first["data"][backend]
                other, _ = second["data"][backend]
                add_cross_view(
                    methods,
                    other,
                    first["camera"],
                    second["camera"],
                    region_masks,
                    first["record"]["backends"][backend]["regions"],
                )
            if "combined" in first and "combined" in second:
                combined, common = first["combined"]
                other, _ = second["combined"]
                checks = {
                    name: cross_view(depth, other[name], first["camera"], second["camera"], common)
                    for name, depth in combined.items()
                }
                shared = np.logical_and.reduce([value[0] for value in checks.values()])
                record = first["record"]["cross_backend"]
                record["cross_view_common_pixels"] = int(shared.sum())
                for name, (_, error) in checks.items():
                    record["methods"][name]["cross_view_median"] = (
                        float(np.median(error[shared])) if shared.any() else None
                    )
        report[scene] = [entry["record"] for entry in computed.values()]
        print(scene, len(computed), "frames", flush=True)
    (TARGET / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (TARGET / "summary.json").write_text(json.dumps(summarize(report), indent=2) + "\n")


if __name__ == "__main__":
    main()
