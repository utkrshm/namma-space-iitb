"""CPU-only depth comparison on existing scene inputs; no production code is changed.

All depth is camera z in arbitrary SfM units, on the relative-depth integer-centre grid.
Held-out observations are withheld only from the per-image mono fit, not from SfM or
the precomputed stereo. This initial run uses own MVS; the companion expanded script
also evaluates MVSAnywhere after auditing the camera-height normalization provenance.
"""

import json
import os
from pathlib import Path

import cv2
import numpy as np
from spacegen.depth import fit_tilted_inverse_depth, observed_points, pixel_tilt
from spacegen.depth_fusion import FusionSettings, fused_prior, textureless_map
from spacegen.sfm import load_solution

REPO = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("STEREO_FIRST_INPUT_ROOT", REPO / "outputs/spacegen")).expanduser()
OUT = Path(os.environ.get("STEREO_FIRST_OUTPUT", REPO / "outputs/stereo-first-exp")).expanduser()
SCENES = ("vyas_room_r2", "room_m_block_v4", "new_home_r2")


def prepare_target(target, *inputs):
    target = target.expanduser()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Refusing existing experiment output: {target}")
    resolved = target.resolve()
    for source in (*inputs, Path(__file__).resolve().parents[1]):
        source = source.expanduser().resolve()
        if resolved.is_relative_to(source) or source.is_relative_to(resolved):
            raise ValueError(f"Output and input/source must be separate: {target}, {source}")
    target.mkdir(parents=True, exist_ok=False)


def forbid_metric_loads():
    """Fail closed if NumPy or pathlib tries to read metric data or saved fits."""
    old_load, old_read_text = np.load, Path.read_text

    def check(path):
        parts = Path(path).parts
        if "metric" in parts or Path(path).name in (
            "scale.json",
            "alignment.json",
            "scene_frame.json",
        ):
            raise RuntimeError(f"forbidden metadata/depth access: {path}")

    def guarded_load(path, *args, **kwargs):
        check(path)
        return old_load(path, *args, **kwargs)

    def guarded_read_text(path, *args, **kwargs):
        check(path)
        return old_read_text(path, *args, **kwargs)

    np.load, Path.read_text = guarded_load, guarded_read_text


def fit_guide(mono, pixels, z, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(z))
    held, train = order[: len(z) // 5], order[len(z) // 5 :]
    h, w = mono.shape
    x, y = pixels[train].T
    u, v = pixel_tilt(x, y, w, h)
    coeff, _ = fit_tilted_inverse_depth(mono[y, x], u, v, 1 / z[train])
    if coeff[0] <= 0:
        return None, held
    return {"tilt": dict(zip("abcd", coeff, strict=True))}, held


def shared_guide_detail(stereo, guide_depth, blank):
    """Ablation: inject stereo detail into WP2's smooth fused guide, not independent."""
    valid = np.isfinite(stereo) & (stereo > 0)
    guide_valid = np.isfinite(guide_depth) & (guide_depth > 0)
    blend = np.where(valid & guide_valid, blank, 0)
    inverse = np.where(valid, 1 / np.maximum(stereo, 1e-9), 0)
    inverse = np.where(
        valid & guide_valid, (1 - blend) * inverse + blend / np.maximum(guide_depth, 1e-9), inverse
    )
    inverse = np.where(~valid & guide_valid, 1 / np.maximum(guide_depth, 1e-9), inverse)
    return np.where(inverse > 0, 1 / np.maximum(inverse, 1e-9), 0).astype(np.float32)


def normal_scatter(depth, camera, mask):
    h, w = depth.shape
    k = camera.resized(w, h).intrinsics
    yy, xx = np.mgrid[:h, :w]
    pts = np.stack(((xx - k[0, 2]) * depth / k[0, 0], (yy - k[1, 2]) * depth / k[1, 1], depth), -1)
    normal = np.cross(pts[1:-1, 2:] - pts[1:-1, :-2], pts[2:, 1:-1] - pts[:-2, 1:-1])
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    normal = normal.astype(np.float32)
    mean = cv2.blur(normal, (7, 7))
    mean /= np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-12)
    angle = np.degrees(np.arccos(np.clip(np.sum(normal * mean, axis=-1), -1, 1)))
    good = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0
    return float(np.median(angle[good])) if good.any() else None


def cross_view(a, b, ca, cb, mask):
    h, w = a.shape
    ka = ca.resized(w, h).intrinsics
    kb = cb.resized(w, h).intrinsics
    y, x = np.mgrid[:h, :w]
    xyz = np.stack(((x - ka[0, 2]) * a / ka[0, 0], (y - ka[1, 2]) * a / ka[1, 1], a), -1)
    transform = cb.world_to_camera @ ca.camera_to_world
    p = xyz @ transform[:3, :3].T + transform[:3, 3]
    z = p[..., 2]
    u = (kb[0, 0] * p[..., 0] / np.maximum(z, 1e-9) + kb[0, 2]).astype(np.float32)
    v = (kb[1, 1] * p[..., 1] / np.maximum(z, 1e-9) + kb[1, 2]).astype(np.float32)
    found = cv2.remap(b, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    valid = mask & (a > 0) & (z > 0) & (found > 0)
    return valid, np.abs(found - z) / np.maximum(z, 1e-9)


def main():
    prepare_target(OUT, ROOT)
    forbid_metric_loads()
    report = {}
    for scene in SCENES:
        run = ROOT / scene
        solution = load_solution(run / "sfm", run / "frames")
        selected = sorted({int(i) for i in np.linspace(0, len(solution.cameras) - 2, 10)})
        selected = sorted(set(selected + [i + 1 for i in selected]))
        results = {}
        scene_out = OUT / scene
        scene_out.mkdir(exist_ok=True)
        for i in selected:
            camera, image = solution.cameras[i], solution.image_paths[i]
            stem = image.stem
            mono = np.load(run / "depth" / f"{stem}.npy").astype(np.float32)
            ids = [j for j, views in enumerate(solution.point_views) if i in views]
            pixel, z = observed_points(camera, solution.points[ids], mono.shape[::-1])
            if len(z) < 40:
                continue
            fit, held = fit_guide(mono, pixel, z, i)
            if fit is None:
                continue
            # Explicit empty scale_entry stops fused_prior's implicit metric loader.
            fusion = fused_prior(
                run / "depth",
                stem,
                image,
                fit=fit,
                scale_entry={},
                settings=FusionSettings(stereo="mvs", metric_weight=0),
            )
            if fusion is None:
                continue
            raw = np.load(run / "depth/mvs" / f"{stem}.npy").astype(np.float32)
            rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, mono.shape[::-1], interpolation=cv2.INTER_AREA)
            blank = textureless_map(rgb, 0.05)
            methods = {
                "raw": raw,
                "mono_first": fusion.depth,
                # Historical output key retained so old saved artifacts remain reproducible.
                "stereo_first": shared_guide_detail(raw, fusion.normals_source_depth, blank),
            }
            common = np.logical_and.reduce([np.isfinite(d) & (d > 0) for d in methods.values()])
            p = pixel[held]
            test = common[p[:, 1], p[:, 0]]
            item = {
                "frame": solution.frames[i],
                "heldout_points": len(held),
                "common_points": int(test.sum()),
                "common_coverage": float(common.mean()),
                "methods": {},
            }
            for name, depth in methods.items():
                values = depth[p[test, 1], p[test, 0]]
                error = np.abs(values / z[held][test] - 1)
                item["methods"][name] = {
                    "coverage": float((depth > 0).mean()),
                    "sfm_median": float(np.median(error)) if len(error) else None,
                    "sfm_p90": float(np.percentile(error, 90)) if len(error) else None,
                    "normal_scatter_deg": normal_scatter(depth, camera, common & (blank > 0.8)),
                }
            np.savez_compressed(
                scene_out / f"{stem}.npz",
                **methods,
                common=common,
                blank=blank,
                held_pixels=p,
                held_z=z[held],
            )
            results[i] = (item, methods, camera, common)
        for i in selected:
            if i not in results or i + 1 not in results:
                continue
            item, methods, camera, common = results[i]
            _, other, camera2, _ = results[i + 1]
            checks = {
                name: cross_view(depth, other[name], camera, camera2, common)
                for name, depth in methods.items()
            }
            shared = np.logical_and.reduce([v[0] for v in checks.values()])
            item["cross_view_common_pixels"] = int(shared.sum())
            for name, (_, err) in checks.items():
                item["methods"][name]["cross_view_median"] = (
                    float(np.median(err[shared])) if shared.any() else None
                )
        report[scene] = [value[0] for value in results.values()]
        print(scene, len(results), "frames", flush=True)
    (OUT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    summary = {}
    for scene, frames in report.items():
        summary[scene] = {}
        for method in ("raw", "mono_first", "stereo_first"):
            metrics = {}
            for key in (
                "coverage",
                "sfm_median",
                "sfm_p90",
                "normal_scatter_deg",
                "cross_view_median",
            ):
                values = [frame["methods"][method].get(key) for frame in frames]
                values = [v for v in values if v is not None]
                metrics[key] = float(np.median(values)) if values else None
                metrics[key + "_n"] = len(values)
            summary[scene][method] = metrics
        summary[scene]["common_coverage"] = float(np.median([f["common_coverage"] for f in frames]))
        summary[scene]["common_heldout_points"] = sum(f["common_points"] for f in frames)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
