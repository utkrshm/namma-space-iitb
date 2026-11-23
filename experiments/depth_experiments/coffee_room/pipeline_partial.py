"""Run R2 own MVS and fusion on the largest independent COLMAP component only.

This is a partial, transductive experiment: all input images including test images
are eligible for SfM. It is not the original ALIKED/LightGlue camera pipeline.
All depth is z in the single component's arbitrary SfM scale; no reference depth
or dataset camera poses are read. Results must not be compared as metric without
a shared scale fitted on non-test reference frames.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
from paths import configured, link_metric_maps, require_absent
from spacegen.config import MvsConfig
from spacegen.contracts import Camera
from spacegen.depth import align_depth_maps, align_metric_depth, tilted_inverse_depth
from spacegen.depth_fusion import FusionSettings, fuse, textureless_map
from spacegen.mvs import choose_sources, compute_mvs
from spacegen.sfm.solve import Solution
from spacegen.splat.train import Priors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stereo"))
from stereo_primary_independent import independent_depth

DATA = configured("EVAL_DATA")
BASE = configured("EVAL_OUT")
OUT = BASE


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["old", "exhaustive", "supplied"], default="old")
    args = parser.parse_args()
    target = BASE if args.track == 'old' else BASE / 'full_runs' / args.track
    for path in (target / 'intermediates/sfm_component_depth', target / 'depth/mvsa_job.npz', target / 'predictions/own_mvs'):
        require_absent(path)
    if args.track == "old":
        model_dir = BASE / "sfm/sparse"
    else:
        OUT = BASE / "full_runs" / args.track
        OUT.mkdir(parents=True, exist_ok=True)
        model_dir = (
            BASE
            / "pose_conditioned"
            / ("triangulated" if args.track == "supplied" else "independent_exhaustive")
        )
        (OUT / "predictions").mkdir(exist_ok=True)
        link_metric_maps(BASE / "predictions/metric_mono", OUT / "predictions/metric_mono")
        if not (OUT / "prediction_manifest.json").exists():
            (OUT / "prediction_manifest.json").write_text(json.dumps({"arms": {}}))
    torch.set_num_threads(4)
    models = (
        [pycolmap.Reconstruction(model_dir)]
        if args.track == "supplied"
        else [pycolmap.Reconstruction(p) for p in model_dir.iterdir() if p.is_dir()]
    )
    model = max(models, key=lambda m: m.num_reg_images())
    images = sorted(
        (
            i
            for i in model.images.values()
            if i.has_pose and (args.track == "supplied" or i.num_points3D >= 30)
        ),
        key=lambda i: i.name,
    )
    positions = {im.image_id: n for n, im in enumerate(images)}
    cameras = []
    for im in images:
        c = model.cameras[im.camera_id]
        fx, fy, cx, cy = c.params
        k = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]])
        w2c = np.eye(4)
        w2c[:3] = im.cam_from_world().matrix()
        cameras.append(Camera(im.name, c.width, c.height, k, w2c))
    points = list(model.points3D.values())
    solution = Solution(
        cameras,
        [DATA / "images" / im.name for im in images],
        np.array([p.xyz for p in points]),
        np.array([p.color for p in points]) / 255.0,
        [
            np.array(
                [positions[e.image_id] for e in p.track.elements if e.image_id in positions],
                dtype=int,
            )
            for p in points
        ],
        [],
    )
    print("independent SfM component", len(images), "frames", len(points), "points", flush=True)
    depth_dir = OUT / "intermediates" / "sfm_component_depth"
    (depth_dir / "metric").mkdir(parents=True, exist_ok=True)
    for im in images:
        stem = Path(im.name).stem
        relative = np.load(BASE / "intermediates/relative_inverse_intermediate" / f"{stem}.npy")
        metric = np.load(BASE / "predictions/metric_mono" / f"{stem}.npy")
        np.save(
            depth_dir / f"{stem}.npy",
            cv2.resize(relative, (185, 249), interpolation=cv2.INTER_AREA),
        )
        np.save(
            depth_dir / "metric" / f"{stem}.npy",
            cv2.resize(metric, (185, 249), interpolation=cv2.INTER_AREA),
        )
    fits = align_depth_maps(solution, depth_dir)
    scales = align_metric_depth(solution, depth_dir)
    print("fits", len(fits), "metric scales", len(scales), flush=True)
    compute_mvs(solution, depth_dir, MvsConfig(), device="cuda:0")

    # MVSAnywhere expects poses in approximate metres. Use a single scene-wide vote
    # from metric-model/SfM ratios, excluding official test images, never reference depth.
    test_stems = set((DATA / "test.txt").read_text().split())
    votes = [
        scales[Path(im.name).stem]["scale"]
        for im in images
        if Path(im.name).stem not in test_stems and Path(im.name).stem in scales
    ]
    if not votes:
        raise ValueError("No non-test metric scale votes for MVSAnywhere")
    metres_per_unit = 1 / float(np.median(votes))
    plan = choose_sources(cameras, solution.point_views, solution.points, MvsConfig(sources=7))
    intrinsics = np.zeros((len(images), 4, 4))
    poses = np.zeros_like(intrinsics)
    sources = np.full((len(images), 7), -1, dtype=np.int64)
    for i, camera in enumerate(cameras):
        intrinsics[i, :3, :3] = camera.intrinsics
        intrinsics[i, :2, 2] += 0.5
        intrinsics[i, 3, 3] = 1
        poses[i] = camera.camera_to_world
        poses[i, :3, 3] *= metres_per_unit
        chosen = plan[i][0][:7]
        if len(chosen) < 2 and args.track == "supplied":
            # Pose-conditioned fallback for cameras without enough triangulated
            # tracks: nearby cameras facing a similar direction, no depth labels.
            centre = camera.centre
            forward = camera.camera_to_world[:3, 2]
            candidates = []
            for j, other in enumerate(cameras):
                distance = float(np.linalg.norm(other.centre - centre))
                facing = float(forward @ other.camera_to_world[:3, 2])
                if j != i and distance > 1e-4 and facing > 0.75:
                    candidates.append((distance / max(facing, 1e-6), j))
            chosen = [j for _, j in sorted(candidates)[:7]]
        sources[i, : len(chosen)] = chosen
    job = OUT / "depth"
    job.mkdir(exist_ok=True)
    np.savez(
        job / "mvsa_job.npz",
        paths=np.array([str(p) for p in solution.image_paths]),
        stems=np.array([p.stem for p in solution.image_paths]),
        k=intrinsics,
        world_from_camera=poses,
        sources=sources,
        grid=np.array([249, 185]),
        metres_per_unit=metres_per_unit,
    )
    print(
        "MVSAnywhere metres_per_sfm_unit", metres_per_unit, "training votes", len(votes), flush=True
    )

    legacy = Priors(depth_dir, solution.image_paths)
    legacy_no_metric = Priors(depth_dir, solution.image_paths)
    legacy_no_metric.scales = [None] * len(images)
    counts = {}
    for index, im in enumerate(images):
        stem = Path(im.name).stem
        raw = np.load(depth_dir / "mvs" / f"{stem}.npy").astype(np.float32)
        if stem not in fits:
            dest = OUT / "predictions/own_mvs"
            dest.mkdir(parents=True, exist_ok=True)
            np.save(dest / f"{stem}.npy", raw)
            counts["own_mvs"] = counts.get("own_mvs", 0) + 1
            continue
        mono = np.load(depth_dir / f"{stem}.npy")
        fitted = tilted_inverse_depth(mono, fits[stem])
        metric = np.load(depth_dir / "metric" / f"{stem}.npy")
        entry = scales.get(stem)
        rgb = cv2.cvtColor(cv2.imread(str(DATA / "images" / im.name)), cv2.COLOR_BGR2RGB)
        blank = textureless_map(cv2.resize(rgb, (185, 249), interpolation=cv2.INTER_AREA), 0.05)
        relative_depth = np.where(fitted > 0, 1 / np.maximum(fitted, 1e-12), 0).astype(np.float32)
        outputs = {"relative_mono": relative_depth, "own_mvs": raw}
        for with_metric in (False, True):
            metric_inverse = (
                1 / np.maximum(metric * entry["scale"], 1e-12) if with_metric and entry else None
            )
            near = entry["near"] if with_metric and entry else None
            result = fuse(
                mono,
                fitted,
                raw,
                textureless=blank,
                metric_inverse=metric_inverse,
                near=near,
                settings=FusionSettings(stereo="mvs"),
                stereo_name="mvs",
            )
            if result is not None and (not with_metric or entry):
                outputs["mono_first_metric" if with_metric else "mono_first"] = result.depth
        for arm, priors in [("legacy_wp2", legacy_no_metric), ("legacy_wp2_metric", legacy)]:
            inverse = priors.get(index, "cpu").metric.numpy()
            outputs[arm] = np.where(inverse > 0, 1 / np.maximum(inverse, 1e-12), 0).astype(
                np.float32
            )
        independent = independent_depth(raw, fitted, blank)[0]
        outputs["stereo_first"] = independent
        if entry:
            # Adaptation: weak metric-only support in stereo gaps and near surfaces.
            # Smooth its mask, but never overwrite measured stereo or invalid metric.
            inverse = np.where(independent > 0, 1 / np.maximum(independent, 1e-12), 0)
            metric_inverse = 1 / np.maximum(metric * entry["scale"], 1e-12)
            eligible = (
                (raw == 0)
                & (metric > 0)
                & (inverse > 0)
                & ((inverse > entry["near"]) | (metric_inverse > entry["near"]))
            )
            weight = 0.3 * cv2.GaussianBlur(eligible.astype(np.float32), (0, 0), 3) * eligible
            adapted = (1 - weight) * inverse + weight * metric_inverse
            outputs["stereo_first_metric"] = np.where(
                adapted > 0, 1 / np.maximum(adapted, 1e-12), 0
            ).astype(np.float32)
        for arm, array in outputs.items():
            dest = OUT / "predictions" / arm
            dest.mkdir(parents=True, exist_ok=True)
            np.save(dest / f"{stem}.npy", array.astype(np.float32))
            counts[arm] = counts.get(arm, 0) + 1
    manifest_path = OUT / "prediction_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for arm, count in counts.items():
        (OUT / "predictions" / arm / "manifest.json").write_text(
            json.dumps(
                {
                    "units": "arbitrary",
                    "depth_type": "camera-z",
                    "component": args.track,
                    "stereo_backend": "own_mvs" if arm in {"own_mvs", "mono_first", "mono_first_metric", "stereo_first", "stereo_first_metric", "legacy_wp2", "legacy_wp2_metric"} else None,
                    "display_name": f"own_mvs_{arm}" if arm in {"mono_first", "mono_first_metric", "stereo_first", "stereo_first_metric"} else arm,
                },
                indent=2,
            )
            + "\n"
        )
        manifest["arms"][arm] = {
            "status": "partial",
            "frame_count": count,
            "unit": "arbitrary single-component SfM units",
            "depth_type": "camera-z",
            "stereo_backend": "own_mvs" if arm in {"own_mvs", "mono_first", "mono_first_metric", "stereo_first", "stereo_first_metric", "legacy_wp2", "legacy_wp2_metric"} else None,
            "display_name": f"own_mvs_{arm}" if arm in {"mono_first", "mono_first_metric", "stereo_first", "stereo_first_metric"} else arm,
            "invalid": 0,
            "native_grid_hw": [249, 185],
            "original_grid_hw": [994, 738],
            "evaluator_resize": "bilinear to 994x738; no crop or rotation",
            "source": (
                "dataset-provided COLMAP camera poses; real exhaustive SIFT feature matches triangulated with fixed poses; transductive"
                if args.track == "supplied"
                else "independent CPU COLMAP SIFT; all images incl test; fixed provided intrinsics; no dataset poses"
            ),
            "warning": "only largest component; shared scene scale must be fitted using training reference frames only; MVS default 128 planes on quarter-resolution grid",
        }
    manifest["sfm"] = {
        "method": (
            "provided COLMAP poses, fixed during real feature triangulation"
            if args.track == "supplied"
            else "independent COLMAP SIFT; fixed known dataset pinhole intrinsics"
        ),
        "registered_component_images": len(images),
        "points": len(points),
        "mean_reprojection_px": model.compute_mean_reprojection_error(),
    }
    if "stereo_first_metric" in manifest["arms"]:
        manifest["arms"]["stereo_first_metric"]["adaptation"] = (
            "Not existing stereo-first: blend 0-0.3 metric inverse depth on near-surface stereo gaps with Gaussian-feathered mask; metric metres converted to SfM units via per-image median SfM-point/metric-depth ratio."
        )
    if "mono_first_metric" in manifest["arms"]:
        manifest["arms"]["mono_first_metric"]["adaptation"] = (
            "R2 fuse metric support, converted via per-image median SfM-point/metric-depth ratio; near threshold is 98th percentile SfM inverse depth."
        )
    if "legacy_wp2" in manifest["arms"]:
        manifest["arms"]["legacy_wp2"]["method"] = (
            "R2 Priors old target: plain affine SfM-fitted relative inverse depth, overridden at measured own-MVS pixels; metric disabled."
        )
    if "legacy_wp2_metric" in manifest["arms"]:
        manifest["arms"]["legacy_wp2_metric"]["method"] = (
            "R2 Priors old target: as legacy_wp2, with scaled metric near-depth hard swap before stereo override."
        )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("output counts", counts, flush=True)


if __name__ == "__main__":
    main()
