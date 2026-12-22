"""Cross-reproject sampled registered reslice frames against nearby core MVS depths."""

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")

import numpy as np
from PIL import Image

from spacegen.contracts import Camera
from spacegen.sfm import load_solution


EXTRA_JSON = Path("outputs/spacegen/final_capture/reslice/extra.json")
SPLAT = Path("/home/utkarsh/final_capture/splat")
RUN = Path("outputs/spacegen/final_capture")
OUT = RUN / "mesh_experiments/extra"
WINDOWS = ((920, 980, "lift_a"), (1000, 1045, "lift_b"), (480, 570, "auditorium_a"), (1510, 1570, "auditorium_b"))


def read_depth(path):
    with np.load(path) as archive:
        return np.asarray(archive["depth"], dtype=np.float32)


def sample_entries():
    records = json.loads(EXTRA_JSON.read_text())["frames"]
    chosen = []
    for lo, hi, label in WINDOWS:
        group = [r for r in records if r.get("registered") and lo <= r["timestamp_s"] <= hi]
        # Evenly spread 63/62/63/62 samples in timestamp order.
        count = (250 // len(WINDOWS)) + (1 if len(chosen) < 250 % len(WINDOWS) else 0)
        indices = np.linspace(0, len(group) - 1, min(count, len(group)), dtype=int)
        chosen.extend((label, group[i]) for i in indices)
    return chosen


def project_depth(depth, source, target):
    stride = 3
    yy, xx = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0)
    x, y, z = xx[valid], yy[valid], z[valid]
    k = source.intrinsics
    camera_points = np.stack(((x-k[0, 2])*z/k[0, 0], (y-k[1, 2])*z/k[1, 1], z, np.ones_like(z)))
    world = source.camera_to_world @ camera_points
    target_points = target.world_to_camera @ world
    tz = target_points[2]
    u = np.rint(target.intrinsics[0, 0]*target_points[0]/tz + target.intrinsics[0, 2]).astype(int)
    v = np.rint(target.intrinsics[1, 1]*target_points[1]/tz + target.intrinsics[1, 2]).astype(int)
    ok = (tz > 0) & (u >= 0) & (v >= 0) & (u < target.width) & (v < target.height)
    return u[ok], v[ok], tz[ok]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sampled_entries.json").write_text(json.dumps([{"segment": s, **r} for s, r in sample_entries()], indent=2))
    solution = load_solution(RUN / "sfm", RUN / "frames")
    core = {int(record["index"]): camera for record, camera in zip(solution.records, solution.cameras)}
    original_indices = sorted(core)
    rows = []
    for segment, entry in sample_entries():
        extra_camera = Camera.from_dict(entry["camera"])
        index = int(entry["index"])
        depth_path = SPLAT / "depth_mvsa" / f"{index:05d}.npz"
        image_path = SPLAT / "frames" / f"{index:05d}.jpg"
        if not depth_path.is_file() or not image_path.is_file():
            rows.append({"segment": segment, "index": index, "timestamp_s": entry["timestamp_s"], "error": "missing source depth/image"})
            continue
        depth = read_depth(depth_path)
        source = extra_camera.resized(depth.shape[1], depth.shape[0])
        nearby = sorted(original_indices, key=lambda i: abs(i - index))[:2]
        for key_index in nearby:
            core_cam = core[key_index]
            key_depth_path = SPLAT / "depth_mvsa" / f"{key_index:05d}.npz"
            if not key_depth_path.is_file():
                continue
            key_depth = read_depth(key_depth_path)
            target = core_cam.resized(key_depth.shape[1], key_depth.shape[0])
            u, v, projected_z = project_depth(depth, source, target)
            valid = np.isfinite(key_depth[v, u]) & (key_depth[v, u] > 0)
            observed = key_depth[v[valid], u[valid]]
            predicted = projected_z[valid]
            delta = observed - predicted
            tolerance = np.maximum(0.08, 0.03 * predicted)
            rows.append({"segment": segment, "index": index, "timestamp_s": entry["timestamp_s"], "keyframe_index": key_index,
                         "projected_samples": int(len(projected_z)), "depth_support": int(valid.sum()),
                         "support_fraction": float(valid.mean()) if len(valid) else 0.0,
                         "median_abs_depth_error": float(np.median(np.abs(delta))) if len(delta) else None,
                         "median_relative_error": float(np.median(np.abs(delta) / np.maximum(predicted, 1e-6))) if len(delta) else None,
                         "consistent_fraction": float(np.mean(np.abs(delta) <= tolerance)) if len(delta) else None,
                         "occluded_fraction": float(np.mean(observed < predicted - tolerance[valid])) if len(delta) else None,
                         "behind_fraction": float(np.mean(observed > predicted + tolerance[valid])) if len(delta) else None})
        if len([r for r in rows if r.get("index") == index]) % 100 == 0:
            print(f"processed {index}", flush=True)
    (OUT / "reprojection_metrics.json").write_text(json.dumps(rows, indent=2))
    print(f"saved {len(rows)} comparisons to {OUT / 'reprojection_metrics.json'}")


if __name__ == "__main__":
    main()
