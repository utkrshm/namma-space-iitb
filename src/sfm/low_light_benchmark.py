"""Compare photometric variants and measure the CPU/GPU split end to end."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from ..preprocessing.low_light import LOW_LIGHT_METHODS
from .low_light_alignment import align_poses, merge_poses


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _run(python, images, run, names, device, threads):
    run.mkdir(parents=True)
    _write_json(run / "names.json", names)
    worker = Path(__file__).with_name("low_light_worker.py")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(threads))
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    t0 = perf_counter()
    with (run / "colmap.log").open("w") as log:
        status = subprocess.run(
            [str(python), "-I", str(worker), str(images), str(run), device, str(threads)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if status.returncode:
        raise RuntimeError(
            f"COLMAP {device} worker exited {status.returncode}; see {run / 'colmap.log'}"
        )
    wall = perf_counter() - t0
    result = json.loads((run / "result.json").read_text())
    result["seconds"]["wall"] = wall
    return result


def split_names(names: list[str], overlap: int, share: float) -> tuple[list[str], list[str]]:
    mid = round(len(names) * share)
    start, end = mid - overlap // 2, mid + (overlap + 1) // 2
    if not (0 < share < 1 and 6 <= overlap < len(names) and 0 < start < end < len(names)):
        raise ValueError("Choose at least six overlapping frames and nonempty exclusive sides")
    return names[:end], names[start:]


def _summary(result, dark):
    poses = result["poses"]
    keys = result["keypoints"]
    return {
        "registered": len(poses),
        "darkest_registered": len(poses.keys() & dark),
        "registered_any_component": len(result["all_registered"]),
        "darkest_registered_any_component": len(dark.intersection(result["all_registered"])),
        "median_darkest_keypoints": float(np.median([keys[n] for n in dark & keys.keys()]))
        if dark & keys.keys()
        else None,
        "median_keypoints": float(np.median(list(keys.values()))) if keys else None,
        "pairs_tested": result["pairs_tested"],
        "pairs_with_15_inliers": result["pairs_with_15_inliers"],
        "components": result["components"],
        "seconds": result["seconds"],
    }


def benchmark(
    capture: Path,
    output: Path,
    python: Path,
    overlap: int,
    threads: int,
    share: float,
    cpu_full: bool,
) -> None:
    frames = json.loads((capture / "frames.json").read_text())["frames"]
    names = [f["name"] for f in frames]
    gpu, cpu = split_names(names, overlap, share)
    if threads < 1:
        raise ValueError("--threads must be positive")
    dark = {f["name"] for f in sorted(frames, key=lambda f: f["median_luma"])[: len(frames) // 4]}
    report = {
        "capture": str(capture),
        "frame_count": len(names),
        "darkest_names": sorted(dark),
        "overlap": overlap,
        "gpu_count": len(gpu),
        "cpu_count": len(cpu),
        "threads": threads,
        "methods": {},
    }
    output.mkdir(parents=True, exist_ok=False)
    if cpu_full:
        result = _run(
            python, capture / "original", output / "original" / "full_cpu", names, "cpu", threads
        )
        report["original_full_cpu"] = _summary(result, dark)
        _write_json(output / "report.json", report)
        print("Finished original full CPU", flush=True)

    baseline = None
    for method in LOW_LIGHT_METHODS:
        images, folder = capture / method, output / method
        full = _run(python, images, folder / "full_gpu", names, "gpu", threads)
        print(f"Finished {method} full GPU", flush=True)
        if baseline is None:
            baseline = full["poses"]

        t0 = perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            left = pool.submit(_run, python, images, folder / "split_gpu", gpu, "gpu", threads)
            right = pool.submit(_run, python, images, folder / "split_cpu", cpu, "cpu", threads)
            gpu_result, cpu_result = left.result(), right.result()
        fit = align_poses(gpu_result["poses"], cpu_result["poses"])
        merged = (
            merge_poses(gpu_result["poses"], cpu_result["poses"], fit)
            if fit["status"] == "ok"
            else {}
        )
        if merged:
            _write_json(folder / "merged_poses.json", merged)
        split_seconds = perf_counter() - t0

        report["methods"][method] = {
            "full": _summary(full, dark),
            "gpu_subset": _summary(gpu_result, dark),
            "cpu_subset": _summary(cpu_result, dark),
            "overlap_fit": fit,
            "split_seconds": split_seconds,
            "speedup_vs_full_gpu": full["seconds"]["wall"] / split_seconds,
            "merged_registered": len(merged) if merged else None,
            "merged_darkest_registered": len(merged.keys() & dark) if merged else None,
            "vs_full_original": align_poses(baseline, full["poses"])
            if method != "original"
            else None,
            "merged_vs_full": align_poses(full["poses"], merged) if merged else None,
        }
        _write_json(output / "report.json", report)
        print(f"Finished {method} split ({fit['status']})", flush=True)
