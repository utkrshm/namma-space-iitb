"""Time one COLMAP mapping run on an existing SfM database, on CPU or GPU.

  python bench_mapper.py --database D --images I --out O --device cpu|gpu
      [--mapper global|incremental] [--backend ceres|caspar] [--seed 0] [--dense-gpu-max N]

Runs with whichever pycolmap the calling interpreter has (the CPU wheel, pip's
pycolmap-cuda12, or the source build), so the same script measures every build. The database is
copied first,
so the source run is never touched. Writes <out>/sparse/0 (largest model) and <out>/timing.json.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pycolmap


def gpu_memory_sampler(samples, stop):
    while not stop.is_set():
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
        ).stdout.split(",")
        if len(out) == 2:
            samples.append((int(out[0]), int(out[1])))
        stop.wait(0.5)


def set_ba(ba, device, backend, dense_gpu_max=0):
    ba.ceres.use_gpu = device == "gpu"
    if dense_gpu_max:
        # Use Ceres' dense Schur solver on the GPU up to this many images (default 200).
        ba.ceres.max_num_images_direct_dense_gpu_solver = dense_gpu_max
        ba.ceres.max_num_images_direct_sparse_gpu_solver = max(dense_gpu_max + 1, 4000)
    if backend == "caspar":
        ba.backend = pycolmap.BundleAdjustmentBackend.CASPAR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--mapper", choices=["global", "incremental"], default="global")
    parser.add_argument("--backend", choices=["ceres", "caspar"], default="ceres")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dense-gpu-max", type=int, default=0)
    args = parser.parse_args()
    if args.device == "gpu" and not pycolmap.has_cuda:
        raise SystemExit("this pycolmap build has no CUDA")

    args.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=args.out))
    database = work / "database.db"
    shutil.copy(args.database, database)
    sparse = work / "sparse"
    sparse.mkdir()

    if args.mapper == "global":
        options = pycolmap.GlobalPipelineOptions()
        options.random_seed = args.seed
        mapper = options.mapper
        set_ba(mapper.bundle_adjustment, args.device, args.backend, args.dense_gpu_max)
        mapper.global_positioning.use_gpu = args.device == "gpu"
    else:
        options = pycolmap.IncrementalPipelineOptions()
        options.random_seed = args.seed
        options.ba_global_function_tolerance = 1e-6  # same as spacegen run_mapper
        options.ba_use_gpu = args.device == "gpu"

    samples, stop = [], threading.Event()
    sampler = threading.Thread(target=gpu_memory_sampler, args=(samples, stop), daemon=True)
    sampler.start()
    start = time.perf_counter()
    if args.mapper == "global":
        models = pycolmap.global_mapping(database, args.images, sparse, options)
    else:
        models = pycolmap.incremental_mapping(database, args.images, sparse, options)
    seconds = time.perf_counter() - start
    stop.set()
    sampler.join()

    ordered = sorted(models.values(), key=lambda m: m.num_reg_images(), reverse=True)
    target = args.out / "sparse" / "0"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    ordered[0].write(target)
    shutil.rmtree(work)
    timing = {
        "pycolmap": pycolmap.__version__,
        "cuda_build": pycolmap.has_cuda,
        "device": args.device,
        "mapper": args.mapper,
        "backend": args.backend,
        "dense_gpu_max": args.dense_gpu_max,
        "seed": args.seed,
        "seconds": seconds,
        "models": [m.num_reg_images() for m in ordered],
        "points": ordered[0].num_points3D(),
        "mean_reprojection_px": ordered[0].compute_mean_reprojection_error(),
        "gpu_memory_peak_mib": max((s[0] for s in samples), default=None),
        "gpu_util_mean_pct": sum(s[1] for s in samples) / len(samples) if samples else None,
    }
    (args.out / "timing.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
