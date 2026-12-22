"""Two-block concurrent COLMAP mapping using one shared SpaceGen feature pass.

Run from ``spacegen/``: ``uv run python scripts/overlap_sfm.py FRAMES_DIR OUTPUT_DIR``.
The project interpreter builds identical full-image databases; isolated native-only workers
map each overlapping block with GLOMAP, one explicitly using GPU Ceres and one CPU Ceres.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np


def chunk_ranges(count: int, blocks: int = 2, overlap: int | None = None) -> list[tuple[int, int]]:
    if count < 3:
        raise ValueError("at least three frames are required")
    if blocks != 2:
        raise ValueError("this worker currently supports exactly two blocks")
    overlap = max(3, count // 10) if overlap is None else overlap
    if overlap < 1 or overlap >= count:
        raise ValueError("overlap must be positive and smaller than the frame count")
    midpoint = count // 2
    left_end = min(count, midpoint + (overlap + 1) // 2)
    right_start = max(0, midpoint - overlap // 2)
    return [(0, left_end), (right_start, count)]


def _database_worker(
    frames_dir: Path, cache: Path, output: Path, start: int, end: int, sequential_only: bool = False
):
    """Build a full, identically ordered database containing only this block's pairs."""
    from spacegen.config import SfmConfig
    from spacegen.sfm.mapping import build_database

    listing = json.loads((frames_dir / "frames.json").read_text())
    frames = listing["frames"]
    names = [frame["name"] for frame in frames]
    features = []
    for name in names:
        with np.load(cache / (Path(name).stem + ".npz")) as arrays:
            features.append({key: arrays[key] for key in arrays.files})
    with np.load(cache / "matches.npz") as arrays:
        global_matches = {tuple(map(int, key.split("-"))): arrays[key] for key in arrays.files}
    sequential = None
    if sequential_only:
        records = json.loads((cache / "pairs.json").read_text())
        sequential = {(row["i"], row["j"]) for row in records if row["kind"] == "sequential"}
    matches = {
        (i, j): values
        for (i, j), values in global_matches.items()
        if start <= i < end and start <= j < end and (sequential is None or (i, j) in sequential)
    }
    output.mkdir(parents=True, exist_ok=True)
    build_database(output, frames_dir / "images", frames, features, matches, SfmConfig())
    (output / "active_names.json").write_text(json.dumps(names[start:end]))


def _mapper_worker(
    database_dir: Path, images_dir: Path, output: Path, use_gpu: bool, mapper: str = "global"
):
    """Map without importing SpaceGen or its ML dependencies."""
    import pycolmap

    if use_gpu and not pycolmap.has_cuda:
        raise RuntimeError("Requested GPU mapper has no CUDA support")

    options = pycolmap.GlobalPipelineOptions()
    options.image_names = json.loads((database_dir / "active_names.json").read_text())
    options.num_threads = 8 if use_gpu else 12
    options.mapper.num_threads = options.num_threads
    options.random_seed = 0
    options.mapper.global_positioning.use_gpu = use_gpu
    options.mapper.global_positioning.gpu_index = "0" if use_gpu else "-1"
    options.mapper.bundle_adjustment.ceres.use_gpu = use_gpu
    options.mapper.bundle_adjustment.ceres.gpu_index = "0" if use_gpu else "-1"
    options.mapper.bundle_adjustment.ceres.auto_select_solver_type = True
    options.mapper.bundle_adjustment.ceres.solver_options.num_threads = options.num_threads
    options.mapper.ba_gpu_index = "0" if use_gpu else "-1"
    # Enforce rather than silently accept a pycolmap build that ignores requested settings.
    assert options.mapper.global_positioning.use_gpu is use_gpu
    assert options.mapper.bundle_adjustment.ceres.use_gpu is use_gpu
    database = database_dir / "database.db"
    output.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    if mapper == "incremental":
        incremental = pycolmap.IncrementalPipelineOptions(
            image_names=options.image_names,
            num_threads=options.num_threads,
            random_seed=0,
            ba_use_gpu=use_gpu,
            ba_gpu_index="0" if use_gpu else "-1",
            ba_local_max_num_iterations=15,
            ba_global_max_num_iterations=30,
            ba_global_frames_ratio=1.4,
            ba_global_points_ratio=1.5,
            ba_global_max_refinements=2,
            max_num_models=3,
            max_runtime_seconds=2100,
        )
        incremental.mapper.init_min_tri_angle = 8.0
        models = pycolmap.incremental_mapping(database, images_dir, output, incremental)
    else:
        models = pycolmap.global_mapping(database, images_dir, output, options)
    ordered = sorted(models.values(), key=lambda model: model.num_reg_images(), reverse=True)
    if not ordered:
        raise RuntimeError("GLOMAP produced no model")
    target = output / "0"
    target.mkdir(exist_ok=True)
    ordered[0].write(target)
    result = {
        "registered": ordered[0].num_reg_images(),
        "components": [model.num_reg_images() for model in ordered],
        "reprojection_px": ordered[0].compute_mean_reprojection_error(),
        "mapper_wall_s": perf_counter() - t0,
        "gpu_ceres_requested": use_gpu,
    }
    (output.parent / "mapper.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def _run_logged(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    with log_path.open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); see {log_path}")


def _pose_and_continuity_check(
    model_paths: list[Path], merged_path: Path, frames: list[dict]
) -> dict:
    """Measure overlap Sim(3) residual and reject discontinuous merged capture paths."""
    import pycolmap
    from scipy.spatial.distance import pdist
    from scipy.spatial.transform import Rotation

    from spacegen.sfm.solve import continuity

    models = [pycolmap.Reconstruction(path) for path in model_paths]
    centres = []
    for model in models:
        centres.append(
            {
                image.name: np.asarray(image.projection_center())
                for image in model.images.values()
                if image.has_pose
            }
        )
    shared = sorted(set(centres[0]) & set(centres[1]))
    if len(shared) < 6:
        return {
            "accepted": False,
            "reason": "fewer than six shared registered images",
            "shared_images": len(shared),
        }
    source = np.stack([centres[0][name] for name in shared])
    target = np.stack([centres[1][name] for name in shared])
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    source_zero, target_zero = source - source_mean, target - target_mean
    ids = [{image.name: image.image_id for image in model.images.values()} for model in models]
    if any(ids[0][n] != ids[1][n] for n in shared):
        return {"accepted": False, "reason": "overlapping frame IDs differ"}
    axes = [
        np.stack([m.image(ids[i][n]).cam_from_world().rotation.matrix().T for n in shared])
        for i, m in enumerate(models)
    ]
    relative = axes[1] @ axes[0].transpose(0, 2, 1)
    rotation = Rotation.from_matrix(relative).mean().as_matrix()
    rotated = source_zero @ rotation.T
    scale = float(np.sum(rotated * target_zero) / max(np.sum(source_zero**2), 1e-12))
    aligned = scale * rotated + target_mean
    distances = np.linalg.norm(aligned - target, axis=1)
    angles = Rotation.from_matrix(relative @ rotation.T).magnitude() * 180 / np.pi
    span = float(np.percentile(pdist(target), 75))
    distance_p90 = float(np.percentile(distances, 90))
    angle_p90 = float(np.percentile(angles, 90))

    merged = pycolmap.Reconstruction(merged_path)
    by_name = {image.name: image for image in merged.images.values() if image.has_pose}
    expected = centres[0].keys() | centres[1].keys()
    continuity_report = continuity(merged, frames)
    coverage = len(by_name) / len(frames)
    continuity_ok = not (continuity_report["jumps"] or continuity_report["isolated"])
    residual_ok = scale > 0 and span > 1e-8 and distance_p90 <= 0.05 * span and angle_p90 <= 5
    complete_merge = by_name.keys() == expected
    return {
        "accepted": bool(residual_ok and continuity_ok and complete_merge and coverage >= 0.9),
        "shared_images": len(shared),
        "overlap_center_p90_percent_span": 100 * distance_p90 / max(span, 1e-12),
        "overlap_rotation_p90_degrees": angle_p90,
        "registered": len(by_name),
        "registered_fraction": coverage,
        "block_registered": [len(c) for c in centres],
        "complete_merge": complete_merge,
        "mean_reprojection_px": merged.compute_mean_reprojection_error(),
        "continuity": continuity_report,
        "residual_ok": residual_ok,
        "continuity_ok": continuity_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument(
        "--gpu-python", type=Path, default=Path.home() / "micromamba/envs/colmap-build/bin/python"
    )
    parser.add_argument(
        "--colmap", type=Path, default=Path.home() / "micromamba/envs/colmap-build/bin/colmap"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sequential-only", action="store_true")
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--mapper", choices=("global", "incremental"), default="global")
    parser.add_argument("--database-cache", type=Path)
    parser.add_argument(
        "--no-merge", action="store_true", help="Keep the solved blocks independent"
    )
    args = parser.parse_args()
    frames_dir, output = args.frames_dir.resolve(), args.output_dir.resolve()
    listing = json.loads((frames_dir / "frames.json").read_text())
    frames = listing["frames"]
    ranges = chunk_ranges(len(frames), overlap=args.overlap)
    output.mkdir(parents=True, exist_ok=True)
    cache = args.feature_cache.resolve() if args.feature_cache else output / "features"

    from spacegen.config import SfmConfig
    from spacegen.sfm.features import (
        build_pairs,
        extract_features,
        global_descriptors,
        load_features,
        match_pairs,
    )

    config = SfmConfig()
    names = [frame["name"] for frame in frames]
    t0 = perf_counter()
    extract_features(frames_dir / "images", names, cache, config, args.device)
    t1 = perf_counter()
    features = load_features(cache, names)
    if args.sequential_only and not args.feature_cache:
        pairs = [
            (i, j, "sequential")
            for i in range(len(names))
            for j in range(i + 1, min(len(names), i + 1 + config.sequential_window))
        ]
    else:
        descriptors = global_descriptors(frames_dir / "images", names, cache, config, args.device)
        pairs = build_pairs(descriptors, config)
    t2 = perf_counter()
    _, records = match_pairs(cache, features, pairs, config, args.device)
    t3 = perf_counter()
    loops = [record for record in records if record["kind"] == "retrieval" and record["accepted"]]

    # Build both databases using project Python first, including every image in exactly
    # the same order; only pair verification differs. Thus shared image IDs stay stable.
    script = str(Path(__file__).resolve())
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(Path(__file__).resolve().parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
    db_dirs = []
    for index, (start, end) in enumerate(ranges):
        if args.database_cache:
            db_dir = args.database_cache.resolve() / f"block_{index}" / "database"
            cached_names = json.loads((db_dir / "active_names.json").read_text())
            if cached_names != names[start:end]:
                raise ValueError(f"Cached database does not match block {index}")
            db_dirs.append(db_dir)
            continue
        db_dir = output / f"block_{index}" / "database"
        _run_logged(
            [
                sys.executable,
                script,
                "--database-worker",
                str(frames_dir),
                str(cache),
                str(db_dir),
                str(start),
                str(end),
                str(args.sequential_only),
            ],
            output / f"block_{index}.database.log",
            env,
        )
        db_dirs.append(db_dir)

    gpu_python = args.gpu_python.resolve()
    if not gpu_python.is_file():
        raise FileNotFoundError(f"CUDA pycolmap interpreter not found: {gpu_python}")
    # Probe imports before mapping and ensure this worker does not need SpaceGen installed.
    gpu_probe = (
        "import pycolmap; o=pycolmap.GlobalPipelineOptions(); "
        "o.mapper.bundle_adjustment.ceres.use_gpu=True; "
        "o.mapper.bundle_adjustment.ceres.gpu_index='0'; "
        "assert o.todict()['mapper']['bundle_adjustment']['ceres']['use_gpu']"
    )
    _run_logged(
        [str(gpu_python), "-c", "import pycolmap; print(pycolmap.__version__); " + gpu_probe],
        output / "micromamba_preflight.log",
        os.environ.copy(),
    )

    workers = []
    mapping_start = perf_counter()
    for index, db_dir in enumerate(db_dirs):
        use_gpu = index == 0
        interpreter = str(gpu_python if use_gpu else Path(sys.executable))
        worker_env = env.copy()
        if not use_gpu:
            worker_env["CUDA_VISIBLE_DEVICES"] = ""
        command = [
            interpreter,
            script,
            "--mapper-worker",
            str(db_dir),
            str(frames_dir / "images"),
            str(output / f"block_{index}" / "sparse"),
            str(use_gpu),
            args.mapper,
        ]
        log = (output / f"block_{index}.mapper.log").open("w")
        workers.append(
            (
                index,
                subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=worker_env),
                log,
            )
        )
    statuses = []
    for _index, process, log in workers:
        status = process.wait()
        log.close()
        statuses.append(status)
    if any(statuses):
        raise RuntimeError(
            f"Mapper process failures {statuses}; see per-block mapper logs in {output}"
        )
    mapping_wall = perf_counter() - mapping_start

    # Native model_merger aligns the models and reconciles their existing point tracks.
    merger = args.colmap.resolve()
    merge_dir = output / "merged"
    merge_dir.mkdir(exist_ok=True)
    merged_ok = False
    merge_error = None
    if args.no_merge:
        pass
    elif merger.is_file():
        process = subprocess.run(
            [
                str(merger),
                "model_merger",
                "--input_path1",
                str(output / "block_0/sparse/0"),
                "--input_path2",
                str(output / "block_1/sparse/0"),
                "--output_path",
                str(merge_dir),
                "--max_reproj_error",
                "6",
            ],
            capture_output=True,
            text=True,
        )
        (output / "merge.log").write_text(process.stdout + process.stderr)
        merged_ok = process.returncode == 0 and (merge_dir / "images.bin").exists()
        if not merged_ok:
            merge_error = process.stderr[-4000:]
    else:
        merge_error = f"COLMAP binary not found: {merger}"

    pose_check = None
    if merged_ok:
        try:
            pose_check = _pose_and_continuity_check(
                [output / "block_0/sparse/0", output / "block_1/sparse/0"], merge_dir, frames
            )
        except Exception as error:
            pose_check = {"accepted": False, "reason": f"validation failed: {error}"}
    accepted = bool(merged_ok and pose_check and pose_check.get("accepted"))
    report = {
        "frames": len(frames),
        "blocks": [
            {
                "start": start,
                "end": end,
                "mapper": args.mapper,
                "gpu_ceres": index == 0,
                "database": str(db_dirs[index]),
                **json.loads((output / f"block_{index}" / "mapper.json").read_text()),
            }
            for index, (start, end) in enumerate(ranges)
        ],
        "retrieval_loops_epipolar_planarity_gated": len(loops),
        "retrieval_loops_used": not args.sequential_only,
        "timings_s": {
            "aliked": t1 - t0,
            "retrieval_preparation": t2 - t1,
            "lightglue": t3 - t2,
            "verification_and_setup": mapping_start - t3,
            "parallel_mapping": mapping_wall,
            "total": perf_counter() - t0,
        },
        "merge": {
            "status": "held" if args.no_merge else "accepted" if accepted else "rejected",
            "path": str(merge_dir) if accepted else None,
            "error": merge_error,
            "pose_and_continuity_check": pose_check,
            "accepted": accepted,
        },
        "logs": [str(output / f"block_{i}.mapper.log") for i in range(2)],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(output / "report.json")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--database-worker":
        _, _, frames, cache, output, start, end, sequential_only = sys.argv
        _database_worker(
            Path(frames), Path(cache), Path(output), int(start), int(end), sequential_only == "True"
        )
    elif len(sys.argv) > 1 and sys.argv[1] == "--mapper-worker":
        _, _, database, images, output, use_gpu, mapper = sys.argv
        _mapper_worker(Path(database), Path(images), Path(output), use_gpu == "True", mapper)
    else:
        main()
