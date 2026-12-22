"""Run one COLMAP solve in the selected Python environment (pycolmap 4.2)."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import pycolmap as colmap


def solve(
    images: Path,
    run: Path,
    use_gpu: bool,
    threads: int,
    snapshot_every: int = 0,
    sequential_overlap: int = 10,
) -> dict:
    if use_gpu and not colmap.has_cuda:
        raise RuntimeError("GPU solve requires a CUDA-enabled pycolmap build")

    names = json.loads((run / "names.json").read_text())
    db, sparse = run / "database.db", run / "sparse"
    sparse.mkdir()
    device = colmap.Device.cuda if use_gpu else colmap.Device.cpu
    reader = colmap.ImageReaderOptions(
        camera_model="SIMPLE_RADIAL", default_focal_length_factor=0.8
    )
    extract = colmap.FeatureExtractionOptions(
        max_image_size=1280,
        num_threads=threads,
        use_gpu=use_gpu,
        gpu_index="0",
    )
    extract.sift.max_num_features = 4096
    matching = colmap.FeatureMatchingOptions(num_threads=threads, use_gpu=use_gpu, gpu_index="0")
    pairing = colmap.SequentialPairingOptions(
        overlap=sequential_overlap, quadratic_overlap=False, num_threads=threads
    )
    mapper = colmap.IncrementalPipelineOptions(
        num_threads=threads,
        random_seed=0,
        ba_use_gpu=use_gpu,
        ba_gpu_index="0",
        max_num_models=4,
    )
    mapper.mapper.init_min_tri_angle = 8.0
    if snapshot_every:
        snapshots = run / "snapshots"
        snapshots.mkdir()
        mapper.snapshot_path = snapshots
        mapper.snapshot_frames_freq = snapshot_every

    t0 = perf_counter()
    colmap.extract_features(db, images, names, colmap.CameraMode.SINGLE, reader, extract, device)
    t1 = perf_counter()
    colmap.match_sequential(db, matching_options=matching, pairing_options=pairing, device=device)
    t2 = perf_counter()
    models = colmap.incremental_mapping(db, images, sparse, mapper)
    t3 = perf_counter()

    with colmap.Database.open(db) as database:
        keypoints = {
            i.name: database.num_keypoints_for_image(i.image_id) for i in database.read_all_images()
        }
        _, pair_inliers = database.read_two_view_geometry_num_inliers()

    poses, components, all_registered = {}, [], set()
    for model_id, model in sorted(models.items(), key=lambda pair: -pair[1].num_reg_images()):
        registered = model.reg_image_ids()
        all_registered.update(model.image(i).name for i in registered)
        components.append(
            {
                "model_id": model_id,
                "images": model.num_reg_images(),
                "points": model.num_points3D(),
                "reprojection_px": model.compute_mean_reprojection_error(),
            }
        )
        if poses:
            continue
        for image_id in registered:
            im = model.image(image_id)
            camera = model.camera(im.camera_id)
            poses[im.name] = {
                "center": im.projection_center().tolist(),
                "world_from_camera": im.cam_from_world().rotation.matrix().T.tolist(),
                "observations": im.num_points3D,
                "intrinsics": {
                    "model": camera.model_name,
                    "params": camera.params.tolist(),
                    "width": camera.width,
                    "height": camera.height,
                },
            }

    return {
        "device": "gpu" if use_gpu else "cpu",
        "pycolmap": colmap.__version__,
        "keypoints": keypoints,
        "pairs_tested": len(pair_inliers),
        "pairs_with_15_inliers": sum(n >= 15 for n in pair_inliers),
        "components": components,
        "all_registered": sorted(all_registered),
        "poses": poses,
        "seconds": {
            "extraction": t1 - t0,
            "matching": t2 - t1,
            "mapping": t3 - t2,
            "total": t3 - t0,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("device", choices=("cpu", "gpu"))
    parser.add_argument("threads", type=int)
    parser.add_argument("--snapshot-every", type=int, default=0)
    parser.add_argument("--sequential-overlap", type=int, default=10)
    args = parser.parse_args()
    report = solve(
        args.images,
        args.run,
        args.device == "gpu",
        args.threads,
        args.snapshot_every,
        args.sequential_overlap,
    )
    (args.run / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
