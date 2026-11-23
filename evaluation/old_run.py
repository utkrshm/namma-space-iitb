"""Run submitted R1 depth alignment and splat on the existing independent SfM.

Invoke in the R1 worktree with its locked environment. No reference depth is used.
"""

import json

import pycolmap
import torch
from paths import configured
from src.config import PipelineConfig
from src.depth import align_depth_maps
from src.splat import train_splat

from src.sfm import load_solution

BASE = configured("EVAL_OUT")
DATA = configured("EVAL_DATA")
OUT = BASE / "old_pipeline"


def main():
    model_path = BASE / "pose_conditioned/independent_exhaustive/0"
    model = pycolmap.Reconstruction(model_path)
    images = sorted((DATA / "images").glob("frame_*.jpg"))
    test = set((DATA / "test.txt").read_text().split())
    assert len(images) == 391 and len(test) == 38 and model.num_reg_images() == 296
    root = OUT / "input"
    (root / "frames").mkdir(parents=True, exist_ok=True)
    (root / "sfm/undistorted").mkdir(parents=True, exist_ok=True)
    for target, source in [
        (root / "sfm/undistorted/sparse", model_path),
        (root / "sfm/undistorted/images", DATA / "images"),
    ]:
        if not target.exists():
            target.symlink_to(source, target_is_directory=True)
    listing = {
        "source": str(DATA / "images"),
        "kind": "images",
        "fps": None,
        "frames": [
            {
                "name": p.name,
                "source_name": p.name,
                "index": i,
                "position": i,
                "timestamp_s": None,
                "width": 738,
                "height": 994,
                "source_to_image": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            }
            for i, p in enumerate(images)
        ],
    }
    (root / "frames/frames.json").write_text(json.dumps(listing, indent=1))
    solution = load_solution(root / "sfm", root / "frames")
    val = [i for i, p in enumerate(solution.image_paths) if p.stem in test]
    train = [i for i, p in enumerate(solution.image_paths) if p.stem not in test]
    assert len(train) + len(val) == len(solution.cameras) and val

    prior_source = BASE / "intermediates/relative_inverse_intermediate"
    prior = OUT / "depth"
    prior.mkdir(exist_ok=True)
    for path in solution.image_paths:
        source = prior_source / (path.stem + ".npy")
        assert source.is_file(), source
        target = prior / source.name
        if not target.exists():
            target.symlink_to(source)
    fits = align_depth_maps(solution, prior)
    config = PipelineConfig()
    provenance = {
        "r1_commit": "5814b19",
        "input_model": str(model_path),
        "model_images": model.num_reg_images(),
        "model_points": model.num_points3D(),
        "registered_after_r1_filter": len(solution.cameras),
        "train": [solution.cameras[i].name for i in train],
        "test": [solution.cameras[i].name for i in val],
        "test_without_camera": sorted(test - {p.stem for p in solution.image_paths}),
        "prior": str(prior_source),
        "prior_note": "existing real DA V2 Small inverse maps, half-resolution RGB inference, not original R1 quarter-resolution preprocessing; checkpoint identity not recovered",
        "depth_fits": len(fits),
        "config": config.to_dict(),
        "torch": torch.__version__,
        "pycolmap": pycolmap.__version__,
        "convention": "OpenCV world-to-camera; camera z and scene units; original pixels unchanged",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=1))
    print(
        "registered",
        len(solution.cameras),
        "train",
        len(train),
        "test",
        len(val),
        "fits",
        len(fits),
        flush=True,
    )
    print("start R1 splat training", flush=True)
    train_splat(
        solution.cameras,
        solution.image_paths,
        solution.points,
        solution.colors,
        OUT / "splat",
        config.splat,
        depth_dir=prior,
        train_indices=train,
        val_indices=val,
        device="cuda:0",
        log=lambda s: print(s, flush=True),
    )


if __name__ == "__main__":
    main()
