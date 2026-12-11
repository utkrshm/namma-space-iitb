"""Train normal 3DGS on a fresh all-registered SfM solve.

Handoff: --run contains sfm/, frames/, depth/ and scene_frame.json. --dataset
contains manifest.json, images/<stem>.png and priors/<stem>.npz in the existing
splat-adapter format. run/depth/<stem>.npy is raw DA2 relative inverse depth;
alignment.json maps it to SfM inverse depth as a * DA2 + b. run/depth/mvsa
and NPZ wp2_depth/depth are camera-axis Z in fresh SfM units, not metres.
The fit may be absent when precomputed WP2 supplies usable depth. WP3a world
planes only cover frames with a DA2 fit; other frames retain WP2/SILICA targets.
No conversion is performed here. Manifest rows are
{id, split: train|holdout, status: prepared|...}; position % 8 == 0 is holdout.
RGB is the undistorted original with only reflective pixels modified; held-out
images remain original. Grids must represent the same undistorted camera field.

Use PYTHONPATH=/home/utkarsh/r2-wt/planes/spacegen/src and the shared project
environment. --manifest can instead read run_dir, dataset_dir, output_dir from
the orchestration manifest. --validate-only does not use CUDA or write output.
"""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

ADAPTER = Path(__file__).resolve().parent.parent / "splat-adapter"
PLANES = Path("/home/utkarsh/r2-wt/planes/spacegen/src").resolve()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_solution(solution, rows, dataset, *, allow_unprepared=False):
    import numpy as np
    from spacegen.sfm.solve import Solution

    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate dataset IDs")
    ids = [p.stem for p in solution.image_paths]
    if len(set(ids)) != len(ids) or set(by_id) != set(ids):
        raise ValueError("manifest must contain every registered frame exactly once")
    failed = [
        {"id": path.stem, "status": by_id[path.stem].get("status", "missing status")}
        for path, frame in zip(solution.image_paths, solution.frames, strict=True)
        if frame["position"] % 8 != 0 and by_id[path.stem].get("status") != "prepared"
    ]
    if failed and not allow_unprepared:
        raise ValueError("unprepared registered training frames: " + json.dumps(failed))
    selected, train, val = [], [], []
    for old, (path, frame) in enumerate(zip(solution.image_paths, solution.frames, strict=True)):
        row = by_id[path.stem]
        heldout = frame["position"] % 8 == 0
        if row["split"] != ("holdout" if heldout else "train"):
            raise ValueError(f"split mismatch: {path.stem}")
        if not heldout and row.get("status") != "prepared":
            continue
        if not heldout:
            for folder, suffix in (("images", ".png"), ("priors", ".npz")):
                if not (dataset / folder / (path.stem + suffix)).is_file():
                    raise FileNotFoundError(dataset / folder / (path.stem + suffix))
        (val if heldout else train).append(len(selected))
        selected.append(old)
    if not train or not val:
        raise ValueError("both training and held-out frames are required")

    mapping = {old: new for new, old in enumerate(selected)}
    train_set = set(train)
    views = [np.array([mapping[int(v)] for v in obs if int(v) in mapping
                       and mapping[int(v)] in train_set], dtype=int)
             for obs in solution.point_views]
    keep = np.array([len(v) >= 2 for v in views], dtype=bool)
    result = Solution([solution.cameras[i] for i in selected],
                      [solution.image_paths[i] for i in selected], solution.points[keep],
                      solution.colors[keep], [v for v, k in zip(views, keep, strict=True) if k],
                      [solution.frames[i] for i in selected])
    if len(result.points) < 4:
        raise ValueError("fewer than four train-supported SfM seeds")
    return result, train, val


def validate_inputs(run, dataset, solution, train, manifest):
    import cv2
    import numpy as np

    grid = manifest["grid"]
    if len(grid) != 2 or min(grid) < 1:
        raise ValueError("invalid prior grid [height, width]")
    depth = run / "depth"
    fits = json.loads((depth / "alignment.json").read_text())
    missing_fit = []
    for i in train:
        stem = solution.image_paths[i].stem
        mono = np.load(depth / f"{stem}.npy", mmap_mode="r", allow_pickle=False)
        if tuple(mono.shape) != tuple(grid):
            raise ValueError(f"{stem}: mismatched mono grid")
        fit = fits.get(stem)
        if stem in fits and (not isinstance(fit, dict) or any(
            key not in fit or not isinstance(fit[key], (int, float)) or not np.isfinite(fit[key])
            for key in ("a", "b")
        )):
            raise ValueError(f"{stem}: invalid DA2 affine inverse-depth alignment")
        with np.load(dataset / "priors" / f"{stem}.npz", allow_pickle=False) as prior:
            for key in ("wp2_depth", "wp2_confidence", "wp2_stereo", "mask", "depth"):
                if prior[key].shape != tuple(grid):
                    raise ValueError(f"{stem}: {key} grid mismatch")
            if prior["mask"].dtype != np.bool_ or prior["wp2_stereo"].dtype != np.bool_:
                raise ValueError(f"{stem}: masks must be boolean")
            confidence = prior["wp2_confidence"]
            if not np.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
                raise ValueError(f"{stem}: invalid confidence")
            if stem not in fits:
                wp2 = prior["wp2_depth"]
                mask = prior["mask"]
                usable = ~mask & np.isfinite(wp2) & (wp2 > 0) & (confidence > 0)
                if not usable.any():
                    raise ValueError(f"{stem}: no DA2 fit and no usable unmasked WP2 depth")
                missing_fit.append(stem)
        rgb = cv2.imread(str(dataset / "images" / f"{stem}.png"))
        if rgb is None or max(rgb.shape[:2]) != 512:
            raise ValueError(f"{stem}: prepared RGB must have long side 512")
        camera = solution.cameras[i]
        if abs(rgb.shape[1] / rgb.shape[0] - camera.width / camera.height) > 0.01:
            raise ValueError(f"{stem}: prepared RGB aspect differs from undistorted camera")
    return missing_fit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path, help="orchestrator JSON with run_dir, dataset_dir, output_dir")
    parser.add_argument("--prior-units", required=True, choices=["sfm"], help="assert NPZ and MVSA camera-Z depth use fresh SfM units (raw DA2 is relative inverse depth)")
    parser.add_argument("--allow-unprepared", action="store_true", help="explicitly exclude unprepared registered training frames; retain all holdouts")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.manifest:
        handoff = json.loads(args.manifest.read_text())
        run = args.run or Path(handoff["run_dir"])
        dataset = args.dataset or Path(handoff["dataset_dir"])
        output = args.output or Path(handoff["output_dir"])
    else:
        if not all((args.run, args.dataset, args.output)):
            parser.error("provide --run, --dataset and --output, or --manifest")
        run, dataset, output = args.run, args.dataset, args.output
    run, dataset, output = (p.resolve() for p in (run, dataset, output))
    if output.exists() or output == run or run.is_relative_to(output) or dataset.is_relative_to(output):
        raise ValueError("output must be a new directory and not an ancestor of inputs")

    import numpy as np
    from spacegen.config import SplatConfig
    from spacegen.scene_frame import SceneFrame
    from spacegen.sfm.solve import load_solution

    import spacegen

    if not Path(spacegen.__file__).resolve().is_relative_to(PLANES):
        raise RuntimeError(f"wrong spacegen checkout: {spacegen.__file__}; expected {PLANES}")
    manifest = json.loads((dataset / "manifest.json").read_text())
    original = load_solution(run / "sfm", run / "frames", min_points=0, admission_policy="all_registered")
    solution, train, val = select_solution(original, manifest["frames"], dataset,
                                           allow_unprepared=args.allow_unprepared)
    frame = SceneFrame.load(run / "scene_frame.json")
    if not np.isfinite(frame.metres_per_unit) or frame.metres_per_unit <= 0:
        raise ValueError("invalid fresh scene scale")
    missing_fit = validate_inputs(run, dataset, solution, train, manifest)
    config = replace(SplatConfig(), steps=30000, max_long_side=512, max_gaussians=1500000,
                     pose_refinement=False, planar_prior=True, planar_world=True, depth_fusion=True,
                     mvs_seed_points=0, gap_seed_points=0, reflections=False, transient_views=0)
    if len(solution.points) > config.max_gaussians:
        raise ValueError("SfM seed count exceeds Gaussian cap")
    report = {"run": str(run), "dataset": str(dataset), "dataset_manifest_sha256": digest(dataset / "manifest.json"),
              "scene_frame_sha256": digest(run / "scene_frame.json"), "metres_per_unit": frame.metres_per_unit,
              "prior_units": "sfm", "config": asdict(config), "registered": len(original.cameras),
              "wp3a_ineligible_no_da2_fit": missing_fit,
              "allow_unprepared": args.allow_unprepared,
              "excluded_training_frames": [
                  {"id": row["id"], "status": row.get("status", "missing status")}
                  for row in manifest["frames"]
                  if row["split"] == "train" and row.get("status") != "prepared"
              ],
              "train": [solution.image_paths[i].stem for i in train],
              "holdout": [solution.image_paths[i].stem for i in val], "seed_points": len(solution.points),
              "limitations": ["Holdout cameras participated in SfM; validation is not independent geometry.",
                              "Holdout RGB is original; training RGB has modified reflective pixels.",
                              "SfM seeds require two training observations but may contain reflected geometry.",
                              "WP3a world planes exclude frames without DA2 fits; WP2/SILICA still supervise them.",
                              "CUDA kernels may be nondeterministic despite the configured seed."]}
    print(json.dumps(report, indent=2), flush=True)
    if args.validate_only:
        return

    sys.path.insert(0, str(ADAPTER))
    import torch
    from cached_gsplat import ensure_extension
    from prior_override import prior_class
    from spacegen.planar import planar_priors
    from spacegen.splat import train as trainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    extension = ensure_extension()
    output.mkdir(parents=True)
    depth = output / "depth"
    depth.mkdir()
    for source in (run / "depth").iterdir():
        if source.name not in ("planar", "planar_labels"):
            (depth / source.name).symlink_to(source.resolve(), target_is_directory=source.is_dir())
    report["gsplat_extension"] = extension
    report["cuda_device"] = torch.cuda.get_device_name(0)
    report["python"] = sys.version
    report["pythonpath"] = os.environ.get("PYTHONPATH", "")
    (output / "experiment.json").write_text(json.dumps(report, indent=2) + "\n")
    if len(missing_fit) == len(train):
        print("WP3a skipped: no training frame has a DA2 fit; using WP2/SILICA only", flush=True)
    else:
        summary = planar_priors(solution, train, depth, device="cuda:0", world=True, frame=frame)
        if not summary.get("frames"):
            raise RuntimeError("WP3a produced no plane targets")
    train_set = set(train)
    paths = [dataset / "images" / f"{p.stem}.png" if i in train_set else p
             for i, p in enumerate(solution.image_paths)]
    original_priors = trainer.Priors
    trainer.Priors = prior_class(original_priors, dataset / "priors")
    try:
        trainer.train_splat(solution.cameras, paths, solution.points, solution.colors, output / "splat",
                            config, depth_dir=depth, train_indices=train, val_indices=val)
    finally:
        trainer.Priors = original_priors


if __name__ == "__main__":
    main()
