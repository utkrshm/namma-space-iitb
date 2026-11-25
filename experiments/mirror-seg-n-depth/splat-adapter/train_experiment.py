"""Run frozen WP3a and trainer with experiment-only frozen WP2/SILICA priors.

Requires a finished prep_dataset.py manifest and an otherwise idle GPU. The
existing reconstruction and depth outputs are read-only; all plane targets,
trainer outputs, and links are created under a new run directory.
"""

import argparse
import json
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from cached_gsplat import ensure_extension
from prior_override import prior_class
from spacegen.config import SplatConfig
from spacegen.planar import planar_priors
from spacegen.scene_frame import SceneFrame
from spacegen.sfm.solve import Solution, load_solution
from spacegen.splat import train as trainer

ROOT = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/openings")
BASE = ROOT / "wp-baseline"
MVSA = ROOT / "reflective-splat-mvsa-train-only/depth/mvsa"
SIX = ROOT / "reflective-splat-mvsa-six-train-only/depth/mvsa"


def select_solution(solution, rows, dataset):
    """Keep prepared training frames and original held-out frames in source order."""
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate manifest IDs")
    selected, train, val = [], [], []
    for old, (path, frame) in enumerate(zip(solution.image_paths, solution.frames, strict=True)):
        row = by_id.get(path.stem)
        if row is None:
            continue
        heldout = frame["position"] % 8 == 0
        if row["split"] != ("holdout" if heldout else "train"):
            raise ValueError(f"invalid split: {path.stem}")
        if not heldout and row["status"] != "prepared":
            continue
        if not heldout and not (dataset / "priors" / f"{path.stem}.npz").is_file():
            raise ValueError(f"missing prior: {path.stem}")
        if not heldout and not (dataset / "images" / f"{path.stem}.png").is_file():
            raise ValueError(f"missing training image: {path.stem}")
        (val if heldout else train).append(len(selected))
        selected.append(old)
    if not train or not val:
        raise ValueError("both training and held-out cameras are required")

    mapping = {old: new for new, old in enumerate(selected)}
    train_set = set(train)
    views = [
        np.array(
            [
                mapping[int(v)]
                for v in observed
                if int(v) in mapping and mapping[int(v)] in train_set
            ],
            dtype=int,
        )
        for observed in solution.point_views
    ]
    keep = np.array([len(v) >= 2 for v in views])
    result = Solution(
        [solution.cameras[i] for i in selected],
        [solution.image_paths[i] for i in selected],
        solution.points[keep],
        solution.colors[keep],
        [v for v, accepted in zip(views, keep, strict=True) if accepted],
        [solution.frames[i] for i in selected],
    )
    if len(result.points) < 4:
        raise ValueError("not enough train-supported SfM points")
    return result, train, val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--resolution", type=int, default=250, choices=(250, 512))
    parser.add_argument("--max-gaussians", type=int, default=300000)
    parser.add_argument("--temporary-previews", action="store_true")
    parser.add_argument("--gpu-memory-fraction", type=float, default=1.0)
    parser.add_argument("--resume-existing", action="store_true")
    args = parser.parse_args()
    dataset, output = args.dataset.resolve(), args.output.resolve()
    if (
        not output.is_relative_to(ROOT.resolve())
        or args.steps < 1
        or args.max_gaussians < 1
        or not 0 < args.gpu_memory_fraction <= 1
    ):
        raise ValueError("output must be under outputs/openings and steps positive")
    import torch

    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    if output.exists() != args.resume_existing:
        raise ValueError("use --resume-existing only with an existing experiment")
    manifest = json.loads((dataset / "manifest.json").read_text())
    if manifest.get("rgb_grid", manifest["grid"]) != [args.resolution, args.resolution]:
        raise ValueError("dataset RGB grid does not match requested training resolution")
    original = load_solution(BASE / "sfm", BASE / "frames", min_points=0)
    solution, train, val = select_solution(original, manifest["frames"], dataset)
    config = replace(
        SplatConfig(),
        steps=args.steps,
        pose_refinement=False,
        max_long_side=args.resolution,
        max_gaussians=args.max_gaussians,
        planar_prior=True,
        planar_world=True,
        depth_fusion=True,
        mvs_seed_points=0,
        gap_seed_points=0,
        reflections=False,
        transient_views=0,
    )
    depth = output / "depth"
    stereo = depth / "mvsa"
    report = {
        "dataset": str(dataset),
        "config": asdict(config),
        "train_frames": [solution.image_paths[i].stem for i in train],
        "holdout_frames": [solution.image_paths[i].stem for i in val],
        "temporary_previews": args.temporary_previews,
        "gpu_memory_fraction": args.gpu_memory_fraction,
        "limitations": [
            "Held-out frames used in original SfM triangulation; not an independent evaluation.",
            "Held-out RGB is unmodified; metrics compare with original, not gray reflective targets.",
            "WP3a planes override WP2 outside reflective masks; reflective SILICA overrides planes.",
        ],
    }
    report = json.loads(json.dumps(report))
    if args.resume_existing:
        if json.loads((output / "experiment.json").read_text()) != report:
            raise ValueError("existing experiment configuration or frame split differs")
    else:
        output.mkdir(parents=True)
        stereo.mkdir(parents=True)
        (depth / "alignment.json").symlink_to((BASE / "depth/alignment.json").resolve())
        (depth / "metric").symlink_to((BASE / "depth/metric").resolve(), target_is_directory=True)
        for image in solution.image_paths:
            stem = image.stem
            (depth / f"{stem}.npy").symlink_to((BASE / "depth" / f"{stem}.npy").resolve())
            source = (
                SIX / f"{stem}.npy"
                if (SIX / f"{stem}.npy").is_file() and not (MVSA / f"{stem}.npy").is_file()
                else MVSA / f"{stem}.npy"
            )
            if source.is_file():
                (stereo / source.name).symlink_to(source.resolve())
        (output / "experiment.json").write_text(json.dumps(report, indent=2) + "\n")

    extension = ensure_extension()
    extension_path = output / "gsplat-extension.json"
    if extension_path.exists() and json.loads(extension_path.read_text()) != extension:
        raise ValueError("cached gsplat extension changed since the previous run")
    if not extension_path.exists():
        extension_path.write_text(json.dumps(extension, indent=2) + "\n")

    frame = SceneFrame.load(BASE / "scene_frame.json")
    planar_priors(solution, train, depth, device="cuda:0", world=True, frame=frame)
    image_paths = [
        dataset / "images" / f"{path.stem}.png" if i in set(train) else path
        for i, path in enumerate(solution.image_paths)
    ]
    original_priors = trainer.Priors
    original_evaluate = trainer.evaluate
    trainer.Priors = prior_class(original_priors, dataset / "priors")
    if args.temporary_previews:

        def evaluate_without_saved_previews(*a, **kw):
            with tempfile.TemporaryDirectory(prefix="splat-eval-") as folder:
                values = list(a)
                if len(values) > 6:
                    values[6] = Path(folder)
                else:
                    kw["output"] = Path(folder)
                return original_evaluate(*values, **kw)

        trainer.evaluate = evaluate_without_saved_previews
    try:
        trainer.train_splat(
            solution.cameras,
            image_paths,
            solution.points,
            solution.colors,
            output / "splat",
            config,
            depth_dir=depth,
            train_indices=train,
            val_indices=val,
        )
    finally:
        trainer.Priors = original_priors
        trainer.evaluate = original_evaluate


if __name__ == "__main__":
    main()
