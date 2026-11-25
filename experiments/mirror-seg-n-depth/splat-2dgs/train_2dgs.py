"""Run the existing WP2/WP3a experiment with the real gsplat 2DGS rasterizer."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "splat-adapter"))

import train_experiment
from renderer import render_2dgs
from spacegen.splat import train as trainer


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reuse-planar-from", type=Path, required=True)
    opts, remaining = parser.parse_known_args()
    source = opts.reuse_planar_from.resolve()
    source_record = json.loads((source / "experiment.json").read_text())
    source_planes = source / "depth" / "planar"
    if not (source_planes / "summary.json").is_file():
        raise ValueError("previous world-plane targets are unavailable")

    def reuse_planes(solution, train, depth, **_kwargs):
        dataset = Path(remaining[remaining.index("--dataset") + 1]).resolve()
        stems = [solution.image_paths[i].stem for i in train]
        if (
            dataset != Path(source_record["dataset"]).resolve()
            or stems != source_record["train_frames"]
        ):
            raise ValueError("cannot reuse plane targets with different dataset or training frames")
        destination = Path(depth) / "planar"
        if destination.exists():
            if destination.resolve() != source_planes:
                raise ValueError("existing planar targets do not match the recorded source")
        else:
            destination.symlink_to(source_planes, target_is_directory=True)
        print(f"Reusing verified matching WP3a plane targets: {source_planes}", flush=True)
        return json.loads((source_planes / "summary.json").read_text())

    original_render = trainer.render
    original_config = train_experiment.SplatConfig
    original_planar = train_experiment.planar_priors
    original_argv = sys.argv
    trainer.render = render_2dgs
    train_experiment.SplatConfig = lambda: replace(original_config(), needle_weight=0.0)
    train_experiment.planar_priors = reuse_planes
    sys.argv = [original_argv[0], *remaining]
    try:
        train_experiment.main()
        args = sys.argv
        output = Path(args[args.index("--output") + 1]).resolve()
        (output / "splat" / "renderer.json").write_text(
            json.dumps(
                {
                    "renderer": "gsplat.rasterization_2dgs",
                    "primitive": "2D Gaussian surfels",
                    "depth": "expected camera-axis Z in scene units",
                    "training": "project MCMC trainer with depth/normal priors, not official 2DGS training",
                    "needle_weight": 0.0,
                    "plane_targets_from": str(source_planes),
                    "rasterization_mode": "2DGS native; ignores 3D antialias-mode setting",
                    "ply": "requires a 2DGS-aware renderer; 3DGS viewers render differently",
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        trainer.render = original_render
        train_experiment.SplatConfig = original_config
        train_experiment.planar_priors = original_planar
        sys.argv = original_argv


if __name__ == "__main__":
    main()
