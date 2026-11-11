"""Step 1 of 2 for MVSAnywhere depth: write the job file a separate environment reads.

    uv run --no-sync python scripts/mvsanywhere_export.py RUN [--sources 7]

MVSAnywhere (Izquierdo et al., CVPR 2025; nianticlabs/mvsanywhere, non-commercial
licence) needs its own Python environment, so this pipeline only hands it a job:
``RUN/depth/mvsa_job.npz`` with, per image of the run's camera solve (capture order):

- ``paths``: undistorted image paths; ``stems``;
- ``k``: [N,4,4] intrinsics at the image's resolution, pixel-corner convention (gsplat
  and OpenCV warping: principal point + ½ from ours);
- ``world_from_camera``: [N,4,4] OpenCV camera axes, in a z-up world (the run's
  `scene_frame`, estimated here when the run has none yet) scaled to about metres
  (``metres_per_unit`` = 1.5 m / camera height): the network was trained on metric
  indoor scenes;
- ``sources``: [N,S] source images (best first, −1 = none), from `spacegen.mvs.choose_sources`;
- ``grid``: [2] (rows, columns) of the run's depth maps (``RUN/depth/<stem>.npy``).

`scripts/mvsanywhere_infer.py` (in the MVSAnywhere environment) writes the depth maps.
"""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from spacegen.config import MvsConfig
from spacegen.mvs import choose_sources
from spacegen.reslice import run_solution
from spacegen.scene_frame import estimate_frame

ASSUMED_CAMERA_HEIGHT_M = 1.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--sources", type=int, default=7)
    args = parser.parse_args()

    run = args.run.resolve()
    solution = run_solution(run)
    path = run / "scene_frame.json"
    if path.exists():
        frame = json.loads(path.read_text())
    else:  # a run stopped before the splat stage has no scene frame yet
        estimate = estimate_frame(solution.cameras, solution.points)
        frame = {
            "rotation": estimate.rotation,
            "origin": estimate.origin,
            "camera_height": estimate.camera_height,
        }
    rotation = np.asarray(frame["rotation"], dtype=np.float64)  # world → aligned (z up)
    origin = np.asarray(frame["origin"], dtype=np.float64)
    metres_per_unit = ASSUMED_CAMERA_HEIGHT_M / frame["camera_height"]

    config = dataclasses.replace(MvsConfig(), sources=args.sources)
    plan = choose_sources(solution.cameras, solution.point_views, solution.points, config)
    stems = [path.stem for path in solution.image_paths]
    grid = np.load(run / "depth" / f"{stems[0]}.npy").shape

    k = np.zeros((len(stems), 4, 4))
    poses = np.zeros((len(stems), 4, 4))
    sources = np.full((len(stems), args.sources), -1, dtype=np.int64)
    for index, camera in enumerate(solution.cameras):
        k[index, :3, :3] = camera.intrinsics
        k[index, :2, 2] += 0.5
        k[index, 3, 3] = 1
        to_world = camera.camera_to_world
        poses[index, :3, :3] = rotation @ to_world[:3, :3]
        poses[index, :3, 3] = metres_per_unit * rotation @ (to_world[:3, 3] - origin)
        poses[index, 3, 3] = 1
        chosen = plan[index][0][: args.sources]
        sources[index, : len(chosen)] = chosen

    np.savez(
        run / "depth" / "mvsa_job.npz",
        paths=np.array([str(p) for p in solution.image_paths]),
        stems=np.array(stems),
        k=k,
        world_from_camera=poses,
        sources=sources,
        grid=np.array(grid),
        metres_per_unit=metres_per_unit,
    )
    usable = int((sources[:, 1] >= 0).sum())
    print(f"{run / 'depth' / 'mvsa_job.npz'}: {len(stems)} images, {usable} with ≥ 2 sources")


if __name__ == "__main__":
    main()
