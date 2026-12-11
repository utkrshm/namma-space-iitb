"""Export an MVSA job and estimate a dense floor from an actual SfM run.

Run with the planes spacegen source on PYTHONPATH. Camera poses and depths stay
in the SfM gauge; MVSA's network receives a camera-height metric estimate only.
"""

import argparse
import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np
from spacegen.config import DepthConfig, MvsConfig
from spacegen.floor import dense_points
from spacegen.mvs import choose_sources
from spacegen.scene_frame import estimate_frame
from spacegen.sfm.solve import load_solution


def solution_for(run):
    return load_solution(run / "sfm", run / "frames", min_points=0, admission_policy="all_registered")


def estimate(solution, dense=None):
    return estimate_frame(
        solution.cameras, solution.points,
        tracks=np.array([len(views) for views in solution.point_views]), dense=dense,
    )


def depth_grid(image_shapes, downscale):
    """Return the common depth grid used by depth.read_rgb, rejecting mixed sizes."""
    shapes = {tuple(shape) for shape in image_shapes}
    if not shapes:
        raise ValueError("SfM solution has no registered images")
    if len(shapes) != 1:
        raise ValueError(f"registered image dimensions vary; MVSA requires one common grid: {sorted(shapes)}")
    if downscale < 1:
        raise ValueError("depth downscale must be a positive integer")
    height, width = next(iter(shapes))
    return max(1, round(height / downscale)), max(1, round(width / downscale))


def export(run, sources):
    solution = solution_for(run)
    frame = estimate(solution)
    unit = frame.metres_per_unit
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("SfM camera-height scale estimate is not positive and finite")
    if len({p.stem for p in solution.image_paths}) != len(solution.image_paths):
        raise ValueError("duplicate frame stems")
    image_shapes = []
    for camera, path in zip(solution.cameras, solution.image_paths, strict=True):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"cannot read undistorted registered image: {path}")
        if image.shape[1] != camera.width or image.shape[0] != camera.height:
            raise ValueError(f"image/camera dimensions differ for {path}: "
                             f"{image.shape[1]}x{image.shape[0]} vs {camera.width}x{camera.height}")
        image_shapes.append(image.shape[:2])
    grid = depth_grid(image_shapes, DepthConfig().downscale)
    plan = choose_sources(solution.cameras, solution.point_views, solution.points,
                          dataclasses.replace(MvsConfig(), sources=sources))
    n = len(solution.cameras)
    k = np.zeros((n, 4, 4))
    poses = np.zeros((n, 4, 4))
    selected = np.full((n, sources), -1, dtype=np.int64)
    for index, camera in enumerate(solution.cameras):
        k[index, :3, :3] = camera.intrinsics
        k[index, :2, 2] += 0.5
        k[index, 3, 3] = 1
        poses[index, :3, :3] = frame.rotation @ camera.camera_to_world[:3, :3]
        poses[index, :3, 3] = unit * frame.rotation @ (camera.centre - frame.origin)
        poses[index, 3, 3] = 1
        chosen = plan[index][0][:sources]
        selected[index, :len(chosen)] = chosen
    depth = run / "depth"
    depth.mkdir(parents=True, exist_ok=True)
    target = depth / "mvsa_job.npz"
    if target.exists() or (depth / "mvsa").exists():
        raise FileExistsError("MVSA job or output exists; preserve it or explicitly start a fresh run")
    np.savez(target, paths=np.array([str(p) for p in solution.image_paths]),
             stems=np.array([p.stem for p in solution.image_paths]), k=k,
             world_from_camera=poses, sources=selected, grid=np.array(grid), metres_per_unit=unit)
    (depth / "mvsa_bootstrap_frame.json").write_text(json.dumps(frame.to_dict(), indent=2) + "\n")
    print(f"{target}: {n} registered cameras, {(selected[:, 1] >= 0).sum()} with two sources; "
          f"metres/unit={unit:.6g} (estimated, not calibrated)")


def floor(run):
    solution = solution_for(run)
    depth = run / "depth"
    for image in solution.image_paths:
        source = depth / "mvsa" / f"{image.stem}.npy"
        if not source.is_file():
            raise FileNotFoundError(source)
    if (depth / "alignment.json").exists():
        raise ValueError("unexpected monocular alignment: refusing unverified floor depth provenance")
    dense = dense_points(run, solution)
    if dense is None or not len(dense):
        raise ValueError("no valid fresh MVSA points for floor estimation")
    frame = estimate(solution, dense)
    output = run / "scene_frame.json"
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(frame.to_dict(), indent=2) + "\n")
    print(f"{output}: floor_found={frame.floor_found}, dense_points={len(dense)}, "
          f"metres/unit={frame.metres_per_unit:.6g} (estimated)")
    if not frame.floor_found:
        print("WARNING: floor was not found; scene_frame contains the project's fallback estimate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("export", "floor"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--sources", type=int, default=7)
    args = parser.parse_args()
    if args.sources < 2:
        parser.error("at least two sources required")
    if args.stage == "export":
        export(args.run.resolve(), args.sources)
    else:
        floor(args.run.resolve())


if __name__ == "__main__":
    main()
