"""How well each depth source agrees with the SfM points every image observed.

    uv run --no-sync python scripts/depth_agreement.py RUN [--sheet N]

For each image: the SfM points it observes, projected to its depth grid, against
- ``mono``: the fitted monocular depth (``depth/<stem>.npy`` with ``alignment.json``),
- ``mvs``: spacegen's plane-sweep stereo (``depth/mvs``), where it measured,
- ``mvsa``: MVSAnywhere (``depth/mvsa``, `scripts/mvsanywhere_infer.py`), where present.

Prints, per source, the share of pixels it covers and the median and 90th-percentile
relative depth error at the SfM points it covers. SfM points are what the monocular fit
was made to match, so ``mono`` is optimistic there; stereo sources are not fitted to
them. ``--sheet N`` writes ``RUN/depth/agreement.jpg``: N images, photo | mono | mvs | mvsa.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from spacegen.reslice import run_solution


def mono_depth(run: Path, stem: str, fits: dict) -> np.ndarray | None:
    if stem not in fits:
        return None
    inverse = (
        fits[stem]["a"] * np.load(run / "depth" / f"{stem}.npy").astype(np.float32)
        + fits[stem]["b"]
    )
    return np.where(inverse > 0, 1 / np.maximum(inverse, 1e-9), 0.0)


def colour(depth: np.ndarray, low: float, high: float) -> np.ndarray:
    scaled = ((1 / np.maximum(depth, 1e-6) - 1 / high) / (1 / low - 1 / high)).clip(0, 1)
    image = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[depth <= 0] = 0
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--sheet", type=int, default=0)
    args = parser.parse_args()

    run = args.run.resolve()
    solution = run_solution(run)
    fits = json.loads((run / "depth" / "alignment.json").read_text())
    per_image: list[list[int]] = [[] for _ in solution.cameras]
    for point, views in enumerate(solution.point_views):
        for view in views:
            per_image[view].append(point)

    errors = {"mono": [], "mvs": [], "mvsa": []}
    coverage = {"mono": [], "mvs": [], "mvsa": []}
    tiles = []
    step = max(1, len(solution.cameras) // max(args.sheet, 1))
    for index, (camera, path) in enumerate(
        zip(solution.cameras, solution.image_paths, strict=True)
    ):
        stem = path.stem
        maps = {"mono": mono_depth(run, stem, fits)}
        for name in ("mvs", "mvsa"):
            file = run / "depth" / name / f"{stem}.npy"
            maps[name] = np.load(file).astype(np.float32) if file.exists() else None
        if maps["mono"] is None or len(per_image[index]) < 20:
            continue
        rows, columns = maps["mono"].shape
        small = camera.resized(columns, rows)
        points = solution.points[per_image[index]]
        local = points @ small.world_to_camera[:3, :3].T + small.world_to_camera[:3, 3]
        local = local[local[:, 2] > 0]
        u = np.round(
            local[:, 0] / local[:, 2] * small.intrinsics[0, 0] + small.intrinsics[0, 2]
        ).astype(int)
        v = np.round(
            local[:, 1] / local[:, 2] * small.intrinsics[1, 1] + small.intrinsics[1, 2]
        ).astype(int)
        inside = (u >= 0) & (u < columns) & (v >= 0) & (v < rows)
        u, v, z = u[inside], v[inside], local[inside, 2]
        for name, depth in maps.items():
            if depth is None:
                continue
            coverage[name].append(float((depth > 0).mean()))
            found = depth[v, u]
            valid = found > 0
            errors[name].append(np.abs(found[valid] - z[valid]) / z[valid])
        if args.sheet and index % step == 0 and len(tiles) < args.sheet:
            photo = cv2.resize(cv2.imread(str(path)), (columns, rows), interpolation=cv2.INTER_AREA)
            low, high = np.percentile(z, [2, 98])
            row = [photo] + [
                colour(maps[n], low * 0.7, high * 1.5)
                if maps[n] is not None
                else np.zeros_like(photo)
                for n in ("mono", "mvs", "mvsa")
            ]
            tiles.append(np.hstack(row))

    print(f"{'source':>6} {'images':>7} {'coverage':>9} {'median err':>11} {'p90 err':>8}")
    for name in errors:
        if not errors[name]:
            continue
        all_errors = np.concatenate(errors[name])
        print(
            f"{name:>6} {len(errors[name]):>7} {np.median(coverage[name]):>9.3f} "
            f"{np.median(all_errors):>11.4f} {np.percentile(all_errors, 90):>8.4f}"
        )
    if tiles:
        cv2.imwrite(str(run / "depth" / "agreement.jpg"), np.vstack(tiles))


if __name__ == "__main__":
    main()
