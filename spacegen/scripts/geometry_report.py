"""Compare A/B arms on geometry: depth against SfM, flat walls, holes off the path.

    uv run --no-sync python scripts/geometry_report.py RUN ARM [ARM ...] [--shift 0.3]

Held-out PSNR shows whether the filmed views are reproduced, not whether walls are
straight. On every held-out view (rendered at ``--long-side``) of each arm:

- ``sfm_err``: median relative error of the rendered depth at the SfM points that image
  observes (textured surfaces; independent of any depth network);
- ``bump``: flatness of walls, floors and ceilings. The photo is segmented (Mask2Former,
  ADE20K ``wall``/``floor``/``ceiling``, cached in ``RUN/exp/geometry_labels``); in each
  region over 3% of the image, one plane is fitted (RANSAC, `spacegen.planar.fit_planes`)
  to the rendered depth, and ``bump`` is the median distance of the region's points to
  it divided by their median depth (0 = perfectly flat). Median over regions;
- ``holes``: share of pixels with alpha < 0.5 in views stepped ``--shift`` camera heights
  left and right of each held-out camera (no photo exists there).

Writes ``RUN/exp/geometry_report.json`` and ``RUN/exp/geometry_sheet.jpg`` (per sampled
view: photo, then per arm the rendered normals and a stepped view).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from spacegen.audit import _image_path
from spacegen.depth import depth_normals, read_rgb
from spacegen.planar import PLANAR, fit_planes
from spacegen.reflectors import SEGMENTER
from spacegen.reslice import run_solution
from spacegen.scene_frame import estimate_frame
from spacegen.splat import load_cameras, load_ply, render_camera


class Segmenter:
    def __init__(self, device):
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.processor = AutoImageProcessor.from_pretrained(SEGMENTER)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(SEGMENTER)
        self.model = model.to(device, torch.float16).eval()
        self.device = device
        names = {i: n.split(",")[0].strip() for i, n in model.config.id2label.items()}
        self.wanted = [i for i, n in names.items() if n in PLANAR]

    @torch.no_grad()
    def labels(self, path: Path, rows: int, columns: int) -> np.ndarray:
        rgb = read_rgb(path, 640)
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        result = self.model(pixel_values=inputs["pixel_values"].to(torch.float16))
        labels = self.processor.post_process_semantic_segmentation(
            result, target_sizes=[(rows, columns)]
        )[0]
        return labels.cpu().numpy()


def bumpiness(depth: np.ndarray, alpha: np.ndarray, labels, wanted, k, rng) -> list[float]:
    rows, columns = depth.shape
    ys, xs = np.mgrid[0:rows, 0:columns]
    rays = np.stack(((xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], np.ones(depth.shape)), -1)
    values = []
    for label in wanted:
        count, parts = cv2.connectedComponents((labels == label).astype(np.uint8))
        for part in range(1, count):
            region = (parts == part) & (alpha > 0.5) & (depth > 0)
            if region.mean() < 0.03:
                continue
            points = rays[region] * depth[region][:, None]
            found = fit_planes(points, 0.01, rng, planes=1)
            if not found:
                continue
            normal, offset, _ = found[0]
            distance = np.abs(points @ normal + offset)
            values.append(float(np.median(distance) / np.median(depth[region])))
    return values


def normal_image(depth: torch.Tensor, k: np.ndarray) -> np.ndarray:
    normals = depth_normals(depth, torch.tensor(k, dtype=depth.dtype, device=depth.device))
    return np.ascontiguousarray(
        ((normals * 0.5 + 0.5).clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1]
    )


def to_uint8(image: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray((image.clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1])


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("arms", nargs="+")
    parser.add_argument("--shift", type=float, default=0.3)
    parser.add_argument("--long-side", type=int, default=480)
    parser.add_argument("--sheet", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    run = args.run.resolve()
    solution = run_solution(run)
    by_name = {p.stem: i for i, p in enumerate(solution.image_paths)}
    observed: list[list[int]] = [[] for _ in solution.cameras]
    for point, views in enumerate(solution.point_views):
        for view in views:
            observed[view].append(point)
    frame = estimate_frame(solution.cameras, solution.points)
    up, height_unit = frame.up, frame.camera_height
    label_dir = run / "exp" / "geometry_labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    segmenter = None
    rng = np.random.default_rng(0)

    report, sheet_rows = {}, {}
    for arm in args.arms:
        folder = run if arm == "." else run / "exp" / arm
        model = load_ply(folder / "splat" / "scene.ply", args.device)
        cameras, splits = load_cameras(folder / "splat" / "cameras.json")
        val = [i for i, s in enumerate(splits) if s == "val"]
        errors, bumps, holes = [], [], []
        sample = set(val[:: max(1, len(val) // max(args.sheet, 1))][: args.sheet])
        for index in val:
            camera = cameras[index]
            scale = args.long_side / max(camera.width, camera.height)
            small = camera.resized(round(camera.width * scale), round(camera.height * scale))
            _, depth, alpha, _ = render_camera(model, small)
            depth_np, alpha_np = depth.cpu().numpy(), alpha.cpu().numpy()
            k = small.intrinsics

            stem = Path(camera.name).stem
            if stem in by_name and len(observed[by_name[stem]]) >= 20:
                points = solution.points[observed[by_name[stem]]]
                local = points @ small.world_to_camera[:3, :3].T + small.world_to_camera[:3, 3]
                local = local[local[:, 2] > 0]
                u = np.round(local[:, 0] / local[:, 2] * k[0, 0] + k[0, 2]).astype(int)
                v = np.round(local[:, 1] / local[:, 2] * k[1, 1] + k[1, 2]).astype(int)
                inside = (u >= 0) & (u < small.width) & (v >= 0) & (v < small.height)
                z, found = local[inside, 2], depth_np[v[inside], u[inside]]
                valid = (found > 0) & (alpha_np[v[inside], u[inside]] > 0.5)
                errors.append(np.abs(found[valid] - z[valid]) / z[valid])

            label_path = label_dir / f"{stem}_{small.height}x{small.width}.npy"
            if label_path.exists():
                labels = np.load(label_path)
            else:
                segmenter = segmenter or Segmenter(args.device)
                labels = segmenter.labels(_image_path(run, camera.name), small.height, small.width)
                np.save(label_path, labels.astype(np.int16))
            wanted = segmenter.wanted if segmenter else _wanted()
            bumps += bumpiness(depth_np, alpha_np, labels, wanted, k, rng)

            pose = small.camera_to_world
            right = pose[:3, 0] - (pose[:3, 0] @ up) * up
            right /= max(np.linalg.norm(right), 1e-9)
            stepped = None
            for sign in (-1, 1):
                moved = pose.copy()
                moved[:3, 3] += sign * right * args.shift * height_unit
                rgb, _, moved_alpha, _ = render_camera(model, small.moved(np.linalg.inv(moved)))
                holes.append(float((moved_alpha < 0.5).float().mean()))
                stepped = rgb if stepped is None else stepped
            if index in sample:
                sheet_rows.setdefault(index, [])
                if arm == args.arms[0]:
                    photo = cv2.imread(str(_image_path(run, camera.name)))
                    sheet_rows[index].append(cv2.resize(photo, (small.width, small.height)))
                tile = normal_image(depth, k)
                cv2.putText(tile, arm, (6, 20), 0, 0.6, (0, 0, 0), 4)
                cv2.putText(tile, arm, (6, 20), 0, 0.6, (255, 255, 255), 2)
                sheet_rows[index] += [tile, to_uint8(stepped)]
        all_errors = np.concatenate(errors) if errors else np.zeros(0)
        report[arm] = {
            "views": len(val),
            "sfm_err": float(np.median(all_errors)) if len(all_errors) else None,
            "sfm_err_p90": float(np.percentile(all_errors, 90)) if len(all_errors) else None,
            "bump": float(np.median(bumps)) if bumps else None,
            "regions": len(bumps),
            "holes": float(np.mean(holes)) if holes else None,
        }
        del model
        torch.cuda.empty_cache()

    out = run / "exp"
    (out / "geometry_report.json").write_text(json.dumps(report, indent=1) + "\n")
    rows = [np.hstack(tiles) for tiles in sheet_rows.values() if tiles]
    if rows:
        width = max(r.shape[1] for r in rows)
        rows = [
            cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv2.BORDER_CONSTANT) for r in rows
        ]
        cv2.imwrite(
            str(out / "geometry_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
    print(f"{'arm':>16} {'sfm_err':>8} {'p90':>7} {'bump':>8} {'regions':>8} {'holes':>7}")
    for arm, r in report.items():
        cells = [r["sfm_err"], r["sfm_err_p90"], r["bump"], r["regions"], r["holes"]]
        text = [f"{c:.4f}" if isinstance(c, float) else str(c) for c in cells]
        print(f"{arm:>16} {text[0]:>8} {text[1]:>7} {text[2]:>8} {text[3]:>8} {text[4]:>7}")


def _wanted() -> list[int]:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(SEGMENTER)
    return [i for i, n in config.id2label.items() if n.split(",")[0].strip() in PLANAR]


if __name__ == "__main__":
    main()
