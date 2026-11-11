"""Compare A/B arms on mirrors: are they surfaces, and do they still look right?

    uv run --no-sync python scripts/mirror_report.py RUN ARM [ARM ...] [--shift 0.3]

For every arm (``RUN/exp/ARM``, or ``.`` for RUN itself) and the mirrors (opaque planes
with bounds) of its reflectors, over the held-out views that show a mirror (≥ 2% of the
image):

- ``psnr`` / ``psnr_cc``: held-out PSNR of those views (from ``metrics.json``);
- ``on_mirror``: share of mirror pixels whose rendered depth is within 5% of the mirror
  plane's depth along the ray (1.0: the mirror is a surface; low: a hole in the wall);
- ``behind``: Gaussians that training cameras see through a mirror (`splat.carve`).

Writes ``RUN/exp/mirror_report.json`` and ``RUN/exp/mirror_sheet.jpg``: per mirror, the
held-out view that shows most of it, then per arm render | depth | stepped left | right.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from spacegen.audit import _image_path
from spacegen.splat import load_cameras, load_ply, render_camera
from spacegen.splat.carve import Carver


def mirror_hits(camera, reflectors, index: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """``(mask [H,W], depth [H,W])``: pixels whose ray meets mirror ``index`` inside its
    rectangle (a little inside the edge), and the z-depth of that hit."""
    k = torch.tensor(camera.intrinsics, dtype=torch.float32, device=device)
    to_world = torch.tensor(camera.camera_to_world, dtype=torch.float32, device=device)
    ys, xs = torch.meshgrid(
        torch.arange(camera.height, device=device, dtype=torch.float32),
        torch.arange(camera.width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    local = torch.stack(
        ((xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], torch.ones_like(xs)), -1
    )
    rays = local @ to_world[:3, :3].T
    centre = to_world[:3, 3]
    plane = reflectors["planes"][index]
    along = rays @ plane[:3]
    t = -(centre @ plane[:3] + plane[3]) / torch.where(along.abs() > 1e-9, along, 1e-9)
    hit = centre + t[..., None] * rays
    u = hit @ reflectors["axes"][index, 0]
    v = hit @ reflectors["axes"][index, 1]
    low_u, high_u, low_v, high_v = reflectors["bounds"][index]
    margin = 0.1 * min(float(high_u - low_u), float(high_v - low_v))
    mask = (
        (t > 0)
        & (u > low_u + margin)
        & (u < high_u - margin)
        & (v > low_v + margin)
        & (v < high_v - margin)
    )
    return mask, t  # local z is 1 along each ray, so t is the z-depth


def mirrors(reflectors) -> list[int]:
    bounded = reflectors["bounds"].abs().amax(-1) < 1e20
    return [i for i in range(len(bounded)) if bool(reflectors["opaque"][i] and bounded[i])]


def to_uint8(image: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray((image.clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1])


def depth_image(depth: torch.Tensor, low: float, high: float) -> np.ndarray:
    scaled = ((depth.cpu().numpy() - low) / max(high - low, 1e-9)).clip(0, 1)
    return cv2.applyColorMap((255 - scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("arms", nargs="+")
    parser.add_argument("--shift", type=float, default=0.3, help="camera heights")
    parser.add_argument("--long-side", type=int, default=400)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    run = args.run.resolve()
    frame = (
        json.loads((run / "scene_frame.json").read_text())
        if (run / "scene_frame.json").exists()
        else None
    )
    folders = {arm: run if arm == "." else run / "exp" / arm for arm in args.arms}
    report, sheets = {}, {}
    reference = None  # reflectors of the first arm with mirrors: the views to show

    for arm, folder in folders.items():
        model = load_ply(folder / "splat" / "scene.ply", args.device)
        cameras, splits = load_cameras(folder / "splat" / "cameras.json")
        metrics = json.loads((folder / "splat" / "evaluation" / "val" / "metrics.json").read_text())
        by_name = {f["name"]: f for f in metrics["frames"]}
        val = [i for i, s in enumerate(splits) if s == "val"]
        train = [i for i, s in enumerate(splits) if s == "train"]
        if frame is None:
            up = np.array([0.0, 0.0, 1.0])
            height_unit = 1.0
        else:
            up, height_unit = np.array(frame["rotation"])[2], frame["camera_height"]
        planes = model.reflectors
        if planes is None:
            # No reflection layer in this arm: use another arm's planes to find mirrors.
            planes = reference
        if planes is not None and reference is None:
            reference = planes
        row = {"mirror_views": 0, "psnr": None, "psnr_cc": None, "on_mirror": None}
        row["behind"] = (
            int(Carver(planes, cameras, train, args.device).virtual(model).sum())
            if planes is not None and model.reflectors is not None
            else None
        )
        if planes is None or not mirrors(planes):
            report[arm] = row
            continue

        psnrs, psnrs_cc, near, total, best = [], [], 0, 0, {}
        for index in val:
            camera = cameras[index]
            scale = args.long_side / max(camera.width, camera.height)
            small = camera.resized(round(camera.width * scale), round(camera.height * scale))
            masks = {m: mirror_hits(small, planes, m, args.device) for m in mirrors(planes)}
            shown = {m: float(mask.float().mean()) for m, (mask, _) in masks.items()}
            if max(shown.values()) < 0.02:
                continue
            _, depth, _, _ = render_camera(model, small)
            for m, (mask, plane_depth) in masks.items():
                if shown[m] < 0.02:
                    continue
                error = (depth[mask] - plane_depth[mask]).abs() / plane_depth[mask]
                near += int((error < 0.05).sum())
                total += int(mask.sum())
                if shown[m] > best.get(m, (0, None))[0]:
                    best[m] = (shown[m], index)
            record = by_name.get(camera.name + ".jpg") or by_name.get(camera.name)
            if record is not None:
                psnrs.append(record["psnr"])
                psnrs_cc.append(record.get("psnr_cc", np.nan))
        row.update(
            mirror_views=len(psnrs),
            psnr=float(np.mean(psnrs)) if psnrs else None,
            psnr_cc=float(np.nanmean(psnrs_cc)) if psnrs else None,
            on_mirror=near / total if total else None,
        )
        report[arm] = row
        sheets[arm] = (model, cameras, best, up, height_unit)

    # Sheet: the views chosen for the first arm, rendered by every arm.
    rows = []
    first = next(iter(sheets.values()), None)
    if first is not None:
        _, cameras, best, up, height_unit = first
        for _mirror, (_, index) in sorted(best.items()):
            camera = cameras[index]
            scale = args.long_side / max(camera.width, camera.height)
            camera = camera.resized(round(camera.width * scale), round(camera.height * scale))
            try:
                photo = cv2.imread(str(_image_path(run, camera.name)))
                photo = cv2.resize(
                    photo, (camera.width, camera.height), interpolation=cv2.INTER_AREA
                )
            except FileNotFoundError:  # a run whose frames are gone
                photo = np.full((camera.height, camera.width, 3), 60, np.uint8)
            tiles = [photo]
            pose = camera.camera_to_world
            right = pose[:3, 0] - (pose[:3, 0] @ up) * up
            right /= np.linalg.norm(right)
            for arm, (model, _, _, _, _) in sheets.items():
                rgb, depth, _, _ = render_camera(model, camera)
                low, high = np.percentile(depth.cpu().numpy(), [2, 98])
                tiles += [to_uint8(rgb), depth_image(depth, low, high)]
                for sign in (-1, 1):
                    moved = pose.copy()
                    moved[:3, 3] += sign * right * args.shift * height_unit
                    tiles.append(
                        to_uint8(render_camera(model, camera.moved(np.linalg.inv(moved)))[0])
                    )
                cv2.putText(tiles[-4], arm, (6, 20), 0, 0.6, (0, 0, 0), 4)
                cv2.putText(tiles[-4], arm, (6, 20), 0, 0.6, (0, 255, 255), 2)
            rows.append(np.hstack(tiles))
    out = run / "exp"
    out.mkdir(exist_ok=True)
    if rows:
        cv2.imwrite(str(out / "mirror_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out / "mirror_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{'arm':>16} {'views':>6} {'psnr':>7} {'psnr_cc':>8} {'on_mirror':>10} {'behind':>8}")
    for arm, row in report.items():
        cells = [row["mirror_views"], row["psnr"], row["psnr_cc"], row["on_mirror"], row["behind"]]
        text = [f"{c:.3f}" if isinstance(c, float) else str(c) for c in cells]
        print(f"{arm:>16} {text[0]:>6} {text[1]:>7} {text[2]:>8} {text[3]:>10} {text[4]:>8}")


if __name__ == "__main__":
    main()
