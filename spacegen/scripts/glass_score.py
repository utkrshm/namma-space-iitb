"""Where held-out renders put window and mirror surfaces, per arm.

    uv run --no-sync python scripts/glass_score.py RUN ARM [ARM ...] --out DIR [--long-side 400]

ARM is a folder under ``RUN/exp`` (``.`` = the run's own splat). The planes are the
non-floor planes of the arm's ``splat/scene.reflectors.json`` (what its reflection layer
had; world units, ``n · x + d = 0``, ``n`` towards the cameras). For every held-out view,
rendered at long side ``--long-side`` under ``torch.no_grad()``:

- glass pixels: the Mask2Former glass mask of the frame (`spacegen.reflectors.cached_glass_masks`,
  cached in ``RUN/depth/glass_masks``) where the ray hits a plane within its bounds grown by
  ``--margin`` camera heights, plus every pixel whose ray hits a plane within its own
  bounds (where the mask may have missed). The plane's z-depth is the reference.
- ``behind``: share of glass pixels with alpha > 0.5 whose rendered depth (gsplat expected
  depth) lies beyond the plane by more than the planes' ``tau`` (the view goes through the
  surface: a room behind a mirror, the outside behind a window); ``at``: within ``tau``;
  ``nearer``: in front by more than ``tau`` (curtains, objects, floaters); ``empty``:
  alpha ≤ 0.5. ``rel_err``: median |depth − plane| / plane over glass pixels with alpha > 0.5.
- ``gaussians_behind``: Gaussians with opacity > 0.5 whose centre lies beyond a plane by
  more than ``tau`` and projects inside its bounds (geometry a navigation mesh would see
  through the surface).

Writes ``DIR/glass_score.json`` and ``DIR/glass_score.md``, and ``DIR/<arm>_<stem>.jpg``
tiles (render, rendered depth, glass classes: green at, red behind, blue nearer) for three
held-out views with most glass. Never writes into the run folder except the mask cache.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from spacegen.audit import _image_path
from spacegen.reflectors import cached_glass_masks
from spacegen.splat import load_cameras, load_ply, render_camera


def small_camera(camera, long_side: int):
    scale = long_side / max(camera.width, camera.height)
    return camera.resized(round(camera.width * scale), round(camera.height * scale))


def plane_depths(camera, planes, axes, bounds, grow: float, device) -> torch.Tensor:
    """[H,W] z-depth of the nearest plane hit within the bounds grown by ``grow``
    (world units); inf where no plane is hit. Integer pixel centres."""
    k = camera.intrinsics
    ys, xs = torch.meshgrid(
        torch.arange(camera.height, device=device, dtype=torch.float32),
        torch.arange(camera.width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    local = torch.stack(
        ((xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], torch.ones_like(xs)), -1
    )
    world_to_camera = torch.tensor(camera.world_to_camera, dtype=torch.float32, device=device)
    rotation = world_to_camera[:3, :3].T  # camera to world
    eye = -rotation @ world_to_camera[:3, 3]
    rays = (local @ rotation.T).reshape(-1, 3)

    eye_side = planes[:, :3] @ eye + planes[:, 3]
    facing = rays @ planes[:, :3].T
    z = -eye_side / torch.where(facing < 0, facing, -1e-12)
    hits = eye + z[..., None] * rays[:, None]
    u = torch.einsum("nkc,kc->nk", hits, axes[:, 0])
    v = torch.einsum("nkc,kc->nk", hits, axes[:, 1])
    inside = (
        (eye_side > 0)
        & (facing < -1e-6)
        & (z > 0)
        & (u >= bounds[:, 0] - grow)
        & (u <= bounds[:, 1] + grow)
        & (v >= bounds[:, 2] - grow)
        & (v <= bounds[:, 3] + grow)
    )
    return torch.where(inside, z, torch.inf).min(-1).values.reshape(camera.height, camera.width)


def depth_colour(depth: np.ndarray, far: float) -> np.ndarray:
    scaled = np.clip(depth / max(far, 1e-9), 0, 1)
    return cv2.applyColorMap((255 * (1 - scaled)).astype(np.uint8), cv2.COLORMAP_TURBO)


@torch.no_grad()
def score_arm(run: Path, arm: str, out: Path, long_side: int, margin: float, device) -> dict:
    folder = run if arm == "." else run / "exp" / arm
    reflectors = json.loads((folder / "splat" / "scene.reflectors.json").read_text())
    keep = [i for i, kind in enumerate(reflectors["kinds"]) if kind != "floor"]
    if not keep:
        raise SystemExit(f"{arm}: no window or mirror planes")
    planes = torch.tensor([reflectors["planes"][i] for i in keep], device=device)
    axes = torch.tensor([reflectors["axes"][i] for i in keep], device=device)
    bounds = torch.tensor([reflectors["bounds"][i] for i in keep], device=device)
    tau = float(reflectors["tau"])

    model = load_ply(folder / "splat" / "scene.ply", device)
    cameras, splits = load_cameras(folder / "splat" / "cameras.json")
    val = [i for i, split in enumerate(splits) if split == "val"]
    height = float(json.loads((run / "scene_frame.json").read_text())["camera_height"])
    masks = cached_glass_masks(
        run / "depth", {i: _image_path(run, cameras[i].name) for i in val}, device
    )

    # Gaussians beyond a plane, inside its bounds.
    means = model.params["means"]
    opaque = model.params["opacities"].sigmoid().reshape(-1) > 0.5
    side = means @ planes[:, :3].T + planes[:, 3]
    u = means @ axes[:, 0].T
    v = means @ axes[:, 1].T
    within = (u >= bounds[:, 0]) & (u <= bounds[:, 1]) & (v >= bounds[:, 2]) & (v <= bounds[:, 3])
    behind_gaussians = int(((side < -tau) & within).any(-1).logical_and(opaque).sum())

    totals = {"at": 0, "behind": 0, "nearer": 0, "empty": 0}
    errors, per_frame, tiles = [], {}, []
    for index in val:
        camera = small_camera(cameras[index], long_side)
        stem = Path(camera.name).stem
        rgb, depth, alpha, _ = render_camera(model, camera)
        depth, alpha = (
            depth.reshape(camera.height, camera.width),
            alpha.reshape(camera.height, camera.width),
        )

        strict = plane_depths(camera, planes, axes, bounds, 0.0, device)
        grown = plane_depths(camera, planes, axes, bounds, margin * height, device)
        glass = torch.isfinite(strict)
        if index in masks:
            mask = torch.from_numpy(masks[index]).to(device)
            mask = (
                torch.nn.functional.interpolate(
                    mask[None, None].float(), size=depth.shape, mode="nearest"
                )[0, 0]
                > 0
            )
            glass = glass | (mask & torch.isfinite(grown))
        reference = torch.where(torch.isfinite(strict), strict, grown)
        if not glass.any():
            continue

        solid = alpha > 0.5
        classes = {
            "empty": glass & ~solid,
            "behind": glass & solid & (depth > reference + tau),
            "nearer": glass & solid & (depth < reference - tau),
        }
        classes["at"] = glass & solid & ~classes["behind"] & ~classes["nearer"]
        counts = {name: int(value.sum()) for name, value in classes.items()}
        for name in totals:
            totals[name] += counts[name]
        relative = ((depth - reference).abs() / reference)[glass & solid]
        errors.append(relative.cpu().numpy())
        per_frame[stem] = {**counts, "glass": int(glass.sum())}
        tiles.append((int(glass.sum()), stem, rgb, depth, classes))

    tiles.sort(key=lambda t: -t[0])
    for _, stem, rgb, depth, classes in tiles[:3]:
        image = (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]
        depth_np = depth.cpu().numpy()
        overlay = image.copy()
        for name, colour in (
            ("at", (0, 200, 0)),
            ("behind", (0, 0, 255)),
            ("nearer", (255, 80, 0)),
        ):
            pixels = classes[name].cpu().numpy()
            overlay[pixels] = (0.4 * overlay[pixels] + 0.6 * np.array(colour)).astype(np.uint8)
        far = float(np.percentile(depth_np[depth_np > 0], 98)) if (depth_np > 0).any() else 1.0
        row = np.concatenate([image, depth_colour(depth_np, far), overlay], 1)
        cv2.putText(row, f"{arm} {stem}", (6, 20), 0, 0.6, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"{arm.replace('/', '_')}_{stem}.jpg"), row)

    pixels = sum(totals.values())
    pooled = np.concatenate(errors) if errors else np.zeros(0)
    return {
        "arm": arm,
        "views_with_glass": len(per_frame),
        "glass_pixels": pixels,
        **{name: totals[name] / max(pixels, 1) for name in totals},
        "rel_err": float(np.median(pooled)) if len(pooled) else None,
        "gaussians_behind": behind_gaussians,
        "gaussians": int(model.count),
        "per_frame": per_frame,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("arms", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--long-side", type=int, default=400)
    parser.add_argument("--margin", type=float, default=0.4, help="camera heights")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    results = [
        score_arm(args.run, arm, args.out, args.long_side, args.margin, device) for arm in args.arms
    ]

    (args.out / "glass_score.json").write_text(json.dumps(results, indent=1) + "\n")
    lines = [
        "| arm | views | glass px | at | behind | nearer | empty | rel_err | Gaussians behind |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['arm']} | {r['views_with_glass']} | {r['glass_pixels']} | {r['at']:.3f} | "
            f"{r['behind']:.3f} | {r['nearer']:.3f} | {r['empty']:.3f} | "
            f"{r['rel_err'] if r['rel_err'] is None else round(r['rel_err'], 3)} | "
            f"{r['gaussians_behind']} of {r['gaussians']} |"
        )
    (args.out / "glass_score.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
