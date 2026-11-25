"""View the 3DRef 2DGS experiment using its actual planar Gaussian rasterizer.

Defaults to the final PLY and cameras when available, otherwise opens the latest
atomic training checkpoint and the matching camera list from the 3DGS baseline.
Camera poses use OpenCV world-to-camera and depth is positive camera-axis Z.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

EXPERIMENT = Path(__file__).resolve().parent
CODE = Path("/home/utkarsh/r2-wt/openings/experiments/mirror-seg-n-depth")
sys.path.insert(0, str(CODE / "splat-adapter"))
sys.path.insert(0, str(CODE / "splat-2dgs"))

from cached_gsplat import ensure_extension
from renderer import render_2dgs
from spacegen.contracts import Camera
from spacegen.splat.model import GaussianModel, load_ply


def load_checkpoint(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return GaussianModel({k: v.to(device) for k, v in state["params"].items()}, state["sh_degree"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="2DGS scene.ply or checkpoint.pt")
    parser.add_argument("--cameras", type=Path, help="matching spacegen cameras.json")
    parser.add_argument("--frame", type=int, default=0, help="camera index in cameras.json")
    parser.add_argument("--size", type=int, default=700, help="square viewport resolution")
    parser.add_argument(
        "--speed", type=float, default=0.15, help="movement per keypress, in scene units"
    )
    parser.add_argument(
        "--render", type=Path, help="save one RGB PNG and exit instead of opening a window"
    )
    args = parser.parse_args()
    if args.size < 32 or not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("size must be at least 32; speed must be positive")
    if not torch.cuda.is_available():
        parser.error("the 2DGS rasterizer requires a CUDA GPU")

    splat = EXPERIMENT / "splat"
    final = splat / "scene.ply"
    model_path = args.model or (final if final.is_file() else splat / "checkpoint.pt")
    cameras_path = args.cameras or splat / "cameras.json"
    if args.cameras is None and not cameras_path.is_file():
        cameras_path = (
            EXPERIMENT.parent / "reflective-splat-train-512-silica-fine-v4/splat/cameras.json"
        )
        print("Using matching 3DGS baseline cameras while the 2DGS run is unfinished.", flush=True)
    if not model_path.is_file() or not cameras_path.is_file():
        parser.error(f"model or cameras not found: {model_path}, {cameras_path}")

    cameras = json.loads(cameras_path.read_text())["cameras"]
    if not 0 <= args.frame < len(cameras):
        parser.error(f"frame must be between 0 and {len(cameras) - 1}")
    camera = Camera.from_dict(cameras[args.frame]).resized(args.size, args.size)
    pose = camera.camera_to_world.copy()
    ensure_extension()
    model = (
        load_ply(model_path)
        if model_path.suffix.lower() == ".ply"
        else load_checkpoint(model_path, "cuda:0")
    )
    model.eval()
    intrinsic = torch.tensor(camera.intrinsics.copy(), device="cuda", dtype=torch.float32)
    print(f"Loaded {model_path}: {model.count:,} 2D Gaussians; camera {camera.name}", flush=True)

    def render():
        view = torch.tensor(np.linalg.inv(pose), device="cuda", dtype=torch.float32)
        with torch.no_grad():
            rgb, _depth, _alpha, _ = render_2dgs(model, view, intrinsic, args.size, args.size)
            rgb = (rgb.clamp(0, 1) * 255).round().byte().cpu().numpy()
        return Image.fromarray(rgb)

    if args.render:
        if not args.render.parent.is_dir():
            parser.error(f"output parent does not exist: {args.render.parent}")
        render().save(args.render)
        print(f"Rendered {args.render}", flush=True)
        return

    import tkinter as tk

    from PIL import ImageTk

    window = tk.Tk()
    window.title("2DGS — WASD move, Q/E up/down, drag look")
    label = tk.Label(window)
    label.pack()
    status = tk.Label(
        window,
        text="W/S forward/back · A/D strafe · Q/E up/down · drag look · +/- speed · Esc quit",
    )
    status.pack()
    speed = args.speed
    pending = False
    last_mouse = None

    def redraw():
        nonlocal pending
        pending = False
        image = ImageTk.PhotoImage(render())
        label.configure(image=image)
        label.image = image

    def request_redraw():
        nonlocal pending
        if not pending:
            pending = True
            window.after_idle(redraw)

    def key(event):
        nonlocal speed
        name = event.keysym.lower()
        if name == "escape":
            window.destroy()
            return
        if name in ("plus", "equal", "minus"):
            speed *= 1.25 if name != "minus" else 0.8
            status.config(
                text=f"Movement step: {speed:.3f} · WASD/QE move · drag look · +/- speed · Esc quit"
            )
            return
        direction = {
            "w": (0, 0, 1),
            "s": (0, 0, -1),
            "a": (-1, 0, 0),
            "d": (1, 0, 0),
            "q": (0, -1, 0),
            "e": (0, 1, 0),
        }.get(name)
        if direction is not None:
            pose[:3, 3] += pose[:3, :3] @ np.asarray(direction) * speed
            request_redraw()

    def press(event):
        nonlocal last_mouse
        last_mouse = (event.x, event.y)

    def drag(event):
        nonlocal last_mouse
        if last_mouse is None:
            return
        dx, dy = event.x - last_mouse[0], event.y - last_mouse[1]
        last_mouse = (event.x, event.y)
        pose[:3, :3] = (
            pose[:3, :3] @ Rotation.from_euler("yx", [dx * 0.004, -dy * 0.004]).as_matrix()
        )
        request_redraw()

    window.bind("<Key>", key)
    label.bind("<ButtonPress-1>", press)
    label.bind("<B1-Motion>", drag)
    request_redraw()
    window.mainloop()


if __name__ == "__main__":
    main()
