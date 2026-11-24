"""Local Tk Gaussian viewer using the shared CUDA renderer.

Camera transforms map world coordinates to OpenCV camera coordinates (x right,
y down, z forward). Navigation distances use the input scene's arbitrary units.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from ..rendering.cli import load_cameras, rendering_settings
from ..rendering.renderer import render_gaussians, require_cuda
from .contracts import Camera
from .storage import load_model


def load_viewer_cameras(path: str | Path) -> list[Camera]:
    """Read the pipeline camera contract or SpaceGen's named camera list."""
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    if value.get("schema_version") is not None:
        return load_cameras(path)
    if value.get("camera_convention") != "opencv_world_to_camera":
        raise ValueError("Expected OpenCV world-to-camera extrinsics")

    entries = value.get("cameras")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Camera file needs a nonempty cameras array")
    cameras = [
        Camera.from_dict(
            {**entry, "frame_id": entry.get("frame_id", entry.get("name"))}, path.parent
        )
        for entry in entries
    ]
    if len({camera.frame_id for camera in cameras}) != len(cameras):
        raise ValueError("Camera frame IDs must be unique")
    return cameras


def view_splat(
    model_path: str | Path,
    *,
    device: str = "cuda",
    max_image_side: int = 1000,
    speed: float = 0.15,
    frame: int = 0,
    cameras_path: str | Path | None = None,
):
    """Open a native window for a Gaussian model and its capture cameras."""
    require_cuda(device)
    if max_image_side < 32 or not math.isfinite(speed) or speed <= 0:
        raise ValueError("Viewer size must be >= 32 and speed must be finite and positive")

    model_path = Path(model_path)
    model, metadata = load_model(model_path, device)
    config, degree = rendering_settings(metadata)
    camera_file = Path(cameras_path) if cameras_path else model_path.parent / "cameras.json"
    if cameras_path or camera_file.is_file():
        cameras = load_viewer_cameras(camera_file)
    elif "initial_camera" in metadata:
        cameras = [Camera.from_dict(metadata["initial_camera"])]
    else:
        raise ValueError("No camera found: supply --cameras or place cameras.json beside the model")
    if not 0 <= frame < len(cameras):
        raise ValueError(f"Frame index must be between 0 and {len(cameras) - 1}")

    camera = cameras[frame]
    width = max_image_side
    height = max(1, round(max_image_side * 0.75))
    factor = min(width / camera.width, height / camera.height)
    fitted = camera.resized(
        max(1, round(camera.width * factor)), max(1, round(camera.height * factor))
    )
    intrinsics = fitted.intrinsics.copy()
    intrinsics[0, 2] += (width - fitted.width) / 2
    intrinsics[1, 2] += (height - fitted.height) / 2
    camera = Camera(camera.frame_id, width, height, intrinsics, camera.world_to_camera)
    pose = camera.camera_to_world
    position = pose[:3, 3].copy()
    orientation = pose[:3, :3].copy()

    def render():
        world_to_camera = np.eye(4)
        world_to_camera[:3, :3] = orientation.T
        world_to_camera[:3, 3] = -orientation.T @ position
        view = Camera(
            camera.frame_id, camera.width, camera.height, camera.intrinsics, world_to_camera
        )
        with torch.no_grad():
            rgb = render_gaussians(model, view, config, sh_degree=degree).rgb
            pixels = rgb.clamp(0, 1).mul(255).round().byte().cpu().numpy()
        return Image.fromarray(pixels)

    print(f"Loaded {model.count:,} Gaussians; camera {camera.frame_id}", flush=True)
    import tkinter as tk

    from PIL import ImageTk

    window = tk.Tk()
    window.title(f"Gaussian splat — {model_path.name}")
    label = tk.Label(window)
    label.pack()
    status = tk.Label(window, text="WASD move · Q/E up/down · drag look · +/- speed · Esc quit")
    status.pack()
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
        nonlocal position, speed
        name = event.keysym.lower()
        if name == "escape":
            window.destroy()
            return
        if name in ("plus", "equal", "minus"):
            speed *= 0.8 if name == "minus" else 1.25
            status.config(text=f"Movement step: {speed:.3f} · WASD/QE move · drag look · Esc quit")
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
            position += orientation @ np.asarray(direction) * speed
            request_redraw()

    def press(event):
        nonlocal last_mouse
        last_mouse = (event.x, event.y)

    def drag(event):
        nonlocal last_mouse, orientation
        if last_mouse is None:
            return
        dx, dy = event.x - last_mouse[0], event.y - last_mouse[1]
        last_mouse = (event.x, event.y)
        orientation = orientation @ Rotation.from_euler("yx", [dx * 0.004, -dy * 0.004]).as_matrix()
        request_redraw()

    window.bind("<Key>", key)
    label.bind("<ButtonPress-1>", press)
    label.bind("<B1-Motion>", drag)
    request_redraw()
    window.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-image-side", default=1000, type=int)
    parser.add_argument("--speed", default=0.15, type=float)
    parser.add_argument("--frame", default=0, type=int, help="index in the camera list")
    parser.add_argument("--cameras", type=Path)
    args = parser.parse_args()
    view_splat(
        args.model,
        device=args.device,
        max_image_side=args.max_image_side,
        speed=args.speed,
        frame=args.frame,
        cameras_path=args.cameras,
    )
