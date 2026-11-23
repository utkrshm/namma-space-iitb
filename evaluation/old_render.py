"""Render submitted R1 3DGS camera-Z at the independent-SfM test cameras."""

import json

import numpy as np
import torch
from paths import configured
from src.splat.model import load_ply, render_camera

from src.sfm import load_solution

BASE = configured("EVAL_OUT")
DATA = configured("EVAL_DATA")
OUT = BASE / "old_pipeline"


def main():
    solution = load_solution(OUT / "input/sfm", OUT / "input/frames")
    test = set((DATA / "test.txt").read_text().split())
    model = load_ply(OUT / "splat/scene.ply")
    target = OUT / "predictions/r1_splat"
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.no_grad():
        for camera, path in zip(solution.cameras, solution.image_paths, strict=True):
            if path.stem not in test:
                continue
            resized = camera.resized(185, 249)
            _, depth, alpha, _ = render_camera(model, resized)
            result = depth.cpu().numpy()
            result[(alpha.cpu().numpy() <= 1e-6) | ~np.isfinite(result)] = 0
            np.save(target / (path.stem + ".npy"), result.astype(np.float32))
            rows.append({"frame": path.stem, "valid_pixels": int((result > 0).sum())})
    (OUT / "render.json").write_text(
        json.dumps(
            {
                "source": str(OUT / "splat/scene.ply"),
                "grid_hw": [249, 185],
                "convention": "gsplat RGB+ED expected OpenCV camera-Z, SfM units; alpha <= 1e-6 invalid",
                "camera": "unrefined independent COLMAP held-out camera; half-pixel resize",
                "frames": rows,
            },
            indent=1,
        )
    )
    print("rendered", len(rows), "test views")


if __name__ == "__main__":
    main()
