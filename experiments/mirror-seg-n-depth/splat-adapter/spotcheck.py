"""Make a real-input before/mask/gray preview without reference masks or depth."""

from pathlib import Path

import cv2
import numpy as np
from adapter import gray_surface
from spacegen.sfm.solve import load_solution

ROOT = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/openings")
BASE = ROOT / "wp-baseline"
SILICA = ROOT / "silica/seq1"
STEM = "1689496413.994667"


def main():
    solution = load_solution(BASE / "sfm", BASE / "frames", min_points=0)
    index = next(i for i, path in enumerate(solution.image_paths) if path.stem == STEM)
    camera = solution.cameras[index].resized(500, 500)
    original = cv2.imread(str(solution.image_paths[index]), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(SILICA / "glass/segmentation" / f"{STEM}.png"), 0)
    depth = np.load(SILICA / "known-pose-mvsa-six/aligned" / f"{STEM}.npy")
    if original is None or mask is None or depth.shape != (500, 500):
        raise ValueError("missing or unexpected spotcheck input")
    rgb = cv2.cvtColor(cv2.resize(original, (500, 500)), cv2.COLOR_BGR2RGB)
    mask = cv2.resize(mask, (500, 500), interpolation=cv2.INTER_NEAREST) > 0
    paint = mask & np.isfinite(depth) & (depth > 0) & (depth <= 50)
    edited = gray_surface(rgb, depth, paint, camera.intrinsics, camera.camera_to_world)
    overlay = rgb.copy()
    overlay[mask] = (0.4 * overlay[mask] + np.array([153, 0, 0])).astype(np.uint8)
    panel = np.concatenate((rgb, overlay, edited), axis=1)
    output = ROOT / "reflective-splat-mvsa-six-train-only" / "spotcheck-grain.png"
    if output.exists() or not cv2.imwrite(str(output), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)):
        raise OSError("spotcheck output exists or cannot be written")
    print(f"{output}; predicted glass pixels={mask.sum()}, painted pixels={paint.sum()}")


if __name__ == "__main__":
    main()
