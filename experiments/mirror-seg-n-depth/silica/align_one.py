"""Align a SILICA disparity frame to WP2 camera-Z, using the predicted glass mask."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from alignment import fit, resize_valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disparity", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--wp2-depth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    disparity = np.load(args.disparity, allow_pickle=False)
    depth = np.load(args.wp2_depth, allow_pickle=False)
    mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
    if disparity.ndim != 2 or depth.ndim != 2 or mask is None or mask.shape != disparity.shape:
        raise ValueError("expected 2D disparity/depth and a mask on the disparity grid")
    if args.output.exists():
        raise FileExistsError(args.output)

    size = (disparity.shape[1], disparity.shape[0])
    depth = resize_valid(depth, size, cv2.INTER_LINEAR) if depth.shape != disparity.shape else depth
    result, stats = fit(disparity, depth, mask > 127)
    args.output.mkdir(parents=True)
    report = {
        "disparity": str(args.disparity.resolve()),
        "predicted_mask": str(args.mask.resolve()),
        "wp2_depth": str(args.wp2_depth.resolve()),
        "grid": list(disparity.shape),
        "wp2_resize": "OpenCV validity-aware bilinear",
        "depth_convention": "camera-Z in WP2 scene units; nonpositive and invalid are NaN",
        "fit": stats,
        "valid_depth_pixels": 0 if result is None else int(np.isfinite(result).sum()),
    }
    if result is not None:
        np.save(args.output / "aligned_depth.npy", result.astype(np.float32))
    (args.output / "alignment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
