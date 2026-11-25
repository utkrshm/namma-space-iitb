"""Validate the actual prepared training arrays and save an RGB spotcheck."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--no-spotcheck", action="store_true")
    args = parser.parse_args()
    root = args.dataset
    manifest = json.loads((root / "manifest.json").read_text())
    rgb_height, rgb_width = manifest.get("rgb_grid", manifest["grid"])
    prepared = [
        r for r in manifest["frames"] if r["split"] == "train" and r["status"] == "prepared"
    ]
    if len(prepared) < 2:
        raise ValueError("fewer than two prepared training frames")
    example = None
    quarantine = []
    for row in prepared:
        stem = row["id"]
        with np.load(root / "priors" / f"{stem}.npz", allow_pickle=False) as z:
            mask, depth = z["mask"], z["depth"]
            if mask.dtype != np.bool_ or mask.shape != (250, 250) or depth.shape != mask.shape:
                raise ValueError(f"{stem}: bad mask/depth grid")
            finite = np.isfinite(depth)
            if (
                np.isinf(depth).any()
                or np.any(depth[finite] <= 0)
                or np.any(depth[finite] > manifest["max_depth_m"])
            ):
                raise ValueError(f"{stem}: invalid or outlier depth survived")
            image = cv2.imread(str(root / "images" / f"{stem}.png"), cv2.IMREAD_COLOR)
            if image is None or image.shape != (rgb_height, rgb_width, 3):
                raise ValueError(f"{stem}: bad prepared image")
            disparity = np.load(
                Path(
                    "/home/utkarsh/namma-space-iitb-vyas/outputs/openings/silica/seq1/splat-all-frames/depth_np"
                )
                / f"{stem}.npy",
                allow_pickle=False,
            )
            disparity = cv2.resize(disparity, (250, 250), interpolation=cv2.INTER_NEAREST)
            inverse = row["fit"]["scale"] * disparity + row["fit"]["shift"]
            invalid = mask & (
                ~np.isfinite(disparity) | (disparity <= 0) | ~np.isfinite(inverse) | (inverse <= 0)
            )
            too_far = (
                mask
                & np.isfinite(disparity)
                & (disparity > 0)
                & np.isfinite(inverse)
                & (inverse > 0)
                & (inverse < 1 / manifest["max_depth_m"])
            )
            if invalid.any() or too_far.any():
                quarantine.append(
                    {
                        "id": stem,
                        "invalid_reflective_pixels": int(invalid.sum()),
                        "beyond_50m_reflective_pixels": int(too_far.sum()),
                    }
                )
            rgb_mask = cv2.resize(
                mask.astype(np.uint8), (rgb_width, rgb_height), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            pixel = image[rgb_mask]
            low, high = manifest.get("gray_low", 169), manifest.get("gray_high", 211)
            constant = high if (low, high) == (169, 211) else (low + high) // 2
            if pixel.size and (
                not np.all(pixel == pixel[:, :1])
                or not np.isin(pixel[:, 0], [low, high, constant]).all()
            ):
                raise ValueError(f"{stem}: reflective pixels were not replaced by gray")
            if example is None and mask.any():
                original = cv2.imread(row["original_rgb"], cv2.IMREAD_COLOR)
                if original is None:
                    raise ValueError(f"{stem}: original RGB unavailable")
                original = cv2.resize(
                    original, (rgb_width, rgb_height), interpolation=cv2.INTER_AREA
                )
                example = np.concatenate((original, image), axis=1)
    if example is None:
        raise ValueError("no reflective pixels in prepared training frames")
    if not args.no_spotcheck and not cv2.imwrite(str(root / "actual-input-spotcheck.png"), example):
        raise OSError("failed to write spotcheck")
    report = {
        "train_prepared": len(prepared),
        "train_rejected": sum(
            r["split"] == "train" and r["status"] != "prepared" for r in manifest["frames"]
        ),
        "glass_empty_frames": [r["id"] for r in prepared if r["glass_pixels"] == 0],
        "glass_pixels": sum(r["glass_pixels"] for r in prepared),
        "mirror_pixels": sum(r["mirror_pixels"] for r in prepared),
        "grain_pixels": sum(r["grain_painted_pixels"] for r in prepared),
        "constant_pixels": sum(r["constant_painted_pixels"] for r in prepared),
        "quarantine_by_frame": quarantine,
        "spotcheck": None if args.no_spotcheck else "actual-input-spotcheck.png",
    }
    (root / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
