"""Reproduce the reviewed all-arm depth images without rerunning inference."""

import argparse
import json

import cv2
import numpy as np
from evaluate import read_prediction, read_reference, save_visual
from paths import configured

BASE = configured("EVAL_OUT")
DATA = configured("EVAL_DATA")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=["supplied", "exhaustive"])
    args = parser.parse_args()

    track = BASE / "full_runs" / args.track
    destination = track / "evaluation-reviewed-v2"
    report = json.loads((destination / "report.json").read_text())
    frames = [name for name, entry in report["frames"].items() if entry["common_pixels"] > 0]
    if not frames:
        raise ValueError("No all-arm matched frames")
    selected = [frames[i] for i in sorted({0, len(frames) // 2, len(frames) - 1})]

    for frame in selected:
        ref = read_reference(DATA / "reference_depth" / f"{frame}.png")
        rgb = cv2.imread(str(DATA / "images" / f"{frame}.jpg"))
        if rgb is None:
            raise ValueError(f"Missing RGB for {frame}")
        predictions = {
            arm: read_prediction(track / "predictions" / arm / f"{frame}.npy", ref.shape)
            * details["calibration"]["scale_m_per_unit"]
            for arm, details in report["arms"].items()
        }
        if not all(np.isfinite(depth).all() for depth in predictions.values()):
            raise ValueError(f"Non-finite prediction for {frame}")
        save_visual(destination / f"{frame}.png", rgb, ref, predictions, 8.0, 2.0)
        print(destination / f"{frame}.png")


if __name__ == "__main__":
    main()
