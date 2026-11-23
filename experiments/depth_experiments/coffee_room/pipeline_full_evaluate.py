"""Evaluate all available test references with one train-only scale per track."""

import argparse
import json

from evaluate import evaluate
from paths import configured, require_absent

BASE = configured("EVAL_OUT")
DATA = configured("EVAL_DATA")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("track", choices=["supplied", "exhaustive"])
    args = parser.parse_args()
    out = BASE / "full_runs" / args.track
    require_absent(out / 'evaluation-reviewed-v2')
    calibration = json.loads((out / "shared_scale.json").read_text())
    scale = calibration["scale_m_per_unit"]
    arms = [p.name for p in (out / "predictions").iterdir() if p.is_dir()]
    config = {
        "policy": "shared",
        "provenance": f"{out / 'shared_scale.json'}: own-MVS non-test reference fit; metric mono in metres",
        "train_frame_ids": calibration["train_frame_ids"],
        "scale_m_per_unit": scale,
        "arm_scene_units_per_unit": {
            name: (1.0 / scale if name == "metric_mono" else 1.0) for name in arms
        },
    }
    report = evaluate(
        DATA,
        out / "predictions",
        out / "evaluation-reviewed-v2",
        support_arm="own_mvs",
        visual_count=0,
        calibration=config,
    )
    print("scale", scale, "training frames", len(calibration["train_frame_ids"]))
    for arm, values in report["arms"].items():
        summary = values["summary"].get("aligned_full_valid", {})
        print(
            arm,
            "frames",
            summary.get("frames"),
            "mean_absrel_median",
            summary.get("frame_mean_abs_rel_median"),
            "coverage_median",
            values.get("median_frame_coverage"),
            flush=True,
        )


if __name__ == "__main__":
    main()
