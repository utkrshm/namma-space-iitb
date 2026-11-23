"""Compare R1-rendered depth with existing exhaustive arms on matched support."""

import json

import numpy as np
from evaluate import metrics, read_prediction, read_reference, valid
from paths import configured

BASE = configured("EVAL_OUT")
DATA = configured("EVAL_DATA")
OUT = BASE / "old_pipeline"


def main():
    track = BASE / "full_runs/exhaustive"
    calibration = json.loads((track / "shared_scale.json").read_text())
    test = set((DATA / "test.txt").read_text().split())
    assert not test.intersection(calibration["train_frame_ids"])
    scale = calibration["scale_m_per_unit"]
    arms = {p.name: p for p in (track / "predictions").iterdir() if p.is_dir()}
    arms["r1_splat"] = OUT / "predictions/r1_splat"
    rows = []
    missing = []
    for stem in sorted(test):
        ref_path = DATA / "reference_depth" / (stem + ".png")
        if not ref_path.exists() or any(not (p / (stem + ".npy")).exists() for p in arms.values()):
            missing.append(stem)
            continue
        ref = read_reference(ref_path)
        values = {
            name: read_prediction(path / (stem + ".npy"), ref.shape)
            * (1 if name == "metric_mono" else scale)
            for name, path in arms.items()
        }
        common = valid(ref)
        for depth in values.values():
            common &= valid(depth)
        if not common.any():
            missing.append(stem)
            continue
        rows.append(
            {
                "frame": stem,
                "reference_pixels": int(valid(ref).sum()),
                "common_pixels": int(common.sum()),
                "arms": {
                    name: {
                        "full_valid": metrics(depth, ref, valid(ref) & valid(depth)),
                        "common_all": metrics(depth, ref, common),
                        "coverage": float((valid(ref) & valid(depth)).sum() / valid(ref).sum()),
                    }
                    for name, depth in values.items()
                },
            }
        )
    summaries = {}
    for name in arms:
        summaries[name] = {
            group: {
                metric: float(np.median([row["arms"][name][group][metric] for row in rows]))
                for metric in ("mean_abs_rel", "rmse_m", "delta_1_25")
            }
            for group in ("full_valid", "common_all")
        }
        summaries[name]["median_coverage"] = float(
            np.median([row["arms"][name]["coverage"] for row in rows])
        )
    result = {
        "scale_m_per_unit": scale,
        "scale_source": str(track / "shared_scale.json"),
        "frames": len(rows),
        "excluded_test_ids": missing,
        "common_reference_pixel_fraction": sum(r["common_pixels"] for r in rows)
        / sum(r["reference_pixels"] for r in rows),
        "summary": summaries,
        "per_frame": rows,
    }
    (OUT / "depth_comparison.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "per_frame"}, indent=2))


if __name__ == "__main__":
    main()
