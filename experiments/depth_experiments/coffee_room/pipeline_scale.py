"""Record the one scene scale used by the partial-component comparison."""

import argparse
import json

from evaluate import fit_scale
from paths import configured, require_absent

DATA = configured("EVAL_DATA")
OUT = configured("EVAL_OUT")


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["old", "exhaustive", "supplied"], default="old")
    args = parser.parse_args()
    if args.track != "old":
        OUT = OUT / "full_runs" / args.track
    require_absent(OUT / 'shared_scale.json')
    test = set((DATA / "test.txt").read_text().split())
    scale = fit_scale(OUT / "predictions/own_mvs", DATA / "reference_depth", test)
    assert scale["scale_m_per_unit"] and not (test & set(scale["train_frame_ids"]))
    scale["applies_to"] = "all nine SfM-component arms; metric_mono is evaluated unscaled"
    scale["note"] = (
        "training-reference calibration, not absolute metric accuracy; same scalar for every SfM arm"
    )
    (OUT / "shared_scale.json").write_text(json.dumps(scale, indent=2) + "\n")
    print(
        "metres per SfM unit:",
        scale["scale_m_per_unit"],
        "training frames:",
        len(scale["train_frame_ids"]),
    )


if __name__ == "__main__":
    main()
