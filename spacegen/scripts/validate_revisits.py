"""Validate saved local-landmark/query observations from retrieval candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from spacegen.sfm.loop_validation import validate_multiview_loop


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "observations",
        type=Path,
        help="NPZ with K and points/pixels arrays for candidate/view observations",
    )
    parser.add_argument("--minimum-views", type=int, default=3)
    parser.add_argument("--minimum-inliers", type=int, default=12)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    with np.load(args.observations) as data:
        camera_matrix = data["K"]
        candidates = sorted(
            {key.rsplit("_", 1)[0] for key in data.files if key.startswith("points_")}
        )
        report = {}
        for candidate in candidates:
            views = sorted(
                key.rsplit("_", 1)[1]
                for key in data.files
                if key.startswith(f"points_{candidate}_")
            )
            observations = [
                (data[f"points_{candidate}_{view}"], data[f"pixels_{candidate}_{view}"])
                for view in views
            ]
            report[candidate] = validate_multiview_loop(
                observations,
                camera_matrix,
                minimum_views=args.minimum_views,
                minimum_inliers=args.minimum_inliers,
            )
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
