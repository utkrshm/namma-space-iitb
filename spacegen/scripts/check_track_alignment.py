"""Run shared-track checks on a block plan without modifying its inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spacegen.sfm.track_alignment import check_plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--blocks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlays", type=Path)
    parser.add_argument("--overlay-pair", action="append", default=[], metavar="SRC:DST")
    args = parser.parse_args()

    overlay_pairs = {tuple(pair.split(":")) for pair in args.overlay_pair}
    if any(len(pair) != 2 for pair in overlay_pairs):
        parser.error("--overlay-pair must be SRC:DST")
    results = check_plan(args.plan, args.blocks, args.overlays,
                         overlay_pairs or None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {len(results)} track alignment checks to {args.output}")


if __name__ == "__main__":
    main()
