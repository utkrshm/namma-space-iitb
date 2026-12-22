"""Filter isolated excursions from a clip-indexed COLMAP model; report unsupported links."""

import argparse
from pathlib import Path

from spacegen.sfm.temporal_support import Limits, filter_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, required=True, help="contains part*/frames/frames.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-excursion", type=int, default=Limits.max_excursion)
    parser.add_argument("--max-bridge-s", type=float, default=Limits.max_bridge_s)
    parser.add_argument("--min-shared", type=int, default=Limits.min_shared)
    parser.add_argument("--min-bridge", type=int, default=Limits.min_bridge)
    args = parser.parse_args()
    limits = Limits(
        max_excursion=args.max_excursion,
        max_bridge_s=args.max_bridge_s,
        min_shared=args.min_shared,
        min_bridge=args.min_bridge,
    )
    report = filter_model(args.model, args.root, args.output, limits)
    print(report["before"], "->", report["after"])
    for clip, data in sorted(report["clips"].items()):
        removed = [r["source_id"] for e in data["excursions"] for r in e["removed"]]
        print(clip, "removed", removed, "unsupported links", len(data["breaks"]))
    print(args.output / "model", args.output / "report.json")


if __name__ == "__main__":
    main()
