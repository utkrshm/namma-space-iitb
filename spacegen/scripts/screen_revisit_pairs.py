"""Export only multiview-supported cross-clip links for map_sequence.py."""

import argparse
import json
from collections import Counter
from pathlib import Path

from spacegen.contracts import write_text_atomic
from spacegen.sfm.screened_pairs import screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("../outputs/sjt"))
    parser.add_argument(
        "--include-short", action="store_true", help="Also admit verified short windows"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Input directory separate from mapper output"
    )
    args = parser.parse_args()
    pairs = screen(args.root, args.include_short)
    if not pairs:
        parser.error("no screened cross-clip pairs")
    args.output.mkdir(parents=True, exist_ok=True)
    counts = Counter(f"{p['a'] + 1}-{p['b'] + 1}" for p in pairs)
    report = dict(
        include_short=args.include_short,
        counts=counts,
        matches=sum(len(p["matches"]) for p in pairs),
        min_preflight=min(p["provenance"]["preflight_inliers"] for p in pairs),
    )
    write_text_atomic(args.output / "pairs.json", json.dumps(pairs) + "\n")
    write_text_atomic(
        args.output / "provenance.json",
        json.dumps({**report, "pairs": [p["provenance"] for p in pairs]}, indent=2) + "\n",
    )
    print(report)


if __name__ == "__main__":
    main()
