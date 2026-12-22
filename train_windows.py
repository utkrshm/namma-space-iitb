"""Overlapping window experiment on a previously trained snapshot."""

import argparse
import sys
from pathlib import Path

from src.splatting import windows

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--stage", choices=["train", "report"], default="train")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    sys.path.extend(map(str, Path("spacegen/.venv/lib").glob("python*/site-packages")))
    if args.stage == "train":
        windows.train_all(args.source, args.output, args.steps)
    else:
        from src.splatting.window_report import compare

        compare(args.source, args.output, args.partial)
