"""Build, train and review a joint COLMAP snapshot using the root CUDA environment."""

import argparse
import sys
from pathlib import Path

from src.splatting import snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inspect", "prepare", "train", "report"))
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--source", type=Path, help="COLMAP model for inspect; inspection output for prepare"
    )
    parser.add_argument("--images", type=Path)
    parser.add_argument(
        "--metadata", type=Path, help="Directory containing partN/frames/frames.json"
    )
    parser.add_argument("--steps", type=int, default=14000)
    args = parser.parse_args()
    sys.path.extend(map(str, Path("spacegen/.venv/lib").glob("python*/site-packages")))
    if args.stage == "inspect":
        snapshot.inspect(args.source, args.output)
    elif args.stage == "prepare":
        snapshot.prepare(args.source, args.images, args.metadata, args.output)
    elif args.stage == "train":
        snapshot.train(args.output, args.steps)
    else:
        snapshot.report(args.output)


if __name__ == "__main__":
    main()
