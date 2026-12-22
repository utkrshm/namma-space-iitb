"""Build independent CPU GLOMAP windows from cached COLMAP block databases."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Dataset with partN directories")
    parser.add_argument("--out", "--output", type=Path, help="Maps (default: ROOT/overnight)")
    parser.add_argument("--plan-only", action="store_true", help="Write plans without mapping")
    parser.add_argument("--only", nargs="+", help="Map only these window IDs, e.g. p1_000 p2_001")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    os.environ.update(
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS="1"
    )
    from spacegen.sfm.revisit_windows import build_windows

    build_windows(
        args.root, args.out or args.root / "overnight", args.only, args.plan_only, args.threads
    )


if __name__ == "__main__":
    main()
