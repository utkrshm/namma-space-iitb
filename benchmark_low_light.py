"""Prepare matched image variants and run the experimental COLMAP comparison."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Export the same selected frames in each variant")
    prepare.add_argument("video", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--start", type=float, required=True)
    prepare.add_argument("--end", type=float, required=True)
    prepare.add_argument("--interval", type=float, default=0.5)
    bench = sub.add_parser("run", help="Run full-image and overlapping COLMAP comparisons")
    bench.add_argument("capture", type=Path, help="Directory produced by prepare")
    bench.add_argument("output", type=Path)
    bench.add_argument("--colmap-python", type=Path, required=True)
    bench.add_argument("--overlap", type=int, default=40, help="Number of duplicate frames")
    bench.add_argument("--threads", type=int, default=8, help="Worker threads per solve")
    bench.add_argument("--gpu-share", type=float, default=0.5, help="Fraction before the split")
    bench.add_argument("--cpu-full", action="store_true", help="Also time a single full CPU run")
    inspect = sub.add_parser("inspect", help="Write image comparisons and a per-frame report")
    inspect.add_argument("capture", type=Path)
    inspect.add_argument("output", type=Path, help="Directory produced by run")
    args = parser.parse_args()

    if args.command == "prepare":
        import cv2

        from src import prepare_low_light_capture

        cv2.setNumThreads(2)
        prepare_low_light_capture(args.video, args.output, args.start, args.end, args.interval)
    elif args.command == "run":
        from src import benchmark_low_light

        benchmark_low_light(
            args.capture,
            args.output,
            args.colmap_python,
            args.overlap,
            args.threads,
            args.gpu_share,
            args.cpu_full,
        )
    else:
        from src import inspect_low_light_benchmark

        inspect_low_light_benchmark(args.capture, args.output)


if __name__ == "__main__":
    main()
