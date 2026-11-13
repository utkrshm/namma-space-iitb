"""Command line: ``spacegen run <video|image folder> --out <dir>``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import PipelineConfig
from .pipeline import STAGES, run
from .presets import PRESETS, apply_overrides


def add_preset(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        help="named set of settings applied on the config file; --set overrides win",
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="spacegen", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    runner = commands.add_parser("run", help="Run the whole pipeline (resumable)")
    runner.add_argument("source", type=Path, help="Video file or folder of images")
    runner.add_argument("--out", type=Path, required=True, help="Run directory")
    runner.add_argument("--config", type=Path, help="TOML overriding configs/default.toml")
    runner.add_argument("--until", choices=STAGES, default="demo", help="last stage to run")
    runner.add_argument(
        "--from",
        dest="first",
        choices=STAGES,
        default="ingest",
        help="first stage to run (earlier stages must have finished in the run directory)",
    )
    runner.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Override one setting, e.g. --set splat.steps=7000 (value parsed as JSON)",
    )
    runner.add_argument("--device", default="cuda:0")
    add_preset(runner)

    bench = commands.add_parser("bench", help="Run and score the benchmark scenes")
    bench.add_argument("--data", type=Path, required=True, help="Benchmark data folder")
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--scenes", nargs="*", help="Subset of scene names")
    bench.add_argument("--config", type=Path)
    bench.add_argument("--set", action="append", default=[])
    bench.add_argument("--device", default="cuda:0")
    add_preset(bench)

    args = parser.parse_args(argv)
    config = apply_overrides(PipelineConfig.from_toml(args.config), args.preset, args.set)

    if args.command == "run":
        report = run(
            args.source, args.out, config, until=args.until, first=args.first, device=args.device
        )
        print(
            json.dumps(
                {
                    k: report.get(k)
                    for k in ("splat", "navmap", "pois", "viewer_bundle", "fill", "tour", "demo")
                },
                indent=1,
                default=str,
            )
        )
        return 0
    from .bench import run_benchmarks

    run_benchmarks(args.data, args.out, config, args.scenes, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
