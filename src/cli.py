"""Command line entry point."""

import argparse
import logging
import math
import os
from pathlib import Path

from .config import load_config
from .pipeline import run_one_stage, run_pipeline


def main(argv=None):
    parser = argparse.ArgumentParser(prog="make-twin")
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--video", type=Path)
    parser.add_argument(
        "--stage", choices=["ingest", "sfm", "depth", "geometry", "training", "labeling", "bundle"]
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Live per-stage timeout in seconds (not saved in TOML)",
    )
    args = parser.parse_args(argv)
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("--timeout must be positive")
    if args.stage == "ingest" and args.video is None:
        parser.error("--video is required for the ingest stage")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config.resolve())
    os.environ["MAKE_TWIN_CONFIG"] = str(args.config.resolve())
    if args.stage:
        run_one_stage(config, args.video, args.stage, args.timeout)
    else:
        if args.video is None:
            parser.error("--video is required for a full pipeline run")
        run_pipeline(config, args.video, args.timeout)
