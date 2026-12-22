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
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path)
    source.add_argument("--pockettrack", type=Path, help="PocketTrack capture directory")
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
    if args.pockettrack is not None:
        from .ingest.pockettrack import is_pockettrack

        if not is_pockettrack(args.pockettrack):
            parser.error("--pockettrack must be a directory containing track.json and meta.json")
    input_path = args.pockettrack if args.pockettrack is not None else args.video
    if args.stage == "ingest" and input_path is None:
        parser.error("--video or --pockettrack is required for the ingest stage")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config.resolve())
    os.environ["MAKE_TWIN_CONFIG"] = str(args.config.resolve())
    if args.stage:
        run_one_stage(config, input_path, args.stage, args.timeout)
    else:
        if input_path is None:
            parser.error("--video or --pockettrack is required for a full pipeline run")
        run_pipeline(config, input_path, args.timeout)
