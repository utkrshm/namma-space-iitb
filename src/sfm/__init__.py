"""SfM stage using the camera reconstruction implementation."""

import json

from ..contracts import StageContext
from .solve import Solution, load_solution, solve_cameras

__all__ = ["Solution", "load_solution", "run", "solve_cameras"]


def _manifest(report, pockettrack):
    manifest = {
        "frames": report.get("frames"),
        "registered": report.get("largest_model", {}).get("registered"),
    }
    if pockettrack:
        manifest["coordinate_frame"] = "pockettrack_floor_anchor_meters"
    return manifest


def run(ctx: StageContext) -> None:
    from src.camera_config import SfmConfig

    ctx.logger.info("Solving camera poses for ingested frames")
    settings = SfmConfig(**ctx.config["sfm"])
    ingest = ctx.output_root / "ingest"
    listing = json.loads((ingest / "frames.json").read_text())
    pockettrack = any("pockettrack" in frame for frame in listing["frames"])
    if pockettrack or listing.get("kind") == "pockettrack":
        from .pockettrack import run_pockettrack

        solver = run_pockettrack
    else:
        (ctx.output_root / "sfm" / "pockettrack_report.json").unlink(missing_ok=True)
        solver = solve_cameras
    report = solver(
        ctx.output_root / "ingest",
        ctx.stage_dir("sfm"),
        settings,
        device=ctx.config["runtime"].get("device", "cuda"),
        **(
            {
                key: ctx.config.get("pockettrack", {})[key]
                for key in ("matching_database", "pretriangulated_model")
                if key in ctx.config.get("pockettrack", {})
            }
            if pockettrack or listing.get("kind") == "pockettrack"
            else {}
        ),
    )
    manifest = _manifest(report, pockettrack or listing.get("kind") == "pockettrack")
    (ctx.output_root / "sfm" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
