"""SfM stage using the camera reconstruction implementation."""

import json

from ..contracts import StageContext
from .solve import Solution, load_solution, solve_cameras

__all__ = ["Solution", "load_solution", "run", "solve_cameras"]


def run(ctx: StageContext) -> None:
    from src.camera_config import SfmConfig

    ctx.logger.info("Solving camera poses for ingested frames")
    settings = SfmConfig(**ctx.config["sfm"])
    report = solve_cameras(
        ctx.output_root / "ingest",
        ctx.stage_dir("sfm"),
        settings,
        device=ctx.config["runtime"].get("device", "cuda"),
    )
    manifest = {
        "frames": report.get("frames"),
        "registered": report.get("largest_model", {}).get("registered"),
    }
    (ctx.output_root / "sfm" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
