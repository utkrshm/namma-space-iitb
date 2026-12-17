"""Standalone learned depth stage (no plane or normal priors)."""

import json

from ..contracts import StageContext
from .fusion import fit_inverse_depth, fuse_depth

__all__ = ["fit_inverse_depth", "fuse_depth", "run"]


def run(ctx: StageContext) -> None:
    frames = json.loads((ctx.output_root / "ingest" / "frames.json").read_text())
    if frames.get("kind") == "pockettrack" and ctx.config.get("depth", {}).get(
        "metres_per_unit", 1
    ) != 1:
        raise ValueError("PocketTrack requires depth.metres_per_unit=1")

    from .pipeline import compute_depth

    compute_depth(ctx.load_solution(), ctx.stage_dir("depth"), ctx.config, ctx.logger)
