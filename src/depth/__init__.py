"""Standalone learned depth stage (no plane or normal priors)."""

from ..contracts import StageContext
from .fusion import fit_inverse_depth, fuse_depth

__all__ = ["fit_inverse_depth", "fuse_depth", "run"]


def run(ctx: StageContext) -> None:
    from .pipeline import compute_depth

    compute_depth(ctx.load_solution(), ctx.stage_dir("depth"), ctx.config, ctx.logger)
