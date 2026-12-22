"""Video ingest using the bundled motion-adaptive camera-engine schema."""

import json

from ..config import ingest_settings
from ..contracts import StageContext
from .frames import ingest
from .pockettrack import PocketTrackOptions, ingest_pockettrack, is_pockettrack

__all__ = ["ingest", "run"]


def run(ctx: StageContext) -> None:
    folder = ctx.stage_dir("ingest")
    settings = ingest_settings(ctx.config["ingest"])
    listing = (
        ingest_pockettrack(
            ctx.video,
            folder,
            settings,
            PocketTrackOptions(**ctx.config.get("pockettrack", {})),
            logger=ctx.logger,
        )
        if is_pockettrack(ctx.video)
        else ingest(ctx.video, folder, settings)
    )
    (folder / "manifest.json").write_text(
        json.dumps({"frames": len(listing["frames"]), "source": listing["source"]}, indent=2) + "\n"
    )
    ctx.logger.info("Ingest complete: %d frames", len(listing["frames"]))
