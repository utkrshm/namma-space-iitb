"""Video ingest using the bundled motion-adaptive camera-engine schema."""

import json

from ..config import ingest_settings
from ..contracts import StageContext
from .frames import ingest

__all__ = ["ingest", "run"]


def run(ctx: StageContext) -> None:
    folder = ctx.stage_dir("ingest")
    listing = ingest(ctx.video, folder, ingest_settings(ctx.config["ingest"]))
    (folder / "manifest.json").write_text(
        json.dumps({"frames": len(listing["frames"]), "source": listing["source"]}, indent=2) + "\n"
    )
    ctx.logger.info("Ingest complete: %d frames", len(listing["frames"]))
