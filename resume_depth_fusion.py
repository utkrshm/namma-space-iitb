"""Resume a failed depth fusion without rerunning models or overwriting its evidence."""

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from src.camera_contracts import write_text_atomic
from src.config import load_config
from src.contracts import StageContext
from src.depth.geometry import choose_sources
from src.depth.pipeline import fuse_cached_depth, sha256
from src.models.registry import get_model_paths
from src.pipeline import _artifacts, _fingerprint, _lineage_valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--accept-unverified-history", action="store_true")
    args = parser.parse_args()
    if not args.accept_unverified_history:
        parser.error(
            "original inference did not record weight or raw-map hashes; "
            "explicitly accept this limitation"
        )
    config = (
        json.loads(args.config.read_text())
        if args.config.suffix == ".json"
        else load_config(args.config.resolve())
    )
    scene = Path(config["scene"]["output_dir"]) / config["scene"]["id"]
    logs, folder = scene / "logs", scene / "depth"
    timings_path = scene / "timings.json"
    timings = json.loads(timings_path.read_text())
    previous = timings["depth"]
    snapshot = json.loads((logs / "depth.config.json").read_text())
    if previous.get("status") != "failed" or config != snapshot or config != previous.get("config"):
        raise ValueError("failed depth record, snapshot and active config must match exactly")
    if not _lineage_valid("sfm", timings, scene):
        raise ValueError("SfM/input lineage is invalid")
    video = previous.get("video")
    fp = _fingerprint({"config": config, "dependencies": {"sfm": _artifacts(scene / "sfm")}}, video)
    if (
        fp != previous.get("fingerprint")
        or previous.get("dependencies", {}).get("sfm") != timings["sfm"]["fingerprint"]
    ):
        raise ValueError("failed depth input fingerprint or SfM dependency changed")
    stderr = logs / "depth.stderr.log"
    text = stderr.read_text()
    if (
        "SILICA masks and disparity: 100%" not in text
        or "no valid depth after actual inference and alignment" not in text
    ):
        raise ValueError("original log does not establish completed inference and failed fusion")
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("resume_depth")
    handler = logging.FileHandler(logs / "depth.resume.log", mode="a")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.info("Checking cached inference for fusion resume")
    ctx = StageContext(config, Path(video) if video else Path(), scene, logger)
    solution = ctx.load_solution()
    stems = [p.stem for p in solution.image_paths]
    if len(set(stems)) != len(stems):
        raise ValueError("duplicate image stems")
    long_side = int(config.get("depth", {}).get("max_long_side", 640))
    shapes = [
        tuple(
            max(32, round(n * min(1.0, long_side / max(c.height, c.width)) / 32) * 32)
            for n in (c.height, c.width)
        )
        for c in solution.cameras
    ]
    for name, keys in (
        ("mono", ("inverse_depth",)),
        ("mvsa", ("depth",)),
        ("silica", ("disparity", "reflective_mask")),
    ):
        if {p.name for p in (folder / name).glob("*.npz")} != {f"{s}.npz" for s in stems}:
            raise ValueError(f"incomplete or unexpected {name} cached files")
        for stem, shape in zip(stems, shapes, strict=True):
            with np.load(folder / name / f"{stem}.npz", allow_pickle=False) as data:
                if any(key not in data or data[key].shape != shape for key in keys):
                    raise ValueError(f"invalid {name} shape/keys: {stem}")
                if name == "silica" and data["reflective_mask"].dtype != bool:
                    raise ValueError(f"invalid mask dtype: {stem}")
    registry = get_model_paths()
    assets = config.get("models", {})
    paths = {
        "da2_weights": Path(assets.get("da2_weights") or registry.weights("da2")),
        "mvsa_repo": Path(assets.get("mvsa_repo") or registry.code("mvsanywhere")),
        "mvsa_weights": Path(assets.get("mvsa_weights") or registry.weights("mvsanywhere")),
        "silica_weights": Path(
            assets.get("silica_weights") or assets.get("silica_model") or registry.weights("silica")
        ),
    }
    if any(not p.is_dir() for p in paths.values()):
        raise FileNotFoundError("configured model assets missing")
    cfg = config.get("depth", {})
    plan = choose_sources(
        solution,
        int(cfg.get("sources", 7)),
        float(cfg.get("min_angle_deg", 1)),
        float(cfg.get("max_angle_deg", 45)),
    )
    archive = scene / "depth.failed-original"
    if archive.exists():
        raise FileExistsError(f"refusing to overwrite {archive}")
    original_hashes = {name: _artifacts(folder / name) for name in ("mono", "mvsa", "silica")}
    started, wall = time.monotonic(), time.time()
    folder.rename(archive)
    folder.mkdir()
    for name in original_hashes:
        (folder / name).mkdir()
        for path in (archive / name).glob("*.npz"):
            os.link(path, folder / name / path.name)
    record = {
        **previous,
        "status": "running",
        "started": wall,
        "resume_from": str(archive),
        "original_failed_record": previous,
    }
    timings["depth"] = record
    write_text_atomic(timings_path, json.dumps(timings, indent=2) + "\n")
    try:
        manifest = fuse_cached_depth(solution, folder, config, logger, shapes, plan, paths)
        manifest["resume_provenance"] = {
            "failed_record": previous,
            "original_stderr_sha256": sha256(stderr),
            "raw_sha256_captured_at_resume": original_hashes,
            "limitation": "Historical raw map and model weight hashes were not recorded "
            "at inference; current signatures cannot prove historical identity.",
        }
        write_text_atomic(
            folder / "manifest.json", json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        record.update(
            status="complete", seconds=time.monotonic() - started, artifacts=_artifacts(folder)
        )
    except BaseException as exc:
        record.update(status="failed", seconds=time.monotonic() - started, error=str(exc))
        raise
    finally:
        write_text_atomic(timings_path, json.dumps(timings, indent=2) + "\n")


if __name__ == "__main__":
    main()
