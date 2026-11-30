"""Seven subprocess-isolated stages with artifact-validated resume records."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from src.camera_contracts import write_text_atomic

from .runtime import run_logged

STAGES = ("ingest", "sfm", "depth", "geometry", "training", "labeling", "bundle")
DEPENDENCIES = {
    "ingest": (),
    "sfm": ("ingest",),
    "depth": ("sfm",),
    "geometry": ("depth", "sfm"),
    "training": ("depth", "sfm"),
    "labeling": ("geometry", "sfm"),
    "bundle": ("geometry", "training", "labeling", "sfm"),
}


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprint(config, video):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode())
    if video:
        path = Path(video).resolve()
        digest.update(str(path).encode())
        if path.is_dir():
            for item in sorted(p for p in path.iterdir() if p.is_file()):
                digest.update(item.name.encode())
                digest.update(_hash_file(item).encode())
        else:
            digest.update(_hash_file(path).encode())
    return digest.hexdigest()


def _artifacts(folder):
    return {
        str(path.relative_to(folder)): _hash_file(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file() and not path.name.endswith(".tmp")
    }


def _lineage_valid(stage, timings, output, seen=None):
    """Validate recorded producer fingerprints recursively, including config/input."""
    seen = set() if seen is None else seen
    if stage in seen:
        return False
    seen.add(stage)
    record = timings.get(stage, {})
    if record.get("status") != "complete" or not record.get("fingerprint"):
        return False
    config = record.get("config")
    if not isinstance(config, dict):
        return False
    folder = output / stage
    if not (folder / "manifest.json").is_file() or record.get("artifacts") != _artifacts(folder):
        return False
    for dep in DEPENDENCIES[stage]:
        if not _lineage_valid(dep, timings, output, seen.copy()):
            return False
        expected = record.get("dependencies", {}).get(dep)
        if expected != timings[dep].get("fingerprint"):
            return False
    expected_fp = _fingerprint(
        {
            "config": config,
            "dependencies": {dep: _artifacts(output / dep) for dep in DEPENDENCIES[stage]},
        },
        record.get("video"),
    )
    if expected_fp != record["fingerprint"]:
        return False
    if any(
        record.get("dependencies", {}).get(dep) != timings[dep].get("fingerprint")
        for dep in DEPENDENCIES[stage]
    ):
        return False
    return True


def _run(config, video, stage, timeout=None):
    """Also record preflight/hash failures before a worker can be started."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}")
    started, wall_started = time.monotonic(), time.time()
    try:
        return _run_stage(config, video, stage, timeout)
    except BaseException as error:
        output = Path(config["scene"].get("output_dir", "outputs")) / config["scene"]["id"]
        output.mkdir(parents=True, exist_ok=True)
        path = output / "timings.json"
        timings = json.loads(path.read_text()) if path.exists() else {}
        record = timings.get(stage, {})
        if record.get("status") != "skipped" and record.get("started", 0) < wall_started:
            timings[stage] = {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "started": wall_started,
                "seconds": time.monotonic() - started,
                "error": str(error),
            }
            write_text_atomic(path, json.dumps(timings, indent=2) + "\n")
        raise


def _run_stage(config, video, stage, timeout=None):
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}")
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("stage timeout must be positive")
    output = Path(config["scene"].get("output_dir", "outputs")) / config["scene"]["id"]
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    log = logging.getLogger(f"src.{stage}")
    log.info("Checking %s inputs and artifact hashes", stage)
    record_path = output / "timings.json"
    timings = json.loads(record_path.read_text()) if record_path.exists() else {}
    missing = []
    for dep in DEPENDENCIES[stage]:
        manifest = output / dep / "manifest.json"
        recorded = timings.get(dep, {})
        if not manifest.is_file() or recorded.get("status") not in (None, "complete"):
            missing.append(dep)
        elif not _lineage_valid(dep, timings, output):
            missing.append(
                f"{dep} (stale dependency lineage; rerun producer stage {dep} "
                "and downstream stages)"
            )
    if missing:
        timings[stage] = {
            "status": "skipped",
            "seconds": 0.0,
            "error": f"Missing or invalid dependencies: {missing}",
        }
        write_text_atomic(record_path, json.dumps(timings, indent=2) + "\n")
        raise RuntimeError(f"Cannot run {stage}: missing dependency manifests: {missing}")
    dependencies = {dep: _artifacts(output / dep) for dep in DEPENDENCIES[stage]}
    fp = _fingerprint({"config": config, "dependencies": dependencies}, video)
    previous = timings.get(stage, {})
    folder = output / stage
    if (
        config.get("runtime", {}).get("resume", True)
        and previous.get("fingerprint") == fp
        and previous.get("status") == "complete"
    ):
        if (folder / "manifest.json").is_file() and previous.get("artifacts") == _artifacts(folder):
            log.info("resume: validated artifact hashes for %s", stage)
            return
    snapshot = logs / f"{stage}.config.json"
    write_text_atomic(snapshot, json.dumps(config, default=str, indent=2) + "\n")
    command = [
        sys.executable,
        "-u",
        "-c",
        "import json,sys; from src.pipeline import execute_stage; "
        "execute_stage(json.load(open(sys.argv[1])), sys.argv[2] or None, sys.argv[3])",
        str(snapshot.resolve()),
        str(Path(video).resolve()) if video else "",
        stage,
    ]
    started = time.monotonic()
    record = {
        "status": "running",
        "fingerprint": fp,
        "config": config,
        "video": str(Path(video).resolve()) if video else None,
        "dependencies": {dep: timings[dep]["fingerprint"] for dep in DEPENDENCIES[stage]},
        "started": time.time(),
    }
    timings[stage] = record
    write_text_atomic(record_path, json.dumps(timings, indent=2) + "\n")
    log.info("Starting %s (%d/%d): logs in %s", stage, STAGES.index(stage) + 1, len(STAGES), logs)
    try:
        # Stages have internal caches. Clear stale outputs rather than letting an old
        # model silently survive changed frames, settings, or interrupted stage writes.
        if folder.exists():
            import shutil

            shutil.rmtree(folder)
        run_logged(
            command,
            logs / f"{stage}.stdout.log",
            logs / f"{stage}.stderr.log",
            timeout=timeout,
            label=stage,
            env={
                **os.environ,
                "MAKE_TWIN_INTERNAL": "1",
                "PYTHONUNBUFFERED": "1",
                "PYTHONPATH": os.pathsep.join(str(Path(p or ".").resolve()) for p in sys.path),
            },
        )
        manifest = folder / "manifest.json"
        if not manifest.is_file():
            raise RuntimeError(f"Stage {stage} exited without writing {manifest}")
        json.loads(manifest.read_text())
        record.update(
            status="complete", seconds=time.monotonic() - started, artifacts=_artifacts(folder)
        )
        log.info(
            "Completed %s in %.1fs (%d hashed artifacts)",
            stage,
            record["seconds"],
            len(record["artifacts"]),
        )
    except subprocess.TimeoutExpired:
        record.update(status="timeout", seconds=time.monotonic() - started)
        log.error("Stage %s exceeded timeout %.1fs; worker process group killed", stage, timeout)
        raise
    except KeyboardInterrupt:
        record.update(status="interrupted", seconds=time.monotonic() - started)
        raise
    except Exception as error:
        record.update(status="failed", seconds=time.monotonic() - started, error=str(error))
        log.error("Stage %s failed; see %s", stage, logs / f"{stage}.stderr.log")
        raise
    finally:
        write_text_atomic(record_path, json.dumps(timings, indent=2) + "\n")


def run_one_stage(config, video, stage, timeout=None):
    _run(config, video, stage, timeout)


def execute_stage(config, video, stage):
    """Import only the chosen adapter, then execute the StageContext contract."""
    from .contracts import StageContext

    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output = Path(config["scene"].get("output_dir", "outputs")) / config["scene"]["id"]
    context = StageContext(
        config, Path(video) if video else Path(), output, logging.getLogger(f"src.{stage}")
    )
    importlib.import_module(f"src.{stage}").run(context)


def run_pipeline(config, video, timeout=None):
    for index, stage in enumerate(STAGES):
        try:
            _run(config, video, stage, timeout)
        except BaseException:
            output = Path(config["scene"].get("output_dir", "outputs")) / config["scene"]["id"]
            record_path = output / "timings.json"
            timings = json.loads(record_path.read_text()) if record_path.exists() else {}
            for remaining in STAGES[index + 1 :]:
                timings[remaining] = {
                    "status": "skipped",
                    "seconds": 0.0,
                    "error": f"Pipeline stopped at {stage}",
                }
            write_text_atomic(record_path, json.dumps(timings, indent=2) + "\n")
            raise
