"""Pipeline stages after the splat: ``navmap``, ``pois`` and ``viewer_bundle``.

They need only the camera solve, the depth maps and the scene frame, never the splat, so
`spacegen.pipeline` runs them also when the splat stage is skipped or failed. Each stage is
a thin call of the public function of its module and writes into its own folder of the run:

=================  =========================  ==========================================
stage              folder                     module function
=================  =========================  ==========================================
``navmap``         ``<run>/nav/``             `spacegen.navmap.build_run`
``pois``           ``<run>/pois/``,           `spacegen.pois.build_run` (manual names:
                   ``<run>/nav_demo.html``    ``<run>/pois_manual.json``)
``viewer_bundle``  ``<run>/viewer/``          `spacegen.viewer_export.export_bundle`
=================  =========================  ==========================================

Resumability. A finished stage leaves ``<folder>/stage.json`` with ``key``, a hash of its
inputs (the settings of its config section and the name, size and modification time of
every input file, see `signature`), and its ``summary``. The stage is skipped while its
output files exist and the key is unchanged. The record is deleted before the stage
starts and written last, atomically, so a stage killed half way is redone in full.

``<run>/scene_frame.json`` is made or refreshed first (`spacegen.scene_frame.run_frame`),
so the floor, scale and the grid always follow the current floor rule.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path

from .config import PipelineConfig
from .contracts import write_text_atomic

RECORD = "stage.json"
# Files of the depth folder that `navmap.load_depth`, `navmap.load_openings` and the scene
# frame read; other files there (previews, per-frame planes) do not change the stages.
DEPTH_INPUTS = ("*.npy", "alignment.json", "reflectors.json", "mvsa", "mvs", "confidence")


def _entries(path: Path, patterns: Iterable[str] | None) -> list[Path]:
    """Files under ``path`` (a file, or a folder searched recursively), following links.
    For a folder, ``patterns`` limits the top level (a pattern naming a folder takes it whole)."""
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []
    found: list[Path] = []
    for pattern in patterns or ("**/*",):
        for item in sorted(path.glob(pattern)):
            found += (
                [p for p in sorted(item.rglob("*")) if p.is_file()] if item.is_dir() else [item]
            )
    return [p for p in dict.fromkeys(found) if p.is_file()]


def signature(inputs: Iterable[tuple[Path, Iterable[str] | None]]) -> str:
    """Hash of the names, sizes and modification times of the input files.

    ``inputs`` is a list of ``(path, patterns)``; a missing path counts as no files.
    Links are followed, so a run folder made of links to another run (a twin) gives the
    same signature as long as the linked files do not change.
    """
    digest = hashlib.sha256()
    for root, patterns in inputs:
        root = Path(root)
        for path in _entries(root, patterns):
            stat = path.stat()
            relative = path.name if root.is_file() else path.relative_to(root).as_posix()
            digest.update(f"{root.name}/{relative}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def stage_key(config_section: dict, inputs: Iterable[tuple[Path, Iterable[str] | None]]) -> str:
    """The key of a stage: its settings and input files."""
    text = json.dumps(config_section, sort_keys=True, default=str)
    return hashlib.sha256((text + signature(inputs)).encode()).hexdigest()


def run_cached(
    stage: str,
    folder,
    key: str,
    outputs: Iterable[Path],
    work: Callable[[], dict],
    log=print,
    force: bool = False,
) -> dict:
    """Run ``work`` (returns a JSON-able summary) unless ``<folder>/stage.json`` holds
    ``key`` and every path of ``outputs`` exists; returns the summary, with ``"skipped":
    True`` when it was reused."""
    record_path = Path(folder) / RECORD
    outputs = list(outputs)
    if not force and record_path.exists() and all(Path(p).exists() for p in outputs):
        try:
            record = json.loads(record_path.read_text())
        except json.JSONDecodeError:
            record = {}
        if record.get("key") == key:
            log(f"{stage}: up to date, skipped")
            return {**record["summary"], "skipped": True}

    record_path.unlink(missing_ok=True)
    started = time.perf_counter()
    summary = work()

    Path(folder).mkdir(parents=True, exist_ok=True)
    record = {
        "stage": stage,
        "key": key,
        "summary": summary,
        "seconds": time.perf_counter() - started,
    }
    write_text_atomic(record_path, json.dumps(record, indent=1, default=str) + "\n")
    return {**summary, "skipped": False}


def _solution_inputs(run: Path) -> list[tuple[Path, Iterable[str] | None]]:
    """Camera solve inputs shared by all three stages."""
    return [
        (run / "sfm" / "undistorted" / "sparse", None),
        (run / "frames" / "frames.json", None),
        (run / "reslice" / "extra.json", None),
        (run / "scene_frame.json", None),
        (run / "depth", DEPTH_INPUTS),
    ]


def current_scene_frame(run: Path) -> Path:
    """Make ``<run>/scene_frame.json`` current (`spacegen.scene_frame.run_frame`)."""
    from .reslice import run_solution
    from .scene_frame import run_frame

    run_frame(run, run_solution(run).cameras)
    return run / "scene_frame.json"


def navmap_stage(run, config: PipelineConfig, log=print, force: bool = False) -> dict:
    """``<run>/nav/`` (walkable grid, previews, sample routes); returns the grid statistics."""
    from .navmap import build_run

    run = Path(run)
    current_scene_frame(run)
    key = stage_key(asdict(config.navmap), _solution_inputs(run))

    def work():
        grid = build_run(run, None, config.navmap, None, log)
        return {"stats": grid.stats}

    return run_cached(
        "navmap", run / "nav", key, [run / "nav" / "grid.json", run / "nav" / "grid.npz"],
        work, log, force,
    )  # fmt: skip


def pois_stage(
    run, config: PipelineConfig, device: str = "cuda:0", log=print, force: bool = False
) -> dict:
    """``<run>/pois/`` and ``<run>/nav_demo.html`` (POIs, rooms, search demo); the manual
    layer is ``<run>/pois_manual.json`` when present. Returns the contract's statistics."""
    from .pois import build_run

    run = Path(run)
    current_scene_frame(run)
    inputs = [
        *_solution_inputs(run),
        (run / "nav" / "grid.json", None),
        (run / "nav" / "grid.npz", None),
        (run / "pois_manual.json", None),
    ]
    key = stage_key(asdict(config.pois), inputs)

    def work():
        manual = run / "pois_manual.json"
        contract = build_run(
            run, None, config.pois, manual if manual.exists() else None, run / "nav", device, log
        )
        return {"stats": contract["stats"]}

    return run_cached(
        "pois", run / "pois", key, [run / "pois" / "pois.json", run / "nav_demo.html"],
        work, log, force,
    )  # fmt: skip


def viewer_bundle_stage(run, log=print, force: bool = False) -> dict:
    """``<run>/viewer/nav_bundle.json`` + ``thumbs/``. The viewer-space matrix is repeated
    from ``scene_frame.json`` and ``splat/scene.ply`` when that exists (see
    `spacegen.viewer_export`), else left to the viewer."""
    from .viewer_export import export_bundle

    run = Path(run)
    frame = current_scene_frame(run)
    ply = run / "splat" / "scene.ply"
    inputs = [
        (run / "nav" / "grid.json", None),
        (run / "nav" / "grid.npz", None),
        (run / "pois" / "pois.json", None),
        (run / "pois" / "thumbs", None),
        (frame, None),
        (ply, None),
    ]
    key = stage_key({"splat_ply": ply.exists()}, inputs)

    def work():
        result = export_bundle(
            run.name, run / "nav", run / "pois", run / "viewer",
            scene_frame=frame, splat_ply=ply if ply.exists() else None,
        )  # fmt: skip
        log(f"viewer_bundle: {result}")
        return result

    return run_cached(
        "viewer_bundle", run / "viewer", key, [run / "viewer" / "nav_bundle.json"],
        work, log, force,
    )  # fmt: skip
