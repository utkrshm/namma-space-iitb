"""The whole pipeline: video or images → frames → cameras → depth → MVS → re-slice → splat →
audit → fill → tour → demo.

Every stage writes into its own folder under the run directory and is skipped when its
output already exists, so an interrupted run resumes where it stopped. Audit and fill are
redone when ``splat/scene.ply`` changed since they ran (``made_from``), and tour and demo
then render the splat, not a filled model from an older splat. ``report.json``
collects each stage's summary and the quality checks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .config import PipelineConfig
from .contracts import write_text_atomic
from .depth import align_depth_maps, compute_depth
from .ingest import ingest
from .sfm import load_solution, solve_cameras

STAGES = ("ingest", "sfm", "depth", "reslice", "splat", "audit", "fill", "tour", "demo")


class RunLog:
    """Print and append to ``<run>/log.txt`` with elapsed time."""

    def __init__(self, path: Path):
        self.path, self.started = path, time.perf_counter()

    def __call__(self, message: str) -> None:
        line = f"[{time.perf_counter() - self.started:8.0f}s] {message}"
        print(line, flush=True)
        with self.path.open("a") as stream:
            stream.write(line + "\n")


def run(
    source,
    output_dir,
    config: PipelineConfig | None = None,
    *,
    until: str = "demo",
    device: str = "cuda:0",
) -> dict:
    """Run the stages up to and including ``until``; returns the report."""
    config = config or PipelineConfig()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    log = RunLog(output / "log.txt")
    (output / "config.json").write_text(json.dumps(config.to_dict(), indent=1) + "\n")
    report_path = output / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report["source"] = str(Path(source).resolve())
    last = STAGES.index(until)

    def save():
        write_text_atomic(report_path, json.dumps(report, indent=1, default=str) + "\n")

    def timed(stage, function):
        log(f"stage {stage}")
        start = time.perf_counter()
        try:
            value = function()
        except Exception:
            elapsed = time.perf_counter() - start
            report.setdefault("failed_attempts", []).append({"stage": stage, "wall_s": elapsed})
            log(f"stage {stage} failed after {elapsed:.2f}s")
            save()
            raise
        elapsed = time.perf_counter() - start
        report.setdefault("timings_s", {}).setdefault(stage, elapsed)
        log(f"stage {stage} returned in {elapsed:.2f}s")
        save()
        return value

    listing = timed("ingest", lambda: ingest(source, output / "frames", config.ingest))
    report["ingest"] = {
        "kind": listing["kind"],
        "frames": len(listing["frames"]),
        "decoded_frames": listing.get("decoded_frames"),
        "motion_step": listing.get("motion_step"),
        "enhancement": listing.get("enhancement", "original"),
    }
    log(f"{len(listing['frames'])} frames")
    if last < 1:
        save()
        return report

    sfm = timed("sfm", lambda: solve_cameras(output / "frames", output / "sfm", config.sfm, device))
    report["sfm"] = {
        k: sfm[k] for k in ("frames", "pairs", "loop_check", "models", "largest_model")
    }
    log(f"registered {sfm['largest_model']['registered']}/{sfm['frames']} frames")
    solution = load_solution(output / "sfm", output / "frames")
    if last < 2:
        save()
        return report

    depth_dir = None
    if config.depth.enabled:

        def depth_stage():
            folder = compute_depth(solution.image_paths, output / "depth", config.depth, device)
            fits = align_depth_maps(solution, folder)
            report["depth"] = {"images": len(solution.image_paths), "metric_fits": len(fits)}
            return folder

        depth_dir = timed("depth", depth_stage)
        if config.mvs.enabled:
            from .mvs import compute_mvs

            report["mvs"] = timed(
                "mvs", lambda: compute_mvs(solution, depth_dir, config.mvs, device, log)
            )
    if last < 3:
        save()
        return report

    if config.audit.enabled and config.audit.reslice:
        from .reslice import reslice, with_extra_frames

        report["reslice"] = timed(
            "reslice", lambda: reslice(output, solution, depth_dir, config, device, log)
        )
        solution = with_extra_frames(solution, output)
    if last < 4:
        save()
        return report

    from .splat_stage import build_splat

    splat = timed("splat", lambda: build_splat(solution, output, config, depth_dir, device, log))
    report["splat"] = splat
    log(f"splat: {json.dumps(splat.get('val'))}")
    if last < 5:
        save()
        return report

    if config.audit.enabled:
        from .audit import audit_model

        report["audit"] = timed(
            "audit",
            lambda: audit_model(
                output, output / "splat", output / "audit", config.audit, device, log
            ),
        )
    if last < 6:
        save()
        return report

    if config.fill.enabled:
        from .fill import fill_gaps

        report["fill"] = timed("fill", lambda: fill_gaps(output, config, device, log))
    if last < 7:
        save()
        return report

    from .tour import render_tour

    report["tour"] = timed("tour", lambda: render_tour(output, config.tour, device, log))
    if last < 8:
        save()
        return report

    from .demo import render_demo

    report["demo"] = timed("demo", lambda: render_demo(output, config.demo, device, log))
    save()
    return report
