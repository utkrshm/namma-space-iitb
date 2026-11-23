"""The whole pipeline: video or images → frames → cameras → depth + stereo → re-slice → splat →
navigation map → points of interest → viewer bundle → audit → fill → tour → demo.

Every stage writes into its own folder under the run directory and is skipped when its
output already exists, so an interrupted run resumes where it stopped. Audit and fill are
redone when ``splat/scene.ply`` changed since they ran (``made_from``), and tour and demo
then render the splat, not a filled model from an older splat. ``navmap``, ``pois`` and
``viewer_bundle`` (`spacegen.nav_stages`) need only the cameras, depth and scene frame, so
they run also when the splat stage is not selected (``first`` after it) or failed; they are
redone when their inputs' key changed (``<folder>/stage.json``). ``first`` and ``until``
select a range of `STAGES`; stages before ``first`` are not run and must have finished
earlier. ``report.json`` collects each stage's summary and the quality checks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .config import PipelineConfig
from .contracts import write_text_atomic
from .depth import align_depth_maps, compute_depth
from .ingest import ingest
from .nav_stages import navmap_stage, pois_stage, viewer_bundle_stage
from .sfm import load_solution, solve_cameras
from .stereo import run_stereo

STAGES = (
    "ingest",
    "sfm",
    "depth",
    "reslice",
    "splat",
    "navmap",
    "pois",
    "viewer_bundle",
    "audit",
    "fill",
    "tour",
    "demo",
)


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
    first: str = "ingest",
    device: str = "cuda:0",
) -> dict:
    """Run the stages from ``first`` to ``until`` (both included); returns the report.

    ``source`` is only read by the ingest stage. Raises the splat stage's error after the
    navigation stages ran, when the splat failed.
    """
    config = config or PipelineConfig()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    log = RunLog(output / "log.txt")
    (output / "config.json").write_text(json.dumps(config.to_dict(), indent=1) + "\n")
    report_path = output / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report["source"] = str(Path(source).resolve())
    start, last = STAGES.index(first), STAGES.index(until)
    if start > last:
        raise ValueError(f"--from {first} is after --until {until}")

    def active(stage):
        return start <= STAGES.index(stage) <= last

    def save():
        write_text_atomic(report_path, json.dumps(report, indent=1, default=str) + "\n")

    def timed(stage, function):
        log(f"stage {stage}")
        began = time.perf_counter()
        value = function()
        report.setdefault("timings_s", {})[stage] = time.perf_counter() - began
        save()
        return value

    if active("ingest"):
        listing = timed("ingest", lambda: ingest(source, output / "frames", config.ingest))
        report["ingest"] = {
            "kind": listing["kind"],
            "frames": len(listing["frames"]),
            "decoded_frames": listing.get("decoded_frames"),
            "motion_step": listing.get("motion_step"),
        }
        log(f"{len(listing['frames'])} frames")
    if last < 1:
        return report

    if active("sfm"):
        sfm = timed(
            "sfm", lambda: solve_cameras(output / "frames", output / "sfm", config.sfm, device)
        )
        report["sfm"] = {
            k: sfm[k] for k in ("frames", "pairs", "loop_check", "models", "largest_model")
        }
        log(f"registered {sfm['largest_model']['registered']}/{sfm['frames']} frames")
    solution = load_solution(output / "sfm", output / "frames")
    if last < 2:
        return report

    depth_dir = output / "depth" if config.depth.enabled else None
    if depth_dir is not None and active("depth"):

        def depth_stage():
            folder = compute_depth(solution.image_paths, output / "depth", config.depth, device)
            fits = align_depth_maps(solution, folder)
            report["depth"] = {"images": len(solution.image_paths), "metric_fits": len(fits)}
            return folder

        depth_dir = timed("depth", depth_stage)
        stereo = timed(
            "stereo", lambda: run_stereo(solution, output, depth_dir, config, device, log)
        )
        if stereo is not None:
            report["stereo"] = stereo
            if stereo["source"] == "mvs":
                report["mvs"] = stereo
    if last < 3:
        return report

    if config.audit.enabled and config.audit.reslice:
        from .reslice import reslice, with_extra_frames

        if active("reslice"):
            report["reslice"] = timed(
                "reslice", lambda: reslice(output, solution, depth_dir, config, device, log)
            )
        solution = with_extra_frames(solution, output)
        if active("reslice") and depth_dir is not None:
            # Re-sliced frames need stereo depth too. MVSAnywhere's job lists every frame,
            # so it is redone when frames were added and reused when none were.
            from .stereo import choose_source, run_mvsanywhere

            if choose_source(config.depth, config.mvs.enabled, lambda _: None) == "mvsanywhere":
                report["stereo"] = {
                    "source": "mvsanywhere",
                    **timed("stereo_resliced", lambda: run_mvsanywhere(output, config.depth, log)),
                }
    if last < 4:
        return report

    splat_error = None
    if active("splat"):
        from .splat_stage import build_splat

        try:
            splat = timed(
                "splat", lambda: build_splat(solution, output, config, depth_dir, device, log)
            )
        except Exception as error:  # the navigation stages below do not need the splat
            splat_error = error
            report["splat"] = {"error": f"{type(error).__name__}: {error}"}
            log(f"splat failed: {error}; the navigation stages still run")
            save()
        else:
            report["splat"] = splat
            log(f"splat: {json.dumps(splat.get('val'))}")

    if active("navmap"):
        report["navmap"] = timed("navmap", lambda: navmap_stage(output, config, log))
    if active("pois"):
        report["pois"] = timed("pois", lambda: pois_stage(output, config, device, log))
    if active("viewer_bundle"):
        report["viewer_bundle"] = timed("viewer_bundle", lambda: viewer_bundle_stage(output, log))
    if splat_error is not None:
        raise splat_error
    if last < 8:
        return report

    if config.audit.enabled and active("audit"):
        from .audit import audit_model

        report["audit"] = timed(
            "audit",
            lambda: audit_model(
                output, output / "splat", output / "audit", config.audit, device, log
            ),
        )
    if last < 9:
        return report

    if config.fill.enabled and active("fill"):
        from .fill import fill_gaps

        report["fill"] = timed("fill", lambda: fill_gaps(output, config, device, log))
    if last < 10:
        return report

    if active("tour"):
        from .tour import render_tour

        report["tour"] = timed("tour", lambda: render_tour(output, config.tour, device, log))
    if last < 11:
        return report

    if active("demo"):
        from .demo import render_demo

        report["demo"] = timed("demo", lambda: render_demo(output, config.demo, device, log))
    save()
    return report
