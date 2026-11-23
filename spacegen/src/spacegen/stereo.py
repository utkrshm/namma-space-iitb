"""Stereo depth of the depth stage: own plane sweep (`spacegen.mvs`) or MVSAnywhere.

``DepthConfig.stereo`` chooses the source:

- ``"mvs"``: own plane sweep, ``<run>/depth/mvs/`` (when ``mvs.enabled``).
- ``"mvsanywhere"``: MVSAnywhere, ``<run>/depth/mvsa/``; a ``RuntimeError`` naming what is
  missing when the tools are not there.
- ``"auto"``: MVSAnywhere when the tools are there, else own MVS, with a log line.

MVSAnywhere (Izquierdo et al., CVPR 2025; github.com/nianticlabs/mvsanywhere) needs its own
Python environment. This module runs ``scripts/mvsanywhere_export.py`` in the current
interpreter (it writes the job file ``depth/mvsa_job.npz``: cameras, intrinsics, source
images) and ``scripts/mvsanywhere_infer.py`` in the configured interpreter
(``depth.mvsanywhere_python``; with ``--repo`` and ``--weights``), which writes
``depth/mvsa/<stem>.npy`` (float16 z-depth in SfM units on the depth grid, 0 = none) and
``depth/mvsa/mvsa.json``. The weights are licensed for non-commercial use only: that is
printed once per process. Resumable: the finished stage is skipped while the job file is
unchanged; after a kill the images already written (each file is renamed into place when
complete) are kept and only the rest is computed.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import DepthConfig

NON_COMMERCIAL_NOTICE = (
    "MVSAnywhere: its weights are licensed for non-commercial use only "
    "(github.com/nianticlabs/mvsanywhere); do not use these depth maps commercially."
)
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
_notice_printed = False


@dataclass(frozen=True)
class MvsaTools:
    """The MVSAnywhere environment: interpreter, repository and weights folder."""

    python: Path
    repo: Path
    weights: Path


def find_tools(config: DepthConfig) -> tuple[MvsaTools | None, str]:
    """``(tools, "")`` when MVSAnywhere can run, else ``(None, what is missing)``.

    Paths come from the config, else the environment variables ``SPACEGEN_MVSA_PYTHON``,
    ``SPACEGEN_MVSA_REPO`` and ``SPACEGEN_MVSA_WEIGHTS``. Only existence is checked here, not
    that the interpreter has torch; a failing script is reported by `run_mvsanywhere`.
    """
    python = config.mvsanywhere_python or os.environ.get("SPACEGEN_MVSA_PYTHON", "")
    repo = config.mvsanywhere_repo or os.environ.get("SPACEGEN_MVSA_REPO", "")
    weights = config.mvsanywhere_weights or os.environ.get("SPACEGEN_MVSA_WEIGHTS", "")

    missing = []
    if not python:
        missing.append("depth.mvsanywhere_python is not set")
    elif not Path(python).is_file():
        missing.append(f"interpreter {python} does not exist")
    if not repo:
        missing.append("depth.mvsanywhere_repo is not set")
    elif not (Path(repo) / "hubconf.py").is_file():
        missing.append(f"{repo} is not a clone of nianticlabs/mvsanywhere (no hubconf.py)")
    if not weights:
        missing.append("depth.mvsanywhere_weights is not set")
    elif not Path(weights).is_dir():
        missing.append(f"weights folder {weights} does not exist")
    for script in ("mvsanywhere_export.py", "mvsanywhere_infer.py"):
        if not (SCRIPTS / script).is_file():
            missing.append(f"{SCRIPTS / script} is missing")

    if missing:
        return None, "; ".join(missing)
    return MvsaTools(Path(python), Path(repo), Path(weights)), ""


def choose_source(config: DepthConfig, mvs_enabled: bool, log=print) -> str | None:
    """The stereo source to run: ``"mvs"``, ``"mvsanywhere"`` or None (none).

    Raises ``ValueError`` for an unknown ``config.stereo`` and ``RuntimeError`` when
    ``"mvsanywhere"`` is asked for and the tools are missing.
    """
    if config.stereo not in ("mvs", "mvsanywhere", "auto"):
        raise ValueError(f"depth.stereo must be mvs, mvsanywhere or auto, not {config.stereo!r}")
    if config.stereo == "mvs":
        return "mvs" if mvs_enabled else None

    tools, reason = find_tools(config)
    if tools is not None:
        return "mvsanywhere"
    if config.stereo == "mvsanywhere":
        raise RuntimeError(f"depth.stereo = mvsanywhere, but MVSAnywhere cannot run: {reason}")
    log(f"stereo: MVSAnywhere not available ({reason}); using own MVS")
    return "mvs" if mvs_enabled else None


def job_hash(job_path) -> str:
    """Content hash of the job file: per-image outputs belong to exactly one job."""
    digest = hashlib.sha256()
    with open(job_path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_mvsanywhere(run, config: DepthConfig, log=print) -> dict:
    """Write ``<run>/depth/mvsa/`` with MVSAnywhere; returns its summary (``mvsa.json``).

    ``run`` is the run folder (``frames/``, ``sfm/``, ``depth/``). A finished stage whose job
    file is unchanged is reused. Raises ``RuntimeError`` when the tools are missing or a
    script fails (its output is in the log).
    """
    global _notice_printed

    tools, reason = find_tools(config)
    if tools is None:
        raise RuntimeError(f"MVSAnywhere cannot run: {reason}")
    if not _notice_printed:
        log(NON_COMMERCIAL_NOTICE)
        _notice_printed = True

    run = Path(run).resolve()
    depth = run / "depth"
    target = depth / "mvsa"
    job = depth / "mvsa_job.npz"
    done = target / "mvsa.json"
    stamp = target / "job.sha256"

    _run([sys.executable, str(SCRIPTS / "mvsanywhere_export.py"), str(run),
          "--sources", str(config.mvsanywhere_sources)], log)  # fmt: skip
    digest = job_hash(job)

    if done.exists() and stamp.exists() and stamp.read_text().strip() == digest:
        log("stereo: MVSAnywhere depth is up to date")
        return json.loads(done.read_text())["summary"]

    if not stamp.exists() or stamp.read_text().strip() != digest:
        # Another job (cameras or sources changed): its images do not belong to this one.
        for old in list(target.glob("*.npy")) + list(target.glob("*.json")):
            old.unlink()
        target.mkdir(parents=True, exist_ok=True)
        stamp.write_text(digest + "\n")

    _run([str(tools.python), str(SCRIPTS / "mvsanywhere_infer.py"), str(run),
          "--repo", str(tools.repo), "--weights", str(tools.weights),
          "--long-side", str(config.mvsanywhere_long_side)], log)  # fmt: skip
    return json.loads(done.read_text())["summary"]


def _run(command: list[str], log) -> None:
    """Run ``command``, streaming its output into ``log``; ``RuntimeError`` on failure."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in process.stdout:
        lines.append(line.rstrip())
        log("stereo: " + lines[-1])
    if process.wait() != 0:
        raise RuntimeError(
            f"{Path(command[1]).name} failed (exit {process.returncode}): " + " | ".join(lines[-5:])
        )


def run_stereo(solution, run, depth_dir, config, device, log=print) -> dict | None:
    """The depth stage's stereo part: runs the source `choose_source` picks; its summary,
    or None when stereo is off. ``config`` is the whole `PipelineConfig`."""
    source = choose_source(config.depth, config.mvs.enabled, log)
    if source == "mvsanywhere":
        return {"source": "mvsanywhere", **run_mvsanywhere(run, config.depth, log=log)}
    if source == "mvs":
        from .mvs import compute_mvs

        return {"source": "mvs", **compute_mvs(solution, depth_dir, config.mvs, device, log)}
    return None


__all__ = ["MvsaTools", "choose_source", "find_tools", "run_mvsanywhere", "run_stereo"]
