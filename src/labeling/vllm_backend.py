"""Run label inference for many frames at once through vLLM (see vllm_worker.py).

vLLM lives in its own environment (`labeling.vllm_python`) because it pins a different torch
than the pipeline. This module only writes the request file, runs the worker and reads results.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

WORKER = Path(__file__).with_name("vllm_worker.py")
DEFAULT_VLLM_PYTHON = "/home/utkarsh/vllm-env/bin/python"


def run_vllm(jobs, work_dir, model_path, config, logger):
    """Answer every job; returns ({key: parsed answer or None}, {key: raw model text}).

    jobs: [{"key": int, "images": [str], "prompt": str, "retry_prompt": str}]
    Results are kept in `work_dir/vllm_results.jsonl`, so a rerun only asks unanswered frames.
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    requests, results = work_dir / "vllm_requests.jsonl", work_dir / "vllm_results.jsonl"
    requests.write_text("".join(json.dumps(job) + "\n" for job in jobs))

    python = config.get("vllm_python", DEFAULT_VLLM_PYTHON)
    if not Path(python).is_file():
        raise FileNotFoundError(f"labeling.vllm_python does not exist: {python}")
    command = [
        python,
        str(WORKER),
        str(requests),
        str(results),
        str(model_path),
        "--long-side",
        str(int(config.get("long_side", 1024))),
        "--max-new-tokens",
        str(int(config.get("max_new_tokens", 1536))),
    ]
    # FlashInfer's sampler compiles itself with nvcc on first use; vLLM's own sampler needs none.
    env = dict(
        os.environ, VLLM_USE_FLASHINFER_SAMPLER=os.environ.get("VLLM_USE_FLASHINFER_SAMPLER", "0")
    )
    logger.info("vLLM label inference: %d frames with %s", len(jobs), python)
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
    ) as process:
        for line in process.stdout:
            if line.startswith("vllm worker:") or "Error" in line:
                logger.info(line.rstrip())
    if process.returncode != 0:
        raise RuntimeError(f"vLLM label worker failed with exit code {process.returncode}")

    answers, raws = {}, {}
    for line in results.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            answers[row["key"]], raws[row["key"]] = row["answer"], row["raw"]
    missing = [job["key"] for job in jobs if job["key"] not in answers]
    if missing:
        raise RuntimeError(
            f"vLLM label worker left {len(missing)} frames unanswered, e.g. {missing[:5]}"
        )
    return answers, raws
