"""Verification of actual subprocess lifecycle and failure bookkeeping."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.config import load_config
from src.pipeline import (
    DEPENDENCIES,
    STAGES,
    _artifacts,
    _fingerprint,
    run_one_stage,
    run_pipeline,
)
from src.runtime import run_logged


def test_tee_preserves_stdout_stderr_and_nonzero_exit(tmp_path, capsys):
    stdout, stderr = tmp_path / "stdout.log", tmp_path / "stderr.log"
    command = [
        sys.executable,
        "-u",
        "-c",
        "import sys; print('live stdout'); print('live stderr',file=sys.stderr); sys.exit(7)",
    ]
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_logged(command, stdout, stderr, timeout=10)
    assert error.value.returncode == 7
    assert stdout.read_text() == "live stdout\n"
    assert stderr.read_text() == "live stderr\n"
    captured = capsys.readouterr()
    assert "live stdout" in captured.out
    assert "live stderr" in captured.err


def test_timeout_kills_worker_and_descendant_process_group(tmp_path):
    pid_file = tmp_path / "pids.json"
    code = (
        "import subprocess,sys,os,json,time; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); "
        "open(sys.argv[1],'w').write(json.dumps([os.getpid(),child.pid])); "
        "print('spawned',flush=True); time.sleep(120)"
    )
    command = [sys.executable, "-u", "-c", code, str(pid_file)]
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_logged(command, tmp_path / "out.log", tmp_path / "err.log", timeout=1)
    assert time.monotonic() - started < 5
    assert "spawned" in (tmp_path / "out.log").read_text()

    def stopped(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().split()[2] == "Z"
        except (FileNotFoundError, ProcessLookupError):
            return True

    for pid in json.loads(pid_file.read_text()):
        # An orphan can briefly remain a zombie until init reaps it, but cannot execute.
        deadline = time.monotonic() + 2
        while not stopped(pid) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert stopped(pid)


def test_real_ingest_failure_records_all_remaining_stages_skipped(tmp_path):
    source = tmp_path / "invalid.mp4"
    source.write_bytes(b"not a media container")
    config = {"scene": {"id": "failed", "output_dir": str(tmp_path)}, "ingest": {}, "runtime": {}}
    with pytest.raises(subprocess.CalledProcessError):
        run_pipeline(config, source, timeout=20)
    timings = json.loads((tmp_path / "failed" / "timings.json").read_text())
    assert timings["ingest"]["status"] == "failed"
    assert timings["ingest"]["seconds"] > 0
    assert all(timings[s]["status"] == "skipped" and timings[s]["seconds"] == 0 for s in STAGES[1:])


def test_missing_dependency_is_recorded_as_skipped(tmp_path):
    config = {"scene": {"id": "missing", "output_dir": str(tmp_path)}}
    with pytest.raises(RuntimeError, match="dependency"):
        run_one_stage(config, None, "depth")
    assert (
        json.loads((tmp_path / "missing" / "timings.json").read_text())["depth"]["status"]
        == "skipped"
    )


@pytest.mark.parametrize(
    "body",
    [
        '[scene]\nid="../escape"',
        '[scene]\nid="safe"\n[ingest]\nmax_frames=0',
        '[scene]\nid="safe"\n[depth]\nmax_long_side=0',
        '[scene]\nid="safe"\n[training]\nresolution=-1',
        '[scene]\nid="safe"\n[runtime]\ntimeout=5',
        '[scene]\nid="safe"\n[training.joint]\nenabled=false',
    ],
)
def test_invalid_config_rejected_before_work(tmp_path, body):
    path = tmp_path / "bad.toml"
    path.write_text(body)
    with pytest.raises(ValueError):
        load_config(path)


def test_config_paths_are_absolute_and_relative_to_toml(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[scene]\nid="safe"\noutput_dir="results"\n[models]\nmvsa_repo="vendor/mvsa"\n')
    config = load_config(path)
    assert config["scene"]["output_dir"] == str(tmp_path / "results")
    assert config["models"]["mvsa_repo"] == str(tmp_path / "vendor" / "mvsa")


def test_resume_rejects_dependency_with_stale_upstream_lineage(tmp_path):
    from src.pipeline import _lineage_valid

    output = tmp_path / "scene"
    timings = {}
    for stage in ("ingest", "sfm", "depth"):
        folder = output / stage
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text("{}")
        config = {"scene": {"id": "scene"}}
        dependencies = {dep: _artifacts(output / dep) for dep in DEPENDENCIES[stage]}
        timings[stage] = {
            "status": "complete",
            "config": config,
            "video": None,
            "dependencies": {dep: timings[dep]["fingerprint"] for dep in DEPENDENCIES[stage]},
            "fingerprint": _fingerprint({"config": config, "dependencies": dependencies}, None),
            "artifacts": _artifacts(folder),
        }

    (output / "sfm" / "manifest.json").write_text('{"changed": true}')
    # Update producer record to match changed SfM artifacts, but leave the
    # downstream depth record intact; its artifact hashes still match.
    sfm_deps = {dep: _artifacts(output / dep) for dep in DEPENDENCIES["sfm"]}
    timings["sfm"]["artifacts"] = _artifacts(output / "sfm")
    timings["sfm"]["fingerprint"] = _fingerprint(
        {"config": timings["sfm"]["config"], "dependencies": sfm_deps}, None
    )

    assert _artifacts(output / "depth") == timings["depth"]["artifacts"]
    assert not _lineage_valid("depth", timings, output)
    assert "sfm" in DEPENDENCIES["training"]
