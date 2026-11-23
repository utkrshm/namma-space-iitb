"""CPU checks for evaluation run isolation and input fingerprints."""

import importlib.util
import subprocess
import sys
import venv
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "evaluation/run_full.py"
spec = importlib.util.spec_from_file_location("evaluation_run_full", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
paths_spec = importlib.util.spec_from_file_location("evaluation_paths", SCRIPT.parent / "paths.py")
paths = importlib.util.module_from_spec(paths_spec)
paths_spec.loader.exec_module(paths)


def test_digest_detects_changed_bytes_and_refuses_symlink(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    (source / "a").write_text("one")
    original = runner.digest_tree(source)
    (source / "a").write_text("two")
    assert runner.digest_tree(source) != original
    (source / "link").symlink_to(source / "a")
    with pytest.raises(ValueError, match="Symlinked"):
        runner.digest_tree(source)


def test_digest_rejects_directory_and_dangling_symlinks(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    (source / "file").write_text("data")
    link = source / "link"
    link.symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="Symlinked"):
        runner.digest_tree(source)
    link.unlink()
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlinked"):
        runner.digest_tree(source)


def test_venv_interpreter_path_preserves_environment(tmp_path):
    environment = tmp_path / "venv"
    venv.create(environment, symlinks=True, with_pip=False)
    executable = environment / "bin/python"
    assert executable.is_symlink()
    python = runner.interpreter_path(executable)
    assert python == executable
    assert python.resolve() != python
    inventory = runner.runtime_inventory(python)
    assert Path(inventory["prefix"]) == environment
    assert inventory["prefix"] != inventory["base_prefix"]
    assert Path(inventory["executable"]) == executable


def test_source_fingerprint_ignores_cache_and_tracks_source_bytes(tmp_path):
    for name in runner.EVALUATION_SOURCES:
        (tmp_path / name).write_text(name)
    original = runner.evaluation_fingerprint(tmp_path)
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "pipeline.cpython-311.pyc").write_bytes(b"generated")
    (tmp_path / "artifact.json").write_text("generated")
    assert runner.evaluation_fingerprint(tmp_path) == original
    (tmp_path / "pipeline.py").write_text("changed")
    changed = runner.evaluation_fingerprint(tmp_path)
    assert changed["aggregate"] != original["aggregate"]
    assert changed["files"]["pipeline.py"] != original["files"]["pipeline.py"]
    assert changed["files"]["paths.py"] == original["files"]["paths.py"]


def test_rejects_existing_output_before_checkout(tmp_path):
    output = tmp_path / "baseline"
    output.mkdir()
    manifest = output / "manifest.json"
    manifest.write_text("unchanged")
    command = [sys.executable, str(SCRIPT)]
    for name in (
        "data",
        "out",
        "stereo-repo",
        "spacegen-repo",
        "mvsa-repo",
        "weights",
        "mvsa-python",
        "metric-model",
        "relative-model",
    ):
        command += [f"--{name}", str(output)]
    command += ["--mvsa-commit", "a" * 40]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "must not exist" in result.stderr
    assert manifest.read_text() == "unchanged"


def test_metric_metadata_never_written_through_links(tmp_path):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "manifest.json").write_text("baseline")
    (baseline / "frame_00001.npy").write_bytes(b"depth")
    target = tmp_path / "run"
    target.symlink_to(baseline, target_is_directory=True)
    with pytest.raises(RuntimeError, match="shared metadata"):
        paths.link_metric_maps(baseline, target)
    target.unlink()
    target.mkdir()
    (target / "manifest.json").symlink_to(baseline / "manifest.json")
    with pytest.raises(RuntimeError, match="linked metric"):
        paths.link_metric_maps(baseline, target)
    (target / "manifest.json").unlink()
    paths.link_metric_maps(baseline, target)
    (target / "manifest.json").write_text("run")
    assert (baseline / "manifest.json").read_text() == "baseline"
    assert (target / "frame_00001.npy").is_symlink()
