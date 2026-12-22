import json
import logging
from pathlib import Path

import pytest

from src import cli
from src.config import load_config
from src.contracts import StageContext
from src.depth import run as run_depth
from src.pipeline import _fingerprint


def config_file(tmp_path, extra=""):
    path = tmp_path / "config.toml"
    path.write_text('[scene]\nid = "test"\n' + extra)
    return path


@pytest.mark.parametrize(
    "settings",
    [
        "translation_step = 0",
        "angle_step_deg = -1",
        "clahe_contrast_threshold = -1",
        "allow_weak = 1",
        "allow_lost = 1",
        "unknown = 1",
        "translation_step = nan",
    ],
)
def test_invalid_pockettrack_config(tmp_path, settings):
    path = config_file(tmp_path, f"[pockettrack]\n{settings}\n")
    with pytest.raises(ValueError):
        load_config(path)


def test_pockettrack_config_and_defaults(tmp_path):
    path = config_file(tmp_path, "[pockettrack]\ntranslation_step = 0.3\nallow_lost = true\n")
    assert load_config(path)["pockettrack"] == {"translation_step": 0.3, "allow_lost": True}
    assert load_config(config_file(tmp_path))["pockettrack"] == {}


def test_pockettrack_database_path_is_config_relative(tmp_path):
    path = config_file(tmp_path, '[pockettrack]\nmatching_database = "cache/matches.db"\n')
    assert load_config(path)["pockettrack"]["matching_database"] == str(
        (tmp_path / "cache/matches.db").resolve()
    )


def test_cli_sources_and_entrypoints(tmp_path, monkeypatch):
    config = config_file(tmp_path)
    capture = tmp_path / "capture"
    capture.mkdir()
    (capture / "track.json").write_text("{}")
    (capture / "meta.json").write_text("{}")
    calls = []
    monkeypatch.setattr(cli, "run_pipeline", lambda *args: calls.append(args))
    monkeypatch.setattr(cli, "run_one_stage", lambda *args: calls.append(args))

    cli.main(["--config", str(config), "--pockettrack", str(capture)])
    cli.main(["--config", str(config), "--pockettrack", str(capture), "--stage", "ingest"])
    cli.main(["--config", str(config), "--video", str(capture), "--stage", "ingest"])
    assert all(call[1] == capture for call in calls)
    assert calls[1][2] == calls[2][2] == "ingest"

    with pytest.raises(SystemExit):
        cli.main(["--video", "x", "--pockettrack", str(capture)])
    with pytest.raises(SystemExit):
        cli.main(["--pockettrack", str(tmp_path / "missing")])
    with pytest.raises(SystemExit):
        cli.main(["--stage", "ingest"])


def test_pockettrack_directory_fingerprint_covers_all_files(tmp_path):
    for name in ("track.json", "meta.json", "video.mp4", "extra.txt"):
        (tmp_path / name).write_text(name)
    initial = _fingerprint({}, tmp_path)
    (tmp_path / "track.json").write_text("changed")
    assert _fingerprint({}, tmp_path) != initial
    initial = _fingerprint({}, tmp_path)
    (tmp_path / "extra.txt").write_text("changed")
    assert _fingerprint({}, tmp_path) != initial


def test_pockettrack_depth_rejects_nonmetric_scale_before_loading_solution(tmp_path):
    ingest = tmp_path / "ingest"
    ingest.mkdir()
    (ingest / "frames.json").write_text(json.dumps({"kind": "pockettrack"}))
    ctx = StageContext({"depth": {"metres_per_unit": 2}}, Path(), tmp_path, logging.getLogger())
    with pytest.raises(ValueError, match="metres_per_unit=1"):
        run_depth(ctx)
