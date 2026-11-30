import logging
from pathlib import Path

import pytest

from src.config import load_config
from src.contracts import StageContext
from src.pipeline import DEPENDENCIES, _fingerprint


def test_context_creates_canonical_stage_directory(tmp_path):
    context = StageContext({}, Path("video.mp4"), tmp_path, logging.getLogger("test"))
    assert context.stage_dir("depth") == tmp_path / "depth"
    assert (tmp_path / "depth").is_dir()


def test_config_requires_scene_id(tmp_path):
    config = tmp_path / "bad.toml"
    config.write_text("[scene]\ntitle='Missing id'\n")
    with pytest.raises(ValueError, match=r"scene.*id"):
        load_config(config)


def test_fingerprint_changes_with_input_file(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"one")
    before = _fingerprint({"scene": {"id": "x"}}, video)
    video.write_bytes(b"two different")
    assert _fingerprint({"scene": {"id": "x"}}, video) != before


def test_dependencies_are_ordered_for_producers():
    assert DEPENDENCIES["sfm"] == ("ingest",)
    assert "sfm" in DEPENDENCIES["depth"]
