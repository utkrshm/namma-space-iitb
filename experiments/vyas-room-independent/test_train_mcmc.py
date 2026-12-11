"""CPU-only checks for Vyas MCMC job preflight and overwrite safety."""

import importlib.util
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

sys.path.insert(0, "/home/utkarsh/r2-wt/depth/spacegen/src")

SCRIPT = Path(__file__).with_name("train_mcmc.py")
SPEC = importlib.util.spec_from_file_location("vyas_train_mcmc", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Image:
    def __init__(self, stem):
        self.stem = stem


class Solution:
    image_paths = [Image("00001"), Image("00002")]


def test_depth_preflight_accepts_da2_and_sparse_raw_mvsa(tmp_path):
    np.save(tmp_path / "00001.npy", np.ones((3, 4), dtype=np.float32))
    np.save(tmp_path / "00002.npy", np.ones((3, 4), dtype=np.float32))
    (tmp_path / "mvsa").mkdir()
    raw = np.zeros((3, 4), dtype=np.float32)
    raw[1, 1] = 2.0
    np.save(tmp_path / "mvsa" / "00001.npy", raw)
    (tmp_path / "alignment.json").write_text(
        json.dumps({"00001": {"a": 1.0, "b": 0.0}})
    )

    report = MODULE.check_depth_maps(Solution(), tmp_path)
    assert report["raw_source"] == "depth/mvsa"
    assert report["raw_pixels"] == 1
    assert report["fallback_candidate_frames"] == 1
    assert report["fallback_ready_frames"] == 1


def test_depth_preflight_rejects_missing_da2_map(tmp_path):
    np.save(tmp_path / "00001.npy", np.ones((3, 4), dtype=np.float32))

    with pytest.raises(ValueError, match="00002.npy"):
        MODULE.check_depth_maps(Solution(), tmp_path)


def test_depth_preflight_rejects_corrupt_raw_mvsa(tmp_path):
    np.save(tmp_path / "00001.npy", np.ones((3, 4), dtype=np.float32))
    np.save(tmp_path / "00002.npy", np.ones((3, 4), dtype=np.float32))
    (tmp_path / "mvsa").mkdir()
    np.save(tmp_path / "mvsa" / "00001.npy", np.ones((2, 4), dtype=np.float32))

    with pytest.raises(ValueError, match="grid differs"):
        MODULE.check_depth_maps(Solution(), tmp_path)


def test_depth_preflight_rejects_missing_mvsanywhere_maps(tmp_path):
    np.save(tmp_path / "00001.npy", np.ones((3, 4), dtype=np.float32))
    np.save(tmp_path / "00002.npy", np.ones((3, 4), dtype=np.float32))

    with pytest.raises(ValueError, match="depth/mvsa"):
        MODULE.check_depth_maps(Solution(), tmp_path)


def test_depth_preflight_requires_alignment_for_da2_fallback(tmp_path):
    np.save(tmp_path / "00001.npy", np.ones((3, 4), dtype=np.float32))
    np.save(tmp_path / "00002.npy", np.ones((3, 4), dtype=np.float32))
    (tmp_path / "mvsa").mkdir()
    sparse = np.zeros((3, 4), dtype=np.float32)
    sparse[0, 0] = 1.0
    np.save(tmp_path / "mvsa" / "00001.npy", sparse)

    with pytest.raises(ValueError, match="aligned DA2 fallback"):
        MODULE.check_depth_maps(Solution(), tmp_path)


def test_config_uses_wp2_mvsanywhere_without_wp3_or_wp1_terms():
    config = MODULE.make_config(30_000)

    assert config.depth_fusion is True
    assert config.stereo_source == "mvsanywhere"
    assert config.planar_prior is False
    assert config.pose_refinement is False
    assert config.scale_regularization_unit == "world"
    assert config.reflections is False
    assert config.flatten_weight == config.depth_normal_weight == config.depth_spread_weight == 0


def test_run_refuses_existing_output(tmp_path):
    tmp_path.mkdir(exist_ok=True)

    with pytest.raises(FileExistsError, match="Refusing to replace"):
        MODULE.run(tmp_path)


def test_output_reservation_allows_only_one_concurrent_claim(tmp_path):
    output = tmp_path / "job"

    def claim():
        try:
            MODULE.reserve_output(output)
            return "claimed"
        except FileExistsError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: claim(), range(2)))

    assert sorted(results) == ["claimed", "rejected"]
    assert output.is_dir()
