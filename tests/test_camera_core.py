"""Real camera I/O and subprocess handoff regression tests (no model substitutes)."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from src.camera_config import IngestConfig, SfmConfig
from src.config import ingest_settings, load_config
from src.ingest.frames import ingest
from src.pipeline import STAGES, run_one_stage
from src.sfm import load_solution
from src.sfm.features import build_pairs
from src.sfm.mapping import build_database, camera_params, run_mapper, undistort


def _images(root):
    root.mkdir()
    solid = np.zeros((48, 64, 3), np.uint8)
    for index in range(4):
        image = solid.copy()
        cv2.rectangle(image, (index * 3, 8), (30 + index * 3, 32), (255, 128, 64), -1)
        assert cv2.imwrite(str(root / f"{index}.png"), image)


def test_real_video_ingest_schema(tmp_path):
    source = tmp_path / "clip.mp4"
    with av.open(str(source), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        rng = np.random.default_rng(42)
        for _ in range(20):
            frame = av.VideoFrame.from_ndarray(
                rng.integers(0, 255, (48, 64, 3), dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    listing = ingest(source, tmp_path / "ingest", IngestConfig(max_gap_s=0.2, max_long_side=32))
    assert listing["kind"] == "video"
    assert len(listing["frames"]) >= 3
    assert listing["decoded_frames"] == 20
    for position, record in enumerate(listing["frames"]):
        assert set(record) == {
            "name",
            "index",
            "position",
            "timestamp_s",
            "sharpness",
            "width",
            "height",
        }
        assert record["position"] == position
        assert record["timestamp_s"] >= 0
        assert max(record["width"], record["height"]) == 32
        image = cv2.imread(str(tmp_path / "ingest" / "images" / record["name"]))
        assert image.shape[:2] == (record["height"], record["width"])


def test_real_subprocess_uses_effective_config_and_validates_resume(tmp_path):
    source = tmp_path / "images"
    _images(source)
    config = {
        "scene": {"id": "sample", "output_dir": str(tmp_path / "output")},
        "ingest": {"max_long_side": 32},
        "runtime": {"resume": True},
    }
    run_one_stage(config, source, "ingest", timeout=30)
    scene = tmp_path / "output" / "sample"
    listing = json.loads((scene / "ingest" / "frames.json").read_text())
    assert listing["frames"][0]["width"] == 32
    before = json.loads((scene / "timings.json").read_text())["ingest"]["started"]
    run_one_stage(config, source, "ingest", timeout=30)
    assert json.loads((scene / "timings.json").read_text())["ingest"]["started"] == before
    image = scene / "ingest" / "images" / "00000.jpg"
    image.write_bytes(b"damaged")
    run_one_stage(config, source, "ingest", timeout=30)
    assert cv2.imread(str(image)) is not None
    assert json.loads((scene / "timings.json").read_text())["ingest"]["started"] != before


def test_checkout_main_works_without_installed_package_or_pythonpath(tmp_path):
    source = tmp_path / "images"
    _images(source)
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[scene]\nid="checkout"\noutput_dir="results"\n[ingest]\nmax_long_side=32\n'
    )
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    main = Path(__file__).resolve().parents[1] / "main.py"
    result = subprocess.run(
        [
            sys.executable,
            str(main),
            "--config",
            str(config_path),
            "--stage",
            "ingest",
            "--video",
            str(source),
            "--timeout",
            "30",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "results" / "checkout" / "ingest" / "manifest.json").is_file()
    assert "Starting ingest" in result.stderr
    assert "Ingest complete" in result.stderr


def _colmap_model(tmp_path, video):
    folder = tmp_path / "sfm" / "undistorted" / "sparse"
    folder.mkdir(parents=True)
    (folder / "cameras.txt").write_text("1 PINHOLE 64 48 50 50 32 24\n")
    lines, frames = [], []
    for index in range(10):
        name = f"{index:05d}.jpg"
        centre_x = 10000 if index == 5 else index
        lines.append(f"{index + 1} 1 0 0 0 {-centre_x} 0 0 1 {name}\n\n")
        frames.append(
            {
                "name": name,
                "index": index,
                "position": index,
                "timestamp_s": index / 10 if video else None,
            }
        )
    (folder / "images.txt").write_text("".join(lines))
    (folder / "points3D.txt").write_text("")
    ingest_root = tmp_path / "ingest"
    ingest_root.mkdir()
    (ingest_root / "frames.json").write_text(json.dumps({"frames": frames}))
    return tmp_path / "sfm", ingest_root


@pytest.mark.parametrize("video,expected", [(True, 9), (False, 10)])
def test_real_colmap_zero_track_admission_and_video_isolation(tmp_path, video, expected):
    pytest.importorskip("pycolmap")
    sfm_root, frames_root = _colmap_model(tmp_path, video)
    solution = load_solution(sfm_root, frames_root)
    assert len(solution.cameras) == expected
    assert solution.points.shape == (0, 3)
    np.testing.assert_allclose(solution.cameras[0].intrinsics[:2, 2], [31.5, 23.5])
    if video:
        assert "00005.jpg" not in [camera.name for camera in solution.cameras]
    assert (
        len(load_solution(sfm_root, frames_root, min_points=30, admission_policy="legacy").cameras)
        == 0
    )


def test_all_seven_adapters_available():
    for stage in STAGES:
        assert callable(importlib.import_module(f"src.{stage}").run)


def test_camera_settings_and_pair_builder():
    assert ingest_settings({"fps": 2, "long_side": 640}).max_gap_s == 0.5
    config = SfmConfig(sequential_window=1, retrieval_min_gap=3, retrieval_top_k=1)
    pairs = build_pairs(np.ones((5, 1)), config)
    assert (0, 1, "sequential") in pairs
    assert any(kind == "retrieval" and abs(i - j) >= 3 for i, j, kind in pairs)
    assert len(camera_params(64, 48, "OPENCV").split(",")) == 8
    with pytest.raises(ValueError):
        IngestConfig(max_frames=0)
    with pytest.raises(ValueError):
        SfmConfig(mapper="typo")


def test_config_validates_and_defaults_training_count(tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_text('[scene]\nid = "sample"\n[sfm]\nmapper = "incremental"\n')
    config = load_config(config_path)
    assert config["training"]["gaussian_count"] == 1_500_000
    assert config["sfm"]["mapper"] == "incremental"
    config_path.write_text('[scene]\nid = "../outside"\n')
    with pytest.raises(ValueError, match="safe directory"):
        load_config(config_path)


def test_real_colmap_database_mapping_and_undistortion(tmp_path):
    """Known non-planar 3D observations exercise the actual pycolmap API closure."""
    pytest.importorskip("pycolmap")
    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(5)
    xyz = rng.uniform([-1, -0.7, 4], [1, 0.7, 8], (250, 3))
    frames, features = [], []
    for index in range(4):
        camera_xyz = xyz - np.array([index * 0.3, 0, 0])
        xy = 768 * camera_xyz[:, :2] / camera_xyz[:, 2:] + [320, 240]
        name = f"{index:05d}.jpg"
        assert cv2.imwrite(str(images / name), np.zeros((480, 640, 3), np.uint8))
        frames.append(
            {
                "name": name,
                "width": 640,
                "height": 480,
                "index": index,
                "position": index,
                "timestamp_s": index / 10,
                "sharpness": 1.0,
            }
        )
        features.append({"keypoints": xy.astype(np.float32) - 0.5})
    identity = np.column_stack((np.arange(250), np.arange(250))).astype(np.uint32)
    matches = {(i, j): identity for i in range(4) for j in range(i + 1, 4)}
    folder = tmp_path / "sfm"
    config = SfmConfig(estimate_focal=False, mapper="incremental")
    database = build_database(folder, images, frames, features, matches, config)
    models = run_mapper(folder, database, images, config.mapper)
    assert models and models[0].num_reg_images() == 4
    assert models[0].num_points3D() >= 200
    result = undistort(folder, folder / "sparse" / "0", images)
    assert (result / "sparse" / "cameras.bin").is_file()
    assert len(list((result / "images").glob("*.jpg"))) == 4


@pytest.mark.skipif(
    os.environ.get("MAKE_TWIN_PRETRAINED_TEST") != "1",
    reason="opt-in: requires cached pretrained ALIKED, LightGlue and DINOv2 weights",
)
def test_real_pretrained_feature_and_matching_closure(tmp_path):
    import torch

    from src.sfm.features import (
        extract_features,
        global_descriptors,
        load_features,
        match_pairs,
    )

    images, cache = tmp_path / "images", tmp_path / "features"
    images.mkdir()
    rng = np.random.default_rng(42)
    rgb = np.full((320, 480, 3), 230, dtype=np.uint8)
    for index in range(60):
        xy = tuple(map(int, rng.integers([10, 20], [440, 300])))
        color = tuple(map(int, rng.integers(0, 180, 3)))
        cv2.putText(rgb, str(index), xy, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    names = [f"{i:05d}.jpg" for i in range(3)]
    for name in names:
        assert cv2.imwrite(str(images / name), rgb)
    config = SfmConfig(feature_long_side=480, max_keypoints=512, retrieval_top_k=0)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        extract_features(images, names, cache, config, "cpu")
        features = load_features(cache, names)
        assert all(len(f["keypoints"]) > 25 for f in features)
        assert all(np.isfinite(f["descriptors"]).all() for f in features)
        descriptors = global_descriptors(images, names, cache, config, "cpu")
        assert descriptors.shape[0] == 3
        np.testing.assert_allclose(np.linalg.norm(descriptors, axis=1), 1, atol=1e-5)
        matches, records = match_pairs(
            cache, features, build_pairs(descriptors, config), config, "cpu"
        )
        assert len(matches) == 3
        assert all(record["accepted"] for record in records)
    finally:
        torch.set_num_threads(threads)
