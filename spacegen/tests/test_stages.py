"""Stage wiring, presets and the stereo source on a small synthetic run folder.

The run folder is real in form (COLMAP text model, undistorted images, depth maps, label
cache, scene frame) and its scene is the ray-cast two-room world of ``test_pois``; the
stage code under test runs unchanged on the CPU. The label maps stand in for the ADE20K
segmenter's output (cached labels are read, never computed), so no model is run.
"""

import json
import os

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_pois import FOCAL, HEIGHT, WIDTH, cameras_for, scene

from spacegen import stereo
from spacegen.config import DepthConfig, PipelineConfig
from spacegen.nav_stages import (
    RECORD,
    navmap_stage,
    pois_stage,
    run_cached,
    signature,
    viewer_bundle_stage,
)
from spacegen.pipeline import STAGES, run
from spacegen.presets import PRESETS, apply_overrides, preset_overrides
from spacegen.scene_frame import FRAME_VERSION, SceneFrame
from spacegen.sfm import load_solution
from spacegen.splat.train import fusion_settings

QUIET = lambda *_: None  # noqa: E731
CONFIG = PipelineConfig().replace(
    pois={"pixel_stride": 1, "label_margin": 1, "min_voxels": 4},
    audit={"reslice": False},
)


def write_colmap_text(folder, cameras, rng):
    """A COLMAP text model: the cameras, and 80 world points each seen by the cameras
    that have them in front and inside the image (pixel centres at +0.5 as COLMAP)."""
    folder.mkdir(parents=True)
    points = np.column_stack(
        (rng.uniform(0, 12, 400), rng.uniform(0, 5, 400), rng.uniform(0, 2.5, 400))
    )
    lines, tracks = [], [[] for _ in points]
    for number, camera in enumerate(cameras, 1):
        rotation = camera.world_to_camera[:3, :3]
        x, y, z, w = Rotation.from_matrix(rotation).as_quat()
        translation = camera.world_to_camera[:3, 3]
        seen = (points @ rotation.T) + translation
        pixel = seen[:, :2] / seen[:, 2:3] * FOCAL + (WIDTH / 2, HEIGHT / 2)
        visible = (
            (seen[:, 2] > 0.3)
            & (pixel[:, 0] > 0)
            & (pixel[:, 0] < WIDTH)
            & (pixel[:, 1] > 0)
            & (pixel[:, 1] < HEIGHT)
        )
        observed = np.flatnonzero(visible)
        for k, point in enumerate(observed):
            tracks[point].append((number, k))
        row = " ".join(f"{pixel[p, 0] + 0.5:.3f} {pixel[p, 1] + 0.5:.3f} {p + 1}" for p in observed)
        lines.append(
            f"{number} {w} {x} {y} {z} {translation[0]} {translation[1]} {translation[2]} 1 "
            f"{camera.name}\n{row}\n"
        )
    (folder / "cameras.txt").write_text(
        f"1 PINHOLE {WIDTH} {HEIGHT} {FOCAL} {FOCAL} {WIDTH / 2 + 0.5} {HEIGHT / 2 + 0.5}\n"
    )
    (folder / "images.txt").write_text("".join(lines))
    (folder / "points3D.txt").write_text(
        "".join(
            f"{i + 1} {p[0]} {p[1]} {p[2]} 120 120 120 0.1 "
            + " ".join(f"{a} {b}" for a, b in tracks[i])
            + "\n"
            for i, p in enumerate(points)
            if len(tracks[i]) >= 2
        )
    )


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory):
    """A run folder with the sfm, depth, labels and scene frame of the two-room world."""
    root = tmp_path_factory.mktemp("run")
    rng = np.random.default_rng(5)
    solids, path = scene()
    cameras, depths, labels = cameras_for(path, solids)

    write_colmap_text(root / "sfm" / "undistorted" / "sparse", cameras, rng)
    images = root / "sfm" / "undistorted" / "images"
    images.mkdir()
    (root / "frames").mkdir()
    for camera in cameras:
        picture = rng.integers(60, 200, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        cv2.imwrite(str(images / camera.name), picture)
    records = [{"name": c.name, "index": i} for i, c in enumerate(cameras)]
    (root / "frames" / "frames.json").write_text(json.dumps({"frames": records}))

    (root / "depth" / "mvsa").mkdir(parents=True)
    (root / "pois" / "seg").mkdir(parents=True)
    for camera, depth, label in zip(cameras, depths, labels, strict=True):
        stem = camera.name.removesuffix(".jpg")
        np.save(root / "depth" / "mvsa" / f"{stem}.npy", depth.astype(np.float16))
        cv2.imwrite(str(root / "pois" / "seg" / f"{stem}.png"), label)

    solution = load_solution(root / "sfm", root / "frames")
    frame = SceneFrame(
        np.eye(3), np.zeros(3), 1.5, True, [], len(solution.cameras), 1.0, version=FRAME_VERSION
    )
    (root / "scene_frame.json").write_text(json.dumps(frame.to_dict()))
    return root


def test_the_synthetic_run_loads_with_its_cameras(synthetic_run):
    solution = load_solution(synthetic_run / "sfm", synthetic_run / "frames")
    assert len(solution.cameras) > 80


def test_stages_run_then_are_skipped_and_follow_their_inputs(synthetic_run):
    run_dir = synthetic_run

    first = navmap_stage(run_dir, CONFIG, QUIET)
    assert first["skipped"] is False and first["stats"]["walkable_area_m2"] > 5
    assert (run_dir / "nav" / "grid.json").exists() and (run_dir / "nav" / RECORD).exists()
    assert navmap_stage(run_dir, CONFIG, QUIET)["skipped"] is True

    try:  # the ADE20K class names come from the segmenter's config on disk
        found = pois_stage(run_dir, CONFIG, "cpu", QUIET)
    except OSError as error:
        pytest.skip(f"segmenter config not on disk (not run): {error}")
    assert found["skipped"] is False and found["stats"]["pois"] >= 2
    assert (run_dir / "pois" / "pois.json").exists() and (run_dir / "nav_demo.html").exists()
    assert pois_stage(run_dir, CONFIG, "cpu", QUIET)["skipped"] is True

    bundle = viewer_bundle_stage(run_dir, QUIET)
    assert bundle["skipped"] is False and bundle["pois"] == found["stats"]["pois"]
    assert (run_dir / "viewer" / "nav_bundle.json").exists()
    assert viewer_bundle_stage(run_dir, QUIET)["skipped"] is True

    # A manual POI file changes the POIs and the bundle, not the navigation grid.
    manual = {"version": 1, "add": [{"label": "Reception", "xy": [3.0, 2.5], "category": "venue"}]}
    (run_dir / "pois_manual.json").write_text(json.dumps(manual))
    assert navmap_stage(run_dir, CONFIG, QUIET)["skipped"] is True
    assert pois_stage(run_dir, CONFIG, "cpu", QUIET)["skipped"] is False
    assert viewer_bundle_stage(run_dir, QUIET)["skipped"] is False
    contract = json.loads((run_dir / "pois" / "pois.json").read_text())
    assert "Reception" in [p["label"] for p in contract["pois"]]
    bundle_json = json.loads((run_dir / "viewer" / "nav_bundle.json").read_text())
    assert "Reception" in [p["label"] for p in bundle_json["pois"]]

    # A changed navigation setting redoes the map, then everything after it.
    changed = CONFIG.replace(navmap={"agent_radius": 0.3})
    assert navmap_stage(run_dir, changed, QUIET)["skipped"] is False
    assert pois_stage(run_dir, changed, "cpu", QUIET)["skipped"] is False
    assert viewer_bundle_stage(run_dir, QUIET)["skipped"] is False


def test_pipeline_range_runs_the_navigation_stages_without_a_splat(synthetic_run):
    report = run(
        synthetic_run / "unused.mp4",
        synthetic_run,
        CONFIG,
        first="navmap",
        until="viewer_bundle",
        device="cpu",
    )
    assert not (synthetic_run / "splat").exists()
    for stage in ("navmap", "pois", "viewer_bundle"):
        assert stage in report and stage in report["timings_s"]
    assert STAGES.index("navmap") == STAGES.index("splat") + 1
    with pytest.raises(ValueError, match="after --until"):
        run(synthetic_run, synthetic_run, CONFIG, first="pois", until="navmap")


def test_a_failed_splat_does_not_stop_the_navigation_stages(tmp_path, synthetic_run):
    # An unknown stereo source makes the splat stage raise at its start (a real error path).
    out = tmp_path / "run"
    out.mkdir()
    for name in ("frames", "sfm", "depth", "scene_frame.json"):
        os.symlink(synthetic_run / name, out / name)
    (out / "pois").mkdir()
    os.symlink(synthetic_run / "pois" / "seg", out / "pois" / "seg")
    config = CONFIG.replace(splat={"stereo_source": "bogus"}, depth={"metric_model": ""})

    with pytest.raises(ValueError, match="WP3 requires depth_fusion and MVSAnywhere"):
        run(out / "x.mp4", out, config, first="splat", until="viewer_bundle", device="cpu")

    report = json.loads((out / "report.json").read_text())
    assert "error" in report["splat"]
    assert (out / "nav" / "grid.json").exists() and (out / "viewer" / "nav_bundle.json").exists()


def test_a_stage_killed_half_way_is_redone(tmp_path):
    outputs = [tmp_path / "out.txt"]

    def dies():
        raise KeyboardInterrupt

    run_cached("demo", tmp_path, "k", outputs, lambda: {"n": 1}, QUIET)
    outputs[0].write_text("x")
    with pytest.raises(KeyboardInterrupt):
        run_cached("demo", tmp_path, "k2", outputs, dies, QUIET)
    assert not (tmp_path / RECORD).exists()  # the old record is gone, so no stale skip
    assert run_cached("demo", tmp_path, "k2", outputs, lambda: {"n": 2}, QUIET)["skipped"] is False
    assert run_cached("demo", tmp_path, "k2", outputs, lambda: {"n": 3}, QUIET)["skipped"] is True
    outputs[0].unlink()  # an output removed by hand: redone though the key is the same
    assert run_cached("demo", tmp_path, "k2", outputs, lambda: {"n": 4}, QUIET)["skipped"] is False


def test_signature_follows_files_and_links(tmp_path):
    folder = tmp_path / "a"
    folder.mkdir()
    (folder / "x.npy").write_bytes(b"1")
    (folder / "notes.txt").write_bytes(b"1")
    before = signature([(folder, ("*.npy",))])
    (folder / "notes.txt").write_bytes(b"22")
    assert signature([(folder, ("*.npy",))]) == before
    (folder / "x.npy").write_bytes(b"22")
    assert signature([(folder, ("*.npy",))]) != before
    assert signature([(tmp_path / "missing", None)]) == signature([])


def test_presets_override_defaults_and_set_wins():
    base = PipelineConfig()
    assert not base.splat.planar_prior and base.depth.stereo == "mvs"  # defaults untouched

    config = apply_overrides(base, "round2")
    assert not config.splat.planar_prior and config.splat.flatten_weight == 0.1
    assert config.splat.depth_normal_weight == 0.05 and config.splat.stereo_source == "auto"
    assert config.splat.depth_fusion and config.depth.stereo == "auto"
    assert config.splat.steps == base.splat.steps  # nothing else changed
    assert fusion_settings(config.splat) == "splat"

    config = apply_overrides(base, "round2", ["splat.flatten_weight=0", "splat.steps=7000"])
    assert config.splat.flatten_weight == 0 and config.splat.steps == 7000
    assert not config.splat.planar_prior  # the rest of the preset stays
    incompatible = apply_overrides(base, "round2", ["splat.planar_prior=true"])
    assert incompatible.splat.planar_prior  # explicit user settings still win
    with pytest.raises(ValueError, match="WP3 planar_prior replaces raw MVSA depths"):
        fusion_settings(incompatible.splat)
    assert apply_overrides(base, None, ["depth.stereo=mvsanywhere"]).depth.stereo == "mvsanywhere"
    assert apply_overrides(base) == base

    with pytest.raises(ValueError, match="Unknown preset"):
        apply_overrides(base, "nope")
    with pytest.raises(ValueError, match="Unknown settings"):
        apply_overrides(base, None, ["splat.no_such_key=1"])
    with pytest.raises(ValueError, match="Unknown configuration section"):
        apply_overrides(base, None, ["nosection.x=1"])

    copy = preset_overrides("round2")
    copy["splat"]["planar_prior"] = True
    assert PRESETS["round2"]["splat"]["planar_prior"] is False  # callers cannot edit the preset


def test_missing_mvsanywhere_falls_back_to_own_mvs_with_a_log_line(tmp_path, monkeypatch):
    for name in ("PYTHON", "REPO", "WEIGHTS"):
        monkeypatch.delenv(f"SPACEGEN_MVSA_{name}", raising=False)
    missing = DepthConfig(
        stereo="auto",
        mvsanywhere_python=str(tmp_path / "no-venv" / "bin" / "python"),
        mvsanywhere_repo=str(tmp_path / "no-repo"),
        mvsanywhere_weights=str(tmp_path / "no-weights"),
    )
    lines = []

    assert stereo.choose_source(missing, True, lines.append) == "mvs"
    assert len(lines) == 1 and "not available" in lines[0] and "no-venv" in lines[0]
    assert stereo.choose_source(missing, False, QUIET) is None  # own MVS is off too

    forced = DepthConfig(**{**missing.__dict__, "stereo": "mvsanywhere"})
    with pytest.raises(RuntimeError, match="no-weights"):
        stereo.choose_source(forced, True, QUIET)
    with pytest.raises(RuntimeError, match="cannot run"):
        stereo.run_mvsanywhere(tmp_path, forced, QUIET)

    assert stereo.choose_source(DepthConfig(stereo="mvs"), True, QUIET) == "mvs"
    with pytest.raises(ValueError, match=r"depth\.stereo"):
        stereo.choose_source(DepthConfig(stereo="lidar"), True, QUIET)


def test_tools_are_found_from_config_or_environment(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_text("")
    repo, weights = tmp_path / "repo", tmp_path / "weights"
    repo.mkdir()
    (repo / "hubconf.py").write_text("")
    weights.mkdir()

    tools, reason = stereo.find_tools(DepthConfig())
    assert tools is None and "not set" in reason

    monkeypatch.setenv("SPACEGEN_MVSA_PYTHON", str(python))
    monkeypatch.setenv("SPACEGEN_MVSA_REPO", str(repo))
    monkeypatch.setenv("SPACEGEN_MVSA_WEIGHTS", str(weights))
    tools, reason = stereo.find_tools(DepthConfig())
    assert reason == "" and tools.python == python and tools.repo == repo
    assert stereo.choose_source(DepthConfig(stereo="auto"), True, QUIET) == "mvsanywhere"


def test_job_hash_changes_with_the_job(tmp_path):
    job = tmp_path / "job.npz"
    np.savez(job, k=np.zeros(3))
    first = stereo.job_hash(job)
    np.savez(job, k=np.ones(3))
    assert stereo.job_hash(job) != first
