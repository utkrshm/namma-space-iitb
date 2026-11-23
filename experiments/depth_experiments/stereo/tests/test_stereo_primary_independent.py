"""Exercise the independent stereo method and grouped split on a real scene."""

import builtins
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from spacegen.depth import observed_points, tilted_inverse_depth
from spacegen.sfm import load_solution

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "stereo_first_experiment", ROOT / "stereo_first_experiment.py"
)
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
sys.modules.setdefault("stereo_first_experiment", common)
spec = importlib.util.spec_from_file_location(
    "stereo_primary_independent", ROOT / "stereo_primary_independent.py"
)
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


def test_input_roots_configure_all_runners(tmp_path):
    scene_root = tmp_path / "scene inputs"
    fresh_root = tmp_path / "fresh maps"
    env = os.environ.copy()
    env["STEREO_FIRST_INPUT_ROOT"] = str(scene_root)
    env.pop("STEREO_FIRST_FRESH_ROOT", None)
    code = (
        f"import sys; sys.path[:] = {[str(ROOT), *sys.path]!r}; "
        "import json, stereo_first_experiment as initial, "
        "stereo_first_expanded as expanded, stereo_primary_independent as independent; "
        "print(json.dumps([str(initial.ROOT), str(expanded.ROOT), "
        "str(independent.ROOT), str(independent.FRESH)]))"
    )

    def roots():
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(result.stdout)

    assert roots() == [str(scene_root)] * 3 + [str(scene_root / "r2/wp2/review_fix")]
    env["STEREO_FIRST_FRESH_ROOT"] = str(fresh_root)
    assert roots() == [str(scene_root)] * 3 + [str(fresh_root)]


@pytest.mark.parametrize("order", ["legacy-first", "relocated-first"])
def test_legacy_module_name_does_not_shadow_relocated_stereo(order):
    code = f"""
import importlib, importlib.util, sys
from pathlib import Path
root = Path({str(ROOT)!r})
legacy = root / 'stereo_first_experiment.py'
relocated = root / 'stereo_primary_independent.py'
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
if {order!r} == 'legacy-first':
    load('stereo_first_experiment', legacy)
    independent = load('stereo_primary_independent', relocated)
else:
    independent = load('stereo_primary_independent', relocated)
    load('stereo_first_experiment', legacy)
assert callable(independent.prepare_target)
assert independent.__dict__['prepare_target'].__module__ == 'experiments.depth_experiments.stereo.stereo_first_experiment'
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


@pytest.mark.skipif(os.environ.get('DEPTH_EXPERIMENT_REAL_ARTIFACTS') != '1', reason='Real-artifact opt-in required')
def test_grouped_holdout_and_real_stereo_primary():
    run = common.ROOT / "vyas_room_r2"
    if not (run / 'sfm').is_dir() or not (run / 'frames').is_dir():
        pytest.skip("real scene unavailable")
    solution = load_solution(run / "sfm", run / "frames")
    index = 10
    image, camera = solution.image_paths[index], solution.cameras[index]
    mono = np.load(run / "depth" / f"{image.stem}.npy").astype(np.float32)
    ids = [j for j, views in enumerate(solution.point_views) if index in views]
    pixels, z = observed_points(camera, solution.points[ids], mono.shape[::-1])
    fit, held = experiment.grouped_fit(mono, pixels, z, index)
    assert fit and held.any() and (~held).any()
    assert set(map(tuple, pixels[held])).isdisjoint(set(map(tuple, pixels[~held])))
    assert np.array_equal(held, experiment.grouped_fit(mono, pixels, z, index)[1])

    guide = tilted_inverse_depth(mono, fit)
    rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, mono.shape[::-1], interpolation=cv2.INTER_AREA)
    blank = common.textureless_map(rgb, 0.05)
    for folder in ("mvs", "mvsa"):
        raw = np.load(run / "depth" / folder / f"{image.stem}.npy").astype(np.float32)
        depth, confidence, support, trusted = experiment.independent_depth(raw, guide, blank)
        assert np.isfinite(depth).all() and (depth > 0).any()
        assert np.all((confidence >= 0) & (confidence <= 1))
        textured = trusted & (blank < 0.001)
        assert textured.any() and np.allclose(depth[textured], raw[textured], rtol=0.002)
        fallback = (support == 0) & ~trusted & (guide > 0)
        if fallback.any():
            assert np.allclose(depth[fallback], 1 / guide[fallback], rtol=1e-5)
            assert np.allclose(confidence[fallback], 0.2)

        if folder == "mvs":
            near = (support > 0.0099) & (support < 0.0101) & ~trusted & (guide > 0)
            assert near.sum() > 10
            before = experiment.independent_depth(raw, guide, blank, min_support=0.0099)[0]
            after = experiment.independent_depth(raw, guide, blank, min_support=0.0101)[0]
            # Ensure this is a real transition with a nontrivial stereo correction.
            assert np.max(np.abs(depth[near] * guide[near] - 1)) > 0.01
            assert np.max(np.abs(before[near] / after[near] - 1)) < 0.005


def test_duplicate_track_members_are_counted_once():
    views = [np.array([0, 0, 1]), np.array([1, 1]), np.array([0, 0])]
    assert experiment.observed_by_camera(views, [0, 1]) == {0: [0, 2], 1: [0, 1]}


@pytest.mark.skipif(os.environ.get('DEPTH_EXPERIMENT_REAL_ARTIFACTS') != '1', reason='Real-artifact opt-in required')
def test_fresh_matched_output_uses_fresh_maps_at_both_endpoints():
    folder = experiment.TARGET / "fresh_matched"
    if not (folder / "results.json").exists():
        pytest.skip("fresh matched experiment has not been run")
    report = json.loads((folder / "results.json").read_text())
    for scene, records in report.items():
        stems = {Path(r["frame"]["name"]).stem for r in records}
        starts = [r for r in records if "cross_view_target" in r]
        assert len(stems) == 12 and len(starts) == 6
        for record in starts:
            assert record["cross_view_target"] in stems
            assert (
                record["backends"]["fresh_mvsa"]["regions"]["all_common"][
                    "cross_view_common_pixels"
                ]
                > 0
            )
        for stem in stems:
            with (
                np.load(folder / scene / f"{stem}.npz") as result,
                np.load(experiment.FRESH / scene / f"{stem}_mvsa.npz") as source,
            ):
                assert np.array_equal(result["fresh_mvsa_raw"], source["grid_depth"])


def test_python_file_guard_blocks_metric_and_alignment():
    old_builtin, old_io = builtins.open, io.open
    try:
        experiment.install_access_guard()
        with (
            pytest.raises(RuntimeError, match="forbidden"),
            builtins.open("/tmp/metric/depth.npy", "rb"),
        ):
            pass
        with pytest.raises(RuntimeError, match="forbidden"):
            Path("/tmp/metric/scale.json").read_text()
        with pytest.raises(RuntimeError, match="forbidden"):
            np.load("/tmp/alignment.json")
    finally:
        builtins.open, io.open = old_builtin, old_io
