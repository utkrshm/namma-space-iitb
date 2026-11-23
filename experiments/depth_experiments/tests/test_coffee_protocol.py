import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / 'coffee_room'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'da3_comparison'))
from da3_evaluate import prediction_arms
from paths import require_absent, validate_output


def load_infer():
    spec = importlib.util.spec_from_file_location('coffee_da3_infer', ROOT / 'da3_comparison/infer.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_registered_split_and_historical_selection(tmp_path):
    infer = load_infer()
    names = ['a', 'b', 'c', 'd', 'e']
    for name in names:
        (tmp_path / f'{name}.png').touch()
    train, held = infer.select_frames(names, {'d', 'e', 'unregistered'}, tmp_path, 24)
    assert train == ['a', 'b', 'c'] and held == ['d', 'e']
    train, held = infer.select_frames(names, {'d', 'e'}, tmp_path, 2,
                                     historical={'per_frame': [{'frame': 'e'}]})
    assert train == ['a', 'c'] and held == ['e']
    train, held = infer.select_frames(names, {'d', 'e'}, tmp_path, 2,
                                     selection={'train': ['b'], 'test': ['d']})
    assert train == ['b'] and held == ['d']
    with pytest.raises(ValueError):
        infer.select_frames(names, {'d'}, tmp_path, 2, selection={'train': ['d'], 'test': ['d']})
    with pytest.raises(ValueError):
        infer.select_frames(names, {'d'}, tmp_path, 2, selection={'train': ['a'], 'test': ['e']})
    with pytest.raises(ValueError):
        infer.select_frames(['../bad'], {'bad'}, tmp_path, 1)


def test_optional_r1_and_output_boundary(tmp_path):
    track = tmp_path / 'track'
    (track / 'predictions' / 'own_mvs').mkdir(parents=True)
    assert set(prediction_arms(track)) == {'own_mvs'}
    r1 = tmp_path / 'r1'
    r1.mkdir()
    assert prediction_arms(track, r1)['r1_splat'] == r1
    with pytest.raises(ValueError):
        prediction_arms(track, tmp_path / 'missing')
    capture = tmp_path / 'capture'
    capture.mkdir()
    with pytest.raises(ValueError):
        validate_output(capture / 'outputs', capture)
    with pytest.raises(ValueError):
        validate_output(tmp_path, capture)
    link = tmp_path / 'link'
    link.symlink_to(capture, target_is_directory=True)
    with pytest.raises(ValueError):
        validate_output(link / 'outputs', capture)


def test_stage_output_rejects_symlink_escape(tmp_path, monkeypatch):
    output = tmp_path / 'run'
    external = tmp_path / 'external'
    output.mkdir()
    external.mkdir()
    (output / 'full_runs').symlink_to(external, target_is_directory=True)
    monkeypatch.setenv('EVAL_OUT', str(output))
    with pytest.raises(ValueError, match='escapes output root'):
        require_absent(output / 'full_runs' / 'new')
    assert not (external / 'new').exists()


def test_corrected_runner_routing_metric_and_refuses_resume(tmp_path):
    data = tmp_path / 'capture'
    images = data / 'images'
    images.mkdir(parents=True)
    out = tmp_path / 'output'
    track = out / 'full_runs' / 'exhaustive'
    dep = track / 'intermediates/sfm_component_depth'
    metric_dir = dep / 'metric'
    metric_dir.mkdir(parents=True)
    (track / 'depth/mvsa').mkdir(parents=True)
    names = ('raw_mvsanywhere', 'own_mvs', 'mono_first', 'mono_first_metric',
             'stereo_first', 'stereo_first_metric')
    for name in names:
        (track / 'predictions' / name).mkdir(parents=True)
    stem = 'frame_00001'
    rgb = np.full((32, 32, 3), 100, dtype=np.uint8)
    assert cv2.imwrite(str(images / f'{stem}.jpg'), rgb)
    raw = np.full((32, 32), 2, dtype=np.float32)
    raw[8:24, 8:24] = 0
    own = np.full_like(raw, 7)
    mono = np.full_like(raw, 0.5)
    metric = np.full_like(raw, 0.5)
    np.save(track / 'depth/mvsa' / f'{stem}.npy', raw)
    np.save(track / 'predictions/raw_mvsanywhere' / f'{stem}.npy', raw)
    np.save(track / 'predictions/own_mvs' / f'{stem}.npy', own)
    for name in ('mono_first', 'mono_first_metric', 'stereo_first', 'stereo_first_metric'):
        np.save(track / 'predictions' / name / f'{stem}.npy', own)
    np.save(dep / f'{stem}.npy', mono)
    np.save(metric_dir / f'{stem}.npy', metric)
    (dep / 'alignment.json').write_text(json.dumps({stem: {'a': 1, 'b': 0}}))
    (metric_dir / 'scale.json').write_text(json.dumps({stem: {'scale': 1, 'near': 0.6}}))
    np.savez(track / 'depth/mvsa_job.npz', stems=[stem], paths=['/old/location.jpg'])
    env = os.environ | {'EVAL_DATA': str(data), 'EVAL_OUT': str(out)}
    command = [sys.executable, str(ROOT / 'mvsa_fusion_corrected/corrected_run.py'), 'exhaustive']
    subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    pred = out / 'mvsa_fusion_corrected/exhaustive/predictions'
    assert np.array_equal(np.load(pred / 'raw_mvsanywhere' / f'{stem}.npy'), raw)
    assert np.array_equal(np.load(pred / 'own_mvs' / f'{stem}.npy'), own)
    for prefix in ('mvsa_mono_first', 'mvsa_stereo_first'):
        plain = np.load(pred / prefix / f'{stem}.npy')
        with_metric = np.load(pred / f'{prefix}_metric' / f'{stem}.npy')
        assert plain.shape == raw.shape and not np.array_equal(plain, with_metric)
    (data / 'reference_depth').mkdir()
    assert cv2.imwrite(str(data / 'reference_depth' / f'{stem}.png'), np.full((32, 32), 2000, np.uint16))
    (data / 'test.txt').write_text(stem + '\n')
    (data / 'transformations_colmap.json').write_text(json.dumps({'w': 32, 'h': 32, 'fl_x': 25, 'fl_y': 25, 'cx': 16, 'cy': 16}))
    (track / 'shared_scale.json').write_text(json.dumps({'scale_m_per_unit': 1.0, 'train_frame_ids': ['another_frame']}))
    score = [sys.executable, str(ROOT / 'mvsa_fusion_corrected/score.py'), 'exhaustive']
    subprocess.run(score, env=env, check=True, capture_output=True, text=True)
    report = json.loads((out / 'mvsa_fusion_corrected/exhaustive/scores.json').read_text())
    assert 'own_mvs_mono_first' in report['frames'][stem]['arms']
    assert report['arm_sources']['own_mvs_mono_first']['stereo_backend'] == 'own_mvs'
    assert report['arm_sources']['mvsa_mono_first']['stereo_backend'] == 'mvsanywhere'
    assert subprocess.run(score, env=env, capture_output=True, check=False).returncode != 0
    again = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert again.returncode != 0
    assert 'FileExistsError' in again.stderr


def test_da3_inference_refuses_existing_output_before_model_load(tmp_path):
    data, out = tmp_path / 'capture', tmp_path / 'output'
    data.mkdir()
    (out / 'da3_comparison').mkdir(parents=True)
    env = os.environ | {'EVAL_DATA': str(data), 'EVAL_OUT': str(out)}
    command = [sys.executable, str(ROOT / 'da3_comparison/infer.py'),
               '--da3-source', str(tmp_path / 'missing-source'), '--da3-revision', '0' * 40,
               '--checkpoint', str(tmp_path / 'missing-checkpoint'), '--checkpoint-sha256', '0' * 64]
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert result.returncode != 0 and 'refusing stale resume' in result.stderr


def test_full_orchestrator_order_and_entrypoint_safety(tmp_path):
    spec = importlib.util.spec_from_file_location('coffee_full_run', ROOT / 'run_full.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for track in ('exhaustive', 'supplied'):
        steps = module.track_steps(track)
        assert [step[0] for step in steps] == [
            'pipeline_partial.py', 'niantic', 'pipeline_mvsa.py',
            'mvsa_fusion_corrected/corrected_run.py', 'pipeline_scale.py',
            'mvsa_fusion_corrected/score.py', 'pipeline_full_evaluate.py',
        ]
        assert all(track in step for step in steps if step[0] != 'niantic')
    with pytest.raises(ValueError):
        module.track_steps('../bad')

    directories = {name: tmp_path / name for name in ('data', 'stereo', 'spacegen', 'mvsa', 'weights', 'metric', 'relative')}
    for directory in directories.values():
        directory.mkdir()
    args = [sys.executable, str(ROOT / 'run_full.py'),
            '--data', str(directories['data']), '--out', str(directories['weights'] / 'new'),
            '--stereo-repo', str(directories['stereo']), '--spacegen-repo', str(directories['spacegen']),
            '--mvsa-repo', str(directories['mvsa']), '--weights', str(directories['weights']),
            '--mvsa-python', sys.executable, '--metric-model', str(directories['metric']),
            '--relative-model', str(directories['relative']), '--mvsa-commit', '0' * 40,
            '--mvsa-dinov2-source-sha256', '0' * 64]
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    assert result.returncode != 0 and 'must be separate' in result.stderr
    assert not (directories['weights'] / 'new').exists()

    env = os.environ | {'EVAL_DATA': str(directories['data']),
                        'EVAL_OUT': str(directories['metric'] / 'new'),
                        'EVAL_METRIC_MODEL': str(directories['metric'])}
    result = subprocess.run([sys.executable, str(ROOT / 'pipeline_scale.py')],
                            env=env, capture_output=True, text=True, check=False)
    assert result.returncode != 0 and 'must be separate' in result.stderr
    assert not (directories['metric'] / 'new').exists()


def test_stereo_and_da3_entrypoints_fail_safely(tmp_path):
    scenes = tmp_path / 'scenes'
    scenes.mkdir()
    env = os.environ | {'STEREO_FIRST_INPUT_ROOT': str(scenes),
                        'STEREO_FIRST_OUTPUT': str(scenes / 'new')}
    stereo = ROOT.parent / 'stereo/stereo_first_experiment.py'
    result = subprocess.run([sys.executable, str(stereo)], env=env, capture_output=True, text=True, check=False)
    assert result.returncode != 0 and 'must be separate' in result.stderr
    assert not (scenes / 'new').exists()
    benchmark = ROOT.parent / 'da3/benchmark_da3.py'
    result = subprocess.run([sys.executable, str(benchmark)], capture_output=True, text=True, check=False)
    assert result.returncode != 0 and '--checkpoint-sha256' in result.stderr


def test_da3_stage_protection_allows_sequential_wp2_layout(tmp_path):
    path = ROOT.parent / 'da3/da3_safety.py'
    spec = importlib.util.spec_from_file_location('da3_safety_for_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runs = tmp_path / 'spacegen'
    runs.mkdir()
    for scene in module.SCENES:
        (runs / scene).mkdir()
    output = runs / 'r2/wp2/review_fix'
    module.protect(output, runs)
    output.mkdir(parents=True)
    module.protect(output, runs)
    with pytest.raises(FileExistsError):
        module.require_absent(output)
    with pytest.raises(ValueError):
        module.protect(runs / module.SCENES[0] / 'review_fix', runs)
