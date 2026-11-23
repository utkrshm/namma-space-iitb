"""Integration checks against real cached and produced maps."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

if (os.environ.get('DEPTH_EXPERIMENT_REAL_ARTIFACTS') != '1'
        or not os.environ.get('EVAL_OUT') or not os.environ.get('EVAL_DATA')
        or not (Path(os.environ['EVAL_DATA']) / 'images').is_dir()
        or not (Path(os.environ['EVAL_OUT']) / 'mvsa_fusion_corrected').is_dir()):
    pytest.skip('Explicit real-artifact opt-in and corrected outputs required', allow_module_level=True)
from corrected_run import (
    BASE,
    DATA,
    OUT,
    FusionSettings,
    fuse,
    independent_depth,
    textureless_map,
    tilted_inverse_depth,
)


@pytest.mark.parametrize('track,stem', [('exhaustive', 'frame_00217'), ('supplied', 'frame_00228')])
def test_real_fusion_matches_inputs(track, stem):
    root = BASE / 'full_runs' / track
    dep = root / 'intermediates/sfm_component_depth'
    required = [root / 'depth/mvsa' / f'{stem}.npy', dep / f'{stem}.npy',
                dep / 'alignment.json', dep / 'metric/scale.json', dep / 'metric' / f'{stem}.npy',
                DATA / 'images' / f'{stem}.jpg', OUT / track / 'predictions/mvsa_stereo_first_metric' / f'{stem}.npy']
    if not all(p.is_file() for p in required):
        pytest.skip('Required cached frame or corrected outputs unavailable')
    raw = np.load(root / 'depth/mvsa' / f'{stem}.npy')
    assert np.array_equal(raw, np.load(root / 'predictions/raw_mvsanywhere' / f'{stem}.npy'))
    mono = np.load(dep / f'{stem}.npy')
    fit = json.loads((dep / 'alignment.json').read_text())[stem]
    fitted = tilted_inverse_depth(mono, fit)
    rgb = cv2.cvtColor(cv2.imread(str(DATA / 'images' / f'{stem}.jpg')), cv2.COLOR_BGR2RGB)
    blank = textureless_map(cv2.resize(rgb, raw.shape[::-1], interpolation=cv2.INTER_AREA), .05)
    result = fuse(mono, fitted, raw, textureless=blank, settings=FusionSettings(stereo='mvsanywhere'), stereo_name='mvsanywhere')
    assert result.stereo == 'mvsanywhere'
    assert np.array_equal(result.depth, np.load(OUT / track / 'predictions/mvsa_mono_first' / f'{stem}.npy'))
    independent = independent_depth(raw, fitted, blank)[0]
    assert np.array_equal(independent, np.load(OUT / track / 'predictions/mvsa_stereo_first' / f'{stem}.npy'))
    assert not np.array_equal(result.depth, np.load(root / 'predictions/mono_first' / f'{stem}.npy'))
    entry = json.loads((dep / 'metric/scale.json').read_text())[stem]
    metric = np.load(dep / 'metric' / f'{stem}.npy')
    metric_inverse = 1 / np.maximum(metric * entry['scale'], 1e-12)
    metric_fused = fuse(mono, fitted, raw, textureless=blank, metric_inverse=metric_inverse,
                        near=entry['near'], settings=FusionSettings(stereo='mvsanywhere'),
                        stereo_name='mvsanywhere')
    assert np.array_equal(metric_fused.depth, np.load(OUT / track / 'predictions/mvsa_mono_first_metric' / f'{stem}.npy'))
    inverse = np.where(independent > 0, 1 / np.maximum(independent, 1e-12), 0)
    eligible = ((raw == 0) & (metric > 0) & (inverse > 0)
                & ((inverse > entry['near']) | (metric_inverse > entry['near'])))
    weight = 0.3 * cv2.GaussianBlur(eligible.astype(np.float32), (0, 0), 3) * eligible
    adapted = (1 - weight) * inverse + weight * metric_inverse
    adapted = np.where(adapted > 0, 1 / np.maximum(adapted, 1e-12), 0).astype(np.float32)
    np.testing.assert_array_equal(adapted, np.load(OUT / track / 'predictions/mvsa_stereo_first_metric' / f'{stem}.npy'))


def test_matched_and_train_disjoint():
    for track, expected in [('exhaustive', 27), ('supplied', 34)]:
        if not (OUT / track / 'scores.json').is_file() or not (BASE / 'full_runs' / track / 'shared_scale.json').is_file():
            pytest.skip('Required corrected scores or calibration unavailable')
        report = json.loads((OUT / track / 'scores.json').read_text())
        calibration = json.loads((BASE / 'full_runs' / track / 'shared_scale.json').read_text())
        assert len(report['frames']) == expected
        assert not set(report['frames']) & set(calibration['train_frame_ids'])
        assert all(v['common_pixels'] > 0 for v in report['frames'].values())
