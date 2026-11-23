import json
import os

import cv2
import numpy as np
import pytest
from da3_evaluate import OUT, da3, reference, score, valid


def test_metrics_known_values():
    ref = np.array([[1., 2., 4.]], dtype=np.float32)
    pred = np.array([[1., 1., 8.]], dtype=np.float32)
    got = score(pred, ref, valid(ref) & valid(pred))
    assert np.isclose(got['absrel'], .5)
    assert np.isclose(got['rmse_m'], np.sqrt(17 / 3))
    assert np.isclose(got['delta1'], 1 / 3)


def test_pixel_center_resize():
    raw = np.array([[0., 1.], [2., 3.]], dtype=np.float32)
    resized = cv2.resize(raw, (4, 4), interpolation=cv2.INTER_LINEAR)
    assert np.isclose(resized[1, 1], .75)
    assert np.isclose(resized[2, 2], 2.25)


@pytest.mark.skipif(os.environ.get('DEPTH_EXPERIMENT_REAL_ARTIFACTS') != '1' or any(not (OUT / name).is_file() for name in ('comparison.json', 'calibration.json', 'manifest.json')), reason='Real-artifact opt-in and DA3 results required')
def test_actual_calibration_and_score():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    cal = json.loads((OUT / 'calibration.json').read_text())
    result = json.loads((OUT / 'comparison.json').read_text())
    assert len(manifest['train']) == 24 and len(manifest['test']) == 27
    assert not set(manifest['train']) & set(manifest['test'])
    assert np.isclose(cal['da3_m_per_raw_unit'], np.median(list(cal['per_train_frame_diagnostic_ratios'].values())))
    stem = manifest['test'][0]
    if not (OUT / 'raw' / f'{stem}.npz').is_file():
        pytest.skip('Raw DA3 output unavailable')
    ref = reference(stem)
    pred = da3(stem, ref.shape) * cal['da3_m_per_raw_unit']
    independent = score(pred, ref, valid(ref) & valid(pred))
    recorded = result['per_frame'][0]['arms']['da3']['own_valid']
    assert np.isclose(independent['absrel'], recorded['absrel'], rtol=1e-12)
    assert np.isclose(independent['rmse_m'], recorded['rmse_m'], rtol=1e-12)
