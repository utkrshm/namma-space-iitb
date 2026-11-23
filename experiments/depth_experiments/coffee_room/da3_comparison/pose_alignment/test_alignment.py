"""Checks for official alignment direction and saved real experiment outputs."""
import importlib.util
import json
import os
import unittest

if importlib.util.find_spec('depth_anything_3') is None:
    raise unittest.SkipTest('External DA3 package is unavailable')

import numpy as np
import torch
from compare import DATA, OUT, PARENT
from depth_anything_3.api import DepthAnything3
from depth_anything_3.specs import Prediction
from depth_anything_3.utils.pose_align import align_poses_umeyama


class AlignmentTests(unittest.TestCase):
    def test_known_similarity_and_official_api(self):
        centres = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=np.float32)
        input_c2w = np.tile(np.eye(4, dtype=np.float32), (len(centres), 1, 1))
        input_c2w[:, :3, 3] = centres
        predicted_c2w = input_c2w.copy()
        predicted_c2w[:, :3, 3] = 2 * centres + [1, 3, 5]
        input_w2c = np.linalg.inv(input_c2w)
        predicted_w2c = np.linalg.inv(predicted_c2w)[:, :3, :]
        _, _, factor = align_poses_umeyama(predicted_w2c, input_w2c)
        self.assertAlmostEqual(factor, 2.0, places=6)
        depth = np.full((len(centres), 2, 2), 6, dtype=np.float32)
        pred = Prediction(depth=depth, is_metric=0, extrinsics=predicted_w2c)
        got = DepthAnything3._align_to_input_extrinsics_intrinsics(
            None, torch.from_numpy(input_w2c), torch.eye(3).repeat(len(centres), 1, 1), pred, True
        )
        np.testing.assert_allclose(got.depth, 3.0, rtol=1e-6)
        np.testing.assert_array_equal(got.extrinsics, input_w2c[:, :3, :])

    @unittest.skipUnless(os.environ.get('DEPTH_EXPERIMENT_REAL_ARTIFACTS') == '1' and all(p.is_file() for p in (OUT / 'comparison.json', OUT / 'calibration.json', PARENT / 'manifest.json', DATA / 'test.txt')), 'Real-artifact opt-in and aligned results required')
    def test_real_saved_results(self):
        manifest = json.loads((PARENT / 'manifest.json').read_text())
        calibration = json.loads((OUT / 'calibration.json').read_text())
        report = json.loads((OUT / 'comparison.json').read_text())
        test_ids = set((DATA / 'test.txt').read_text().split())
        self.assertEqual(len(manifest['train']), 24)
        self.assertEqual(len(report['per_frame']), 27)
        self.assertFalse(test_ids.intersection(manifest['train']))
        for arm, votes in calibration['train_frame_diagnostic_ratios'].items():
            self.assertEqual(set(votes), set(manifest['train']))
            self.assertAlmostEqual(calibration['da3_scales_m_per_depth_unit'][arm], np.median(list(votes.values())))
        for stem in manifest['train'] + manifest['test']:
            if not (PARENT / 'raw' / (stem + '.npz')).is_file() or not (OUT / 'aligned' / (stem + '.npz')).is_file():
                self.skipTest('Saved DA3 predictions unavailable')
            with np.load(PARENT / 'raw' / (stem + '.npz')) as raw, np.load(OUT / 'aligned' / (stem + '.npz')) as aligned:
                np.testing.assert_array_equal(raw['input_stems'], aligned['input_stems'])
                np.testing.assert_array_equal(raw['confidence'], aligned['confidence'])
                np.testing.assert_allclose(aligned['depth'], raw['depth'] / aligned['umeyama_scale'], rtol=1e-6)
                self.assertEqual(len(raw['input_stems']), 8)
        self.assertEqual(len(report['context_ratios']['raw']), len(report['context_ratios']['aligned']))


if __name__ == '__main__':
    unittest.main()
