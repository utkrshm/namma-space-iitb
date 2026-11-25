import unittest

import numpy as np
import torch
from prior_override import apply_reflective_prior, apply_wp2_prior
from spacegen.splat.train import Prior, prior_weights


class OverrideTest(unittest.TestCase):
    def test_wp2_replaces_nonplane_without_touching_planes(self):
        ones = torch.ones((2, 2))
        planes = torch.tensor([[True, False], [False, False]])
        prior = Prior(ones, ones * 3, None, planes, ones, ones * 4)
        depth = np.array([[2, 2], [np.nan, 4]], np.float32)
        result = apply_wp2_prior(prior, depth, np.ones((2, 2)), np.ones((2, 2), bool))
        self.assertEqual(result.metric[0, 0].item(), 3)
        self.assertEqual(result.metric[0, 1].item(), 0.5)
        self.assertEqual(result.metric[1, 0].item(), 0)
        self.assertEqual(result.confidence[1, 0].item(), 0)
        self.assertFalse(result.measured[0, 0].item())

    def test_override_after_frozen_planes_and_invalid_depth(self):
        ones = torch.ones((3, 3))
        prior = Prior(ones, ones * 3, ones.bool(), ones.bool(), ones * 0.5, ones * 4)
        mask = np.zeros((3, 3), dtype=bool)
        mask[0, :2] = True
        depth = np.ones((3, 3), dtype=np.float32) * 2
        depth[0, 1] = np.nan
        result = apply_reflective_prior(prior, mask, depth)
        self.assertEqual(result.metric[0, 0].item(), 0.5)
        self.assertEqual(result.metric[0, 1].item(), 0)
        self.assertEqual(result.metric[1, 1].item(), 3)
        self.assertFalse(result.planar[0, 0].item())
        self.assertFalse(result.measured[0, 0].item())
        self.assertEqual(result.confidence[0, 1].item(), 0)
        valid, _, _, _ = prior_weights(result, ones)
        self.assertTrue(valid[0, 0].item())
        self.assertFalse(valid[0, 1].item())
        self.assertTrue(valid[1, 1].item())

    def test_missing_prior_or_mismatched_grid_rejected(self):
        with self.assertRaises(ValueError):
            apply_reflective_prior(None, np.zeros((1, 1), bool), np.ones((1, 1)))
        ones = torch.ones((2, 2))
        with self.assertRaises(ValueError):
            apply_reflective_prior(Prior(ones, ones, None, None), np.zeros((1, 1), bool), ones)


if __name__ == "__main__":
    unittest.main()
