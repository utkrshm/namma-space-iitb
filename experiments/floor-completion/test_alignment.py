import unittest

import numpy as np
from alignment import robust_sim3


class AlignmentTests(unittest.TestCase):
    def test_robust_similarity_rejects_outlier(self):
        rng = np.random.default_rng(5)
        source = rng.normal(size=(20, 3))
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        target = 2.5 * source @ rotation.T + [2, -3, 5]
        target[0] += 50
        scale, actual_rotation, translation, inliers, residual = robust_sim3(
            source, target, 0.01, iterations=100
        )
        self.assertFalse(inliers[0])
        self.assertEqual(inliers.sum(), 19)
        np.testing.assert_allclose(scale, 2.5, atol=1e-10)
        np.testing.assert_allclose(actual_rotation, rotation, atol=1e-10)
        np.testing.assert_allclose(translation, [2, -3, 5], atol=1e-10)
        self.assertLess(residual[1:].max(), 1e-10)
        np.testing.assert_array_equal(inliers, residual < 0.01)

    def test_degenerate_anchors_rejected(self):
        with self.assertRaisesRegex(ValueError, "degenerate"):
            robust_sim3(np.zeros((4, 3)), np.zeros((4, 3)), 0.1)


if __name__ == "__main__":
    unittest.main()
