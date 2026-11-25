import unittest

import numpy as np
from sanitize_mvsa import training_sources


class SanitizeTest(unittest.TestCase):
    def test_heldout_sources_and_targets_removed(self):
        src = np.array([[1, 2, -1], [0, 2, -1], [1, 0, -1]])
        actual = training_sources(src, [0, 1, 2])
        np.testing.assert_array_equal(actual, [[-1, -1, -1], [2, -1, -1], [1, -1, -1]])

    def test_invalid_source_rejected(self):
        with self.assertRaises(ValueError):
            training_sources(np.array([[2], [0]]), [0, 1])


if __name__ == "__main__":
    unittest.main()
