import unittest

import numpy as np
from adapter import gray_surface, select_depth


class AdapterTest(unittest.TestCase):
    def test_depth_selection_never_crosses_mask(self):
        result = select_depth(
            np.array([[1, 2], [3, 4]]),
            np.array([[5, np.nan], [7, 8]]),
            np.array([[False, True], [True, False]]),
        )
        np.testing.assert_allclose(result, [[1, np.nan], [7, 4]], equal_nan=True)

    def test_depth_rejects_nonboolean_mask(self):
        with self.assertRaises(ValueError):
            select_depth(np.ones((1, 1)), np.ones((1, 1)), np.ones((1, 1)))

    def test_world_texture_consistent_across_translated_views(self):
        rgb = np.full((1, 2, 3), 42, dtype=np.uint8)
        depth = np.ones((1, 2))
        mask1 = np.array([[False, True]])
        mask2 = np.array([[True, False]])
        pose = np.eye(4)
        pose[0, 3] = 1
        a = gray_surface(rgb, depth, mask1, np.eye(3), np.eye(4))
        b = gray_surface(rgb, depth, mask2, np.eye(3), pose)
        np.testing.assert_array_equal(a[0, 1], b[0, 0])
        np.testing.assert_array_equal(a[0, 0], rgb[0, 0])
        self.assertIn(int(a[0, 1, 0]), (0xD3, 0xA9))
        np.testing.assert_array_equal(a[0, 1], np.repeat(a[0, 1, 0], 3))

    def test_invalid_surface_and_nonrigid_pose_rejected(self):
        rgb = np.zeros((1, 1, 3), dtype=np.uint8)
        mask = np.ones((1, 1), dtype=bool)
        with self.assertRaises(ValueError):
            gray_surface(rgb, np.full((1, 1), np.nan), mask, np.eye(3), np.eye(4))
        pose = np.eye(4)
        pose[0, 0] = 2
        with self.assertRaises(ValueError):
            gray_surface(rgb, np.ones((1, 1)), mask, np.eye(3), pose)


if __name__ == "__main__":
    unittest.main()
