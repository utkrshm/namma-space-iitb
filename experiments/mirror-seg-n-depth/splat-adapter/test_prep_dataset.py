import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from prep_dataset import (
    fit_depth,
    job_sources,
    load_wp2,
    paint_reflective,
    read_mask,
    six_sources,
    source_safe,
    wp2_prior,
)


class PreparationTest(unittest.TestCase):
    def test_reflective_paint_with_invalid_depth(self):
        rgb = np.full((1, 3, 3), 42, np.uint8)
        depth = np.array([[1.0, np.nan, 1.0]], np.float32)
        mask = np.array([[True, True, False]])
        painted, grain, constant = paint_reflective(rgb, depth, mask, np.eye(3), np.eye(4))
        np.testing.assert_array_equal(painted[0, 1], [211, 211, 211])
        self.assertIn(int(painted[0, 0, 0]), (169, 211))
        np.testing.assert_array_equal(painted[0, 0], np.repeat(painted[0, 0, 0], 3))
        np.testing.assert_array_equal(painted[0, 2], rgb[0, 2])
        self.assertTrue(np.isnan(depth[0, 1]))
        self.assertEqual((grain, constant), (1, 1))

    def test_softer_gray_paint(self):
        rgb = np.full((1, 3, 3), 42, np.uint8)
        depth = np.array([[1.0, np.nan, 1.0]], np.float32)
        mask = np.array([[True, True, False]])
        painted, grain, constant = paint_reflective(
            rgb, depth, mask, np.eye(3), np.eye(4), cell_m=0.1, low=184, high=196
        )
        self.assertIn(int(painted[0, 0, 0]), (184, 196))
        np.testing.assert_array_equal(painted[0, 1], [190, 190, 190])
        np.testing.assert_array_equal(painted[0, 2], rgb[0, 2])
        self.assertEqual((grain, constant), (1, 1))

    def test_frozen_wp2_raw_and_bound(self):
        raw = np.full((250, 250), 2, np.float32)
        raw[0, 0] = 7539
        depth, confidence, stereo, fallback = wp2_prior(
            load_wp2(), "test-no-mono-file", raw, np.zeros((250, 250, 3), np.uint8), {}, 20
        )
        self.assertTrue(np.isnan(depth[0, 0]))
        self.assertEqual(confidence[0, 0], 0)
        self.assertEqual(depth[1, 1], 2)
        self.assertTrue(stereo[1, 1])
        self.assertFalse(fallback.any())

    def test_positive_fit_mask_invalid_and_bound(self):
        disp = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
        observed = 1 / (2 * disp + 1)
        observed[0, 4] = 7539
        mask = np.array([[False, False, False, True, False, False]])
        depth, stats = fit_depth(disp, observed, mask, 10, min_support=3)
        self.assertAlmostEqual(stats["scale"], 2)
        self.assertEqual(stats["support"], 4)
        np.testing.assert_allclose(depth, 1 / (2 * disp + 1))

    def test_nonpositive_scale_and_degenerate_rejected(self):
        x = np.arange(1.0, 6.0)[None, :]
        with self.assertRaisesRegex(ValueError, "scale"):
            fit_depth(x, x, np.zeros_like(x, bool), 10, min_support=2)
        with self.assertRaisesRegex(ValueError, "support"):
            fit_depth(np.ones_like(x), x, np.zeros_like(x, bool), 10, min_support=2)

    def test_invalid_aligned_values_remain_invalid(self):
        x = np.array([[1.0, 2.0, 3.0, 0.0, np.nan, 1e-9]])
        observed = np.array([[1.0, 0.5, 1 / 3, 1.0, 1.0, 1.0]])
        mask = np.array([[False, False, False, True, True, True]])
        depth, _ = fit_depth(x, observed, mask, 10, min_support=3)
        self.assertTrue(np.isnan(depth[0, 3:]).all())

    def test_missing_and_empty_mask(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mask.png"
            with self.assertRaises(FileNotFoundError):
                read_mask(path)
            cv2.imwrite(str(path), np.zeros((1000, 1000), np.uint8))
            self.assertFalse(read_mask(path).any())
            pixels = np.full((1000, 1000), 127, np.uint8)
            pixels[0, 0] = 128
            cv2.imwrite(str(path), pixels)
            self.assertEqual(read_mask(path, 128).sum(), 1)

    def test_source_provenance_and_job(self):
        positions = {"a": 1, "b": 2, "c": 3, "h": 8}
        self.assertTrue(source_safe("a", ["b", "c"], positions))
        for sources in (["h"], ["missing"], [], ["a"], ["b", "b"]):
            self.assertFalse(source_safe("a", sources, positions))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "job.npz"
            np.savez(path, stems=np.array(["a", "b"]), sources=np.array([[1, -1], [0, -1]]))
            self.assertEqual(job_sources(path), {"a": ["b"], "b": ["a"]})
            np.savez(path, paths=np.array(["/x/a.jpg", "/x/b.jpg", "/x/c.jpg"]))
            policy = Path(folder) / "policy.json"
            policy.write_text(json.dumps([{"id": "a", "sources": [1, 2]}]))
            self.assertEqual(six_sources(policy, path), {"a": ["b", "c"]})


if __name__ == "__main__":
    unittest.main()
