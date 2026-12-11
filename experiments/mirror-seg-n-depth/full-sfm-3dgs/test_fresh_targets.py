import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fresh_targets import (
    fit_disparity,
    frame_depth_targets,
    load_da2_map,
    load_predictions,
    load_wp2_module,
    resize_depth,
)


class FitDisparityTests(unittest.TestCase):
    def test_fits_fresh_mvsa_and_excludes_reflective_pixels(self):
        disparity = np.arange(1, 17, dtype=np.float32).reshape(4, 4) / 20
        expected = 1 / (2 * disparity + 0.1)
        mask = np.zeros((4, 4), dtype=bool)
        mask[0, 0] = True
        mvsa = expected.copy()
        mvsa[0, 0] = 0.01
        aligned, report = fit_disparity(disparity, mvsa, mask, min_support=4)
        self.assertEqual(report["support"], 15)
        self.assertAlmostEqual(report["scale"], 2)
        self.assertAlmostEqual(report["shift"], 0.1)
        self.assertAlmostEqual(float(aligned[0, 0]), float(expected[0, 0]), places=5)

    def test_invalid_predictions_and_depths_remain_nan(self):
        disparity = np.array([[0.1, 0.2], [0.3, np.nan]], dtype=np.float32)
        mvsa = 1 / (2 * np.nan_to_num(disparity, nan=0.4) + 0.1)
        aligned, _ = fit_disparity(disparity, mvsa, np.zeros((2, 2), bool), min_support=3)
        self.assertTrue(np.isnan(aligned[1, 1]))

    def test_degenerate_support_fails(self):
        with self.assertRaisesRegex(ValueError, "degenerate"):
            fit_disparity(np.ones((2, 2)), np.ones((2, 2)), np.zeros((2, 2), bool))

    def test_official_output_names_and_missing_product_diagnostic(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "depth_np").mkdir()
            (root / "segmentation").mkdir()
            np.save(root / "depth_np" / "frame.npy", np.ones((3, 4), np.float32))
            cv2.imwrite(str(root / "segmentation" / "frame.jpg"), np.zeros((3, 4), np.uint8))
            disparity, mask, paths = load_predictions(root, "frame")
            self.assertEqual(disparity.shape, (3, 4))
            self.assertFalse(mask.any())
            self.assertTrue(paths["mask"].endswith("frame.jpg"))
            with self.assertRaisesRegex(FileNotFoundError, "absent"):
                load_predictions(root, "absent")

    def test_validity_aware_depth_resize_does_not_fill_holes(self):
        depth = np.array([[2, 0], [np.nan, 4]], dtype=np.float32)
        result = resize_depth(depth, (4, 4))
        self.assertEqual(result.shape, (4, 4))
        self.assertTrue(np.isfinite(result).all())
        self.assertGreaterEqual(float(result.min()), 0)

    def test_imports_wp2_implementation_from_explicit_checkout(self):
        checkout = Path("/home/utkarsh/r2-wt/depth/spacegen")
        if not (checkout / "src/spacegen/depth_fusion.py").is_file():
            self.skipTest("depth worktree is not available")
        self.assertTrue(callable(load_wp2_module(checkout)))

    def test_actual_wp2_prior_preserves_raw_mvsa_and_reports_holes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "mvsa").mkdir()
            raw = np.array([[2, 0], [3, 0]], dtype=np.float32)
            np.save(root / "mvsa" / "frame.npy", raw)
            prior_fn = load_wp2_module(Path("/home/utkarsh/r2-wt/depth/spacegen"))
            result = prior_fn(root, "frame")
            self.assertTrue(np.array_equal(result.depth, raw))
            self.assertTrue(np.array_equal(result.stereo_mask, raw > 0))
            self.assertEqual(int(result.report()["unresolved_pixels"]), 2)

    def test_low_track_camera_without_da2_fit_keeps_mvsa_and_uses_silica_fit(self):
        with tempfile.TemporaryDirectory() as folder:
            depth_dir = Path(folder)
            (depth_dir / "mvsa").mkdir()
            disparity = np.arange(1, 37, dtype=np.float32).reshape(6, 6) / 20
            expected = 1 / (3 * disparity + 0.3)
            mask = np.zeros((6, 6), dtype=bool)
            mask[:, :2] = True
            raw = expected.copy()
            raw[mask] = 0
            np.save(depth_dir / "mvsa" / "low-track.npy", raw)
            np.save(depth_dir / "low-track.npy", np.ones((6, 6), dtype=np.float32))
            # DA2 exists but has no alignment entry: actual WP2 returns raw MVSA.
            targets = frame_depth_targets(
                disparity,
                mask,
                raw,
                load_wp2_module(Path("/home/utkarsh/r2-wt/depth/spacegen")),
                depth_dir,
                "low-track",
                fit=None,
                min_support=4,
            )
            selected, wp2, _, stereo, fallback, fit, report = targets
            self.assertEqual(fit["support"], 24)
            self.assertAlmostEqual(fit["scale"], 3, places=6)
            self.assertTrue(np.allclose(wp2[~mask], raw[~mask]))
            self.assertTrue(np.allclose(selected[~mask], raw[~mask]))
            self.assertTrue(np.allclose(selected[mask], expected[mask], rtol=1e-5))
            self.assertEqual(int(stereo.sum()), 24)
            self.assertFalse(fallback.any())
            self.assertTrue(report["available"])

    def test_missing_da2_map_is_an_explicit_unprepared_error(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(FileNotFoundError, "missing required fresh DA2 map"),
        ):
            load_da2_map(Path(folder), "missing-frame")

    def test_failed_silica_fit_keeps_raw_wp2_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            depth_dir = Path(folder)
            (depth_dir / "mvsa").mkdir()
            raw = np.full((4, 4), 2.5, dtype=np.float32)
            np.save(depth_dir / "mvsa" / "bad-fit.npy", raw)
            selected, wp2, _, _, _, fit, report = frame_depth_targets(
                np.ones((4, 4), np.float32),
                np.zeros((4, 4), dtype=bool),
                raw,
                load_wp2_module(Path("/home/utkarsh/r2-wt/depth/spacegen")),
                depth_dir,
                "bad-fit",
                fit=None,
                min_support=4,
            )
            self.assertIn("failure", fit)
            self.assertTrue(np.allclose(wp2, raw))
            self.assertTrue(np.allclose(selected, raw))
            self.assertTrue(report["available"])


if __name__ == "__main__":
    unittest.main()
