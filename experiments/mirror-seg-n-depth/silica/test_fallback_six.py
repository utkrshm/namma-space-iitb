"""Integration checks against the actual six-frame input bundle and run."""

import json
import unittest

import numpy as np
import pycolmap
from fallback_six import BASE, MIN_POINTS, OUT
from spacegen.depth_fusion import splat_depth_prior


class FallbackSixTest(unittest.TestCase):
    def test_report_matches_frozen_fallback_and_sparse_tracks(self):
        report = json.loads((OUT / "report.json").read_text())
        model = pycolmap.Reconstruction(str(BASE / "sfm/undistorted/sparse"))
        images = {image.name.removesuffix(".jpg"): image for image in model.images.values()}
        self.assertEqual(len(report["frames"]), 6)
        for row in report["frames"]:
            with self.subTest(frame=row["id"]):
                stem = row["id"]
                self.assertEqual(images[stem].num_points3D, row["observed_sfm_tracks"])
                self.assertLess(row["observed_sfm_tracks"], MIN_POINTS)
                self.assertFalse((BASE / "depth/mvsa" / f"{stem}.npy").exists())
                self.assertTrue(np.isfinite(np.load(BASE / "depth" / f"{stem}.npy")).any())
                prior = splat_depth_prior(BASE / "depth", stem, fit={})
                self.assertEqual(prior.report(), row["fallback"])
                self.assertEqual(row["fallback"]["filled_pixels"], 0)
                self.assertFalse((OUT / "depth" / f"{stem}.npy").exists())


if __name__ == "__main__":
    unittest.main()
