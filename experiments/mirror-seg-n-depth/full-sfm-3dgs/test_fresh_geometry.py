"""CLI validation that does not invoke GPU stages or read historical outputs."""

import subprocess
import sys
import unittest
from pathlib import Path

from fresh_geometry import depth_grid


SCRIPT = Path(__file__).with_name("fresh_geometry.py")


class GeometryCliTests(unittest.TestCase):
    def test_grid_matches_depth_read_rgb_downscale_rounding(self):
        self.assertEqual(depth_grid([(1001, 801), (1001, 801)], 4), (250, 200))

    def test_grid_rejects_varying_image_dimensions(self):
        with self.assertRaisesRegex(ValueError, "dimensions vary"):
            depth_grid([(1000, 800), (1000, 801)], 4)

    def test_grid_rejects_no_images_or_invalid_downscale(self):
        with self.assertRaisesRegex(ValueError, "no registered images"):
            depth_grid([], 4)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            depth_grid([(100, 100)], 0)

    def test_rejects_fewer_than_two_sources_before_reading_run(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "export", "/nonexistent", "--sources", "1"],
            text=True, capture_output=True, check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("at least two sources", result.stderr)

if __name__ == "__main__":
    unittest.main()
