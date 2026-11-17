"""Small independent checks for the archived DA3 comparison contract."""

import ast
import unittest
from pathlib import Path

import cv2
import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "da3"


class Da3ExperimentTest(unittest.TestCase):
    def test_scripts_compile_and_use_external_paths(self):
        for path in EXPERIMENT.glob("*.py"):
            with self.subTest(script=path.name):
                source = path.read_text()
                ast.parse(source, filename=str(path))
                self.assertNotIn("/home/utkarsh/", source)
                self.assertIn("WP2_ROOT", source)

    def test_opencv_resize_uses_pixel_centres(self):
        source = np.tile(np.arange(11, dtype=np.float32), (3, 1))

        resized = cv2.resize(source, (7, 3), interpolation=cv2.INTER_LINEAR)
        expected = (np.arange(7) + 0.5) * 11 / 7 - 0.5

        np.testing.assert_allclose(resized[1], expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
