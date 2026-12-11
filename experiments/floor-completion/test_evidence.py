import tempfile
import unittest
from pathlib import Path

import numpy as np
from evidence import bounded_footprint, discover_frame_evidence, require_independent_sfm


class EvidenceTests(unittest.TestCase):
    def test_prefers_reference_and_does_not_invent_missing_depth(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory)
            (capture / "images").mkdir()
            (capture / "reference_depth").mkdir()
            (capture / "wp2" / "mvsa").mkdir(parents=True)
            (capture / "images" / "frame_00001.jpg").touch()
            (capture / "images" / "frame_00002.jpg").touch()
            (capture / "reference_depth" / "frame_00001.png").touch()
            (capture / "wp2" / "mvsa" / "frame_00001.npy").touch()

            evidence = discover_frame_evidence(capture, capture / "wp2" / "mvsa")

        self.assertEqual([(item.frame_id, item.source) for item in evidence],
                         [("frame_00001", "reference_depth")])
        self.assertIn("not independent", evidence[0].provenance)

    def test_missing_capture_and_independent_model_fail_clearly(self):
        with self.assertRaisesRegex(FileNotFoundError, "image directory"):
            discover_frame_evidence(Path("/does/not/exist"))
        with self.assertRaisesRegex(FileNotFoundError, "Independent SfM model not configured"):
            require_independent_sfm(None)

    def test_bounded_footprint_preserves_gaps(self):
        points = np.array([[0.0, 0.0], [0.1, 0.0], [100.0, 0.0]])
        bounded = bounded_footprint(points, cell_size=1.0, min_observations=2)
        np.testing.assert_array_equal(bounded, [[0, 0]])
        with self.assertRaises(ValueError):
            bounded_footprint(np.empty((0, 2)), 2.0)


if __name__ == "__main__":
    unittest.main()
