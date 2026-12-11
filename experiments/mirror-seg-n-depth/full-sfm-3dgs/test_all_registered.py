"""Regression test for all_registered's track and video-continuity rules."""

import json
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, "/home/utkarsh/r2-wt/planes/spacegen/src")
from spacegen.sfm.solve import continuity, load_solution


class AllRegisteredAdmissionTest(unittest.TestCase):
    def test_skips_video_isolated_pose_but_ignores_track_cutoff(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            frames_dir = root / "frames"
            frames_dir.mkdir()
            sfm_dir = root / "sfm"
            model_dir = sfm_dir / "undistorted" / "sparse"
            (sfm_dir / "undistorted" / "images").mkdir(parents=True)
            model_dir.mkdir(parents=True)

            (model_dir / "cameras.txt").write_text("1 PINHOLE 10 10 5 5 5 5\n")
            image_rows = []
            records = []
            for index in range(9):
                name = f"{index:05d}.jpg"
                records.append({"name": name, "index": index, "position": index, "timestamp_s": float(index)})
                if index < 8:
                    tx = -100.0 if index == 7 else 0.0
                    image_rows.extend((f"{index + 1} 1 0 0 0 {tx} 0 0 1 {name}\n", "\n"))
            (model_dir / "images.txt").write_text("".join(image_rows))
            (model_dir / "points3D.txt").write_text("\n")
            (frames_dir / "frames.json").write_text(json.dumps({"kind": "video", "frames": records}))

            solution = load_solution(sfm_dir, frames_dir, min_points=30, admission_policy="all_registered")
            import pycolmap

            reconstruction = pycolmap.Reconstruction(model_dir)
            self.assertIn("00007.jpg", continuity(reconstruction, records)["isolated"])

            self.assertEqual(len(solution.cameras), 7)
            self.assertEqual(
                {camera.name for camera in solution.cameras},
                {f"{i:05d}.jpg" for i in range(7)},
            )
            self.assertEqual(len(solution.points), 0)
            self.assertEqual(solution.frames[-1]["name"], "00006.jpg")

            image_records = [
                {key: value for key, value in record.items() if key != "timestamp_s"}
                for record in records
            ]
            (frames_dir / "frames.json").write_text(
                json.dumps({"kind": "images", "frames": image_records})
            )
            image_solution = load_solution(
                sfm_dir, frames_dir, min_points=30, admission_policy="all_registered"
            )
            self.assertEqual(len(image_solution.cameras), 8)
            self.assertIn("00007.jpg", {camera.name for camera in image_solution.cameras})


if __name__ == "__main__":
    unittest.main()
