"""End-to-end wrapper smoke against real Coffee Room images/depth and a synthetic SfM model."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pycolmap
from benchmark import DEFAULT_CAPTURE, supplied_metadata

SCRIPT_DIR = Path(__file__).resolve().parent
WRAPPER = SCRIPT_DIR / "run_experiment.sh"
FRAME_IDS = ("frame_00001", "frame_00002", "frame_00003", "frame_00004")
ANCHOR_IDS = ("frame_00001", "frame_00003", "frame_00004")


def project(world_point, camera_to_world, intrinsics):
    world_to_camera = np.linalg.inv(camera_to_world)
    point_camera = world_to_camera[:3, :3] @ world_point + world_to_camera[:3, 3]
    fx, fy, cx, cy = intrinsics
    return np.array([fx * point_camera[0] / point_camera[2] + cx,
                     fy * point_camera[1] / point_camera[2] + cy])


def write_synthetic_model(model_dir, metadata, poses):
    """Write a valid COLMAP text reconstruction with three strong anchors and one sparse view."""
    model_dir.mkdir()
    width, height = int(metadata["w"]), int(metadata["h"])
    intrinsics = tuple(float(metadata[key]) for key in ("fl_x", "fl_y", "cx", "cy"))
    observations = {frame: [] for frame in FRAME_IDS}
    points = []

    def add_point(xyz, observations_for_point):
        point_id = len(points) + 1
        track = []
        for frame, xy in observations_for_point:
            point2d_index = len(observations[frame])
            observations[frame].append((float(xy[0]), float(xy[1]), point_id))
            track.extend((str(FRAME_IDS.index(frame) + 1), str(point2d_index)))
        points.append((point_id, np.asarray(xyz, float), track))

    # A shared, spatially distributed point set supports sparse frame 2 from
    # strong anchors 1 and 3 with genuine parallax in the supplied cameras.
    sparse_candidates = {}
    candidate_frame = FRAME_IDS[1]
    anchor_pair = (FRAME_IDS[0], FRAME_IDS[2])
    for v in np.linspace(140, 850, 12):
        for u in np.linspace(80, 660, 12):
            fx, fy, cx, cy = intrinsics
            point_camera = np.array([(u - cx) * 3.2 / fx, (v - cy) * 3.2 / fy, 3.2])
            xyz = poses[candidate_frame][:3, :3] @ point_camera + poses[candidate_frame][:3, 3]
            projected = {candidate_frame: np.array([u, v])}
            visible = True
            for frame in anchor_pair:
                camera_point = np.linalg.inv(poses[frame])[:3, :3] @ xyz + np.linalg.inv(poses[frame])[:3, 3]
                xy = project(xyz, poses[frame], intrinsics)
                visible &= (camera_point[2] > 0 and 0 <= xy[0] < width and 0 <= xy[1] < height)
                projected[frame] = xy
            if visible:
                cell = (int(u / (width / 4)), int(v / (height / 4)))
                sparse_candidates.setdefault(cell, []).append((xyz, projected))

    selected_shared = []
    for cell in sorted(sparse_candidates):
        selected_shared.extend(sparse_candidates[cell][:2])
    if len(selected_shared) < 12 or len({(int(item[1][candidate_frame][0] / (width / 4)),
                                          int(item[1][candidate_frame][1] / (height / 4)))
                                         for item in selected_shared}) < 4:
        raise AssertionError("Synthetic sparse tracks do not cover at least four image cells")
    for xyz, projected in selected_shared:
        add_point(xyz, [(frame, projected[frame]) for frame in
                        (FRAME_IDS[0], candidate_frame, FRAME_IDS[2])])

    # Strong camera anchors each receive an independent 8x8 reprojection grid.
    for frame in ANCHOR_IDS:
        for v in np.linspace(70, height - 70, 8):
            for u in np.linspace(60, width - 60, 8):
                fx, fy, cx, cy = intrinsics
                point_camera = np.array([(u - cx) * 3.0 / fx, (v - cy) * 3.0 / fy, 3.0])
                xyz = poses[frame][:3, :3] @ point_camera + poses[frame][:3, 3]
                add_point(xyz, [(frame, [u, v])])

    (model_dir / "cameras.txt").write_text(
        f"1 PINHOLE {width} {height} {intrinsics[0]} {intrinsics[1]} {intrinsics[2]} {intrinsics[3]}\n")
    image_rows = []
    for image_id, frame in enumerate(FRAME_IDS, start=1):
        world_to_camera = np.linalg.inv(poses[frame])
        quaternion_xyzw = pycolmap.Rotation3d(world_to_camera[:3, :3]).quat
        quaternion_wxyz = [quaternion_xyzw[3], *quaternion_xyzw[:3]]
        pose_fields = " ".join(str(float(value)) for value in
                               [*quaternion_wxyz, *world_to_camera[:3, 3]])
        image_rows.append(f"{image_id} {pose_fields} 1 {frame}.jpg")
        image_rows.append(" ".join(
            f"{x} {y} {point_id}" for x, y, point_id in observations[frame]))
    (model_dir / "images.txt").write_text("\n".join(image_rows) + "\n")
    point_rows = []
    for point_id, xyz, track in points:
        point_rows.append(f"{point_id} {xyz[0]} {xyz[1]} {xyz[2]} 100 150 200 0 " + " ".join(track))
    (model_dir / "points3D.txt").write_text("\n".join(point_rows) + "\n")


@unittest.skipUnless(DEFAULT_CAPTURE.is_dir(), "Coffee Room source data is not installed")
class WrapperSmokeTests(unittest.TestCase):
    def test_wrapper_completes_with_real_capture_and_synthetic_pycolmap_model(self):
        metadata, all_poses = supplied_metadata(DEFAULT_CAPTURE)
        poses = {frame: all_poses[frame] for frame in FRAME_IDS}

        with tempfile.TemporaryDirectory(prefix="floor-completion-smoke-") as temporary:
            root = Path(temporary)
            model_dir = root / "synthetic-sfm"
            output_dir = root / "run"
            write_synthetic_model(model_dir, metadata, poses)

            environment = os.environ.copy()
            environment.pop("SEND_TELEGRAM", None)
            environment.pop("HERDR_PANE_ID", None)
            result = subprocess.run(
                [str(WRAPPER), str(output_dir), "--capture", str(DEFAULT_CAPTURE),
                 "--sfm-model", str(model_dir), "--max-frames", "4",
                 "--max-points-per-frame", "1500"],
                env=environment, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((output_dir / "COMPLETE").is_file())
            self.assertTrue((output_dir / "report.md").is_file())
            self.assertTrue((output_dir / "report.json").is_file())
            self.assertTrue(list((output_dir / "figures").glob("*.png")))

            report = json.loads((output_dir / "report.json").read_text())
            sparse_frame = report["admission"]["per_frame"]["frame_00002"]
            self.assertTrue(sparse_frame["accepted"], sparse_frame)
            self.assertEqual(sparse_frame["reason"], "linked_sparse_independent_evidence")
            self.assertGreaterEqual(report["admission"]["strong_anchor_count"], 3)
            self.assertFalse(report["admission"]["real_frame_timestamps_available"])
            self.assertEqual(report["frames"]["used_for_both_floor_estimates_and_scores"], list(FRAME_IDS))
            self.assertTrue(report["frames"]["same_frames_for_both_candidates"])
            self.assertGreater(report["floor_estimates"]["baseline_vs_recovered_floor_score"]["floor_evidence_points"], 10)
            self.assertFalse((output_dir / "sfm-work").exists())

    def test_fresh_pycolmap_pipeline_on_eight_real_frames(self):
        # This actual capture segment has useful sequential overlap and enough
        # camera-center variation for image-only registration and Sim(3).
        frame_ids = tuple(f"frame_{index:05d}" for index in range(170, 178))
        source_metadata = json.loads((DEFAULT_CAPTURE / "transformations_colmap.json").read_text())
        frame_records = {Path(item["file_path"]).stem: item for item in source_metadata["frames"]}

        with tempfile.TemporaryDirectory(prefix="floor-completion-fresh-smoke-") as temporary:
            root = Path(temporary)
            capture = root / "capture"
            images = capture / "images"
            depths = capture / "reference_depth"
            images.mkdir(parents=True)
            depths.mkdir()
            frames = []
            for frame in frame_ids:
                shutil.copyfile(DEFAULT_CAPTURE / "images" / f"{frame}.jpg", images / f"{frame}.jpg")
                shutil.copyfile(DEFAULT_CAPTURE / "reference_depth" / f"{frame}.png", depths / f"{frame}.png")
                record = dict(frame_records[frame])
                record["depth_file_path"] = f"./reference_depth/{frame}.png"
                frames.append(record)
            metadata = {key: value for key, value in source_metadata.items() if key != "frames"}
            metadata["frames"] = frames
            (capture / "transformations_colmap.json").write_text(json.dumps(metadata))
            output = root / "fresh-run"

            environment = os.environ.copy()
            environment.pop("SEND_TELEGRAM", None)
            environment.pop("HERDR_PANE_ID", None)
            result = subprocess.run(
                [str(WRAPPER), str(output), "--capture", str(capture),
                 "--pipeline", str(SCRIPT_DIR / "pipeline_sfm.py"),
                 "--max-frames", "8", "--max-points-per-frame", "1800",
                 "--anchor-threshold", "0.5"],
                env=environment, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((output / "COMPLETE").is_file())
            self.assertTrue((output / "report.json").is_file())
            report = json.loads((output / "report.json").read_text())
            self.assertGreaterEqual(report["frames"]["registered_cameras"], 3)
            self.assertEqual(report["capture"], str(capture.resolve()))
            self.assertTrue((output / "sfm-work" / "sfm" / "database.db").is_file())
            self.assertTrue(list((output / "figures").glob("*_floor_overlay.png")))


if __name__ == "__main__":
    unittest.main()
