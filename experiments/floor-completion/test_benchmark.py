import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from benchmark import (
    depth_cloud,
    floor_basis,
    footprint_cells,
    homogeneous_pose,
    load_depth_map,
    opengl_pose_to_opencv,
    plane_depth_image,
    supplied_metadata,
    validate_pose,
)


class BenchmarkGeometryTests(unittest.TestCase):
    def test_uint16_millimetres_unproject_and_mask_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            depth_path, image_path = root / "depth.png", root / "frame.jpg"
            cv2.imwrite(str(depth_path), np.array([[1000, 0], [2000, 1000]], dtype=np.uint16))
            cv2.imwrite(str(image_path), np.zeros((2, 2, 3), dtype=np.uint8))
            depth_map = load_depth_map(depth_path, "reference_depth", (2, 2))
            points, depth, mask, rgb = depth_cloud(depth_map, image_path, np.eye(4),
                                                   1, 1, 0, 0)

        self.assertEqual(len(points), 3)
        self.assertEqual(mask.tolist(), [[True, False], [True, True]])
        np.testing.assert_allclose(depth[mask], [1, 2, 1])
        np.testing.assert_allclose(points[0], [0, 0, 1])
        np.testing.assert_allclose(points[1], [0, 2, 2])
        self.assertEqual(rgb.shape, (2, 2, 3))

    def test_metric_depth_is_not_scaled_with_aligned_camera_center(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            depth_path, image_path = root / "depth.png", root / "frame.jpg"
            cv2.imwrite(str(depth_path), np.array([[1000]], dtype=np.uint16))
            cv2.imwrite(str(image_path), np.zeros((1, 1, 3), dtype=np.uint8))
            aligned_camera = np.eye(4)
            aligned_camera[:3, 3] = [7, 0, 0]
            depth_map = load_depth_map(depth_path, "reference_depth", (1, 1))
            points, _, _, _ = depth_cloud(depth_map, image_path, aligned_camera, 1, 1, 0, 0)

        np.testing.assert_allclose(points, [[7, 0, 1]])

    def test_plane_depth_is_camera_z_and_parallel_rays_are_invalid(self):
        camera = np.eye(4)
        basis = floor_basis([0, 0, 1])
        # Support all cells reached by the 2x2 test image.
        world = np.array([[[0, 0, 2], [2, 0, 2]], [[0, 2, 2], [2, 2, 2]]], float)
        coordinates = np.stack(((world - np.array([0, 0, 0])) @ basis[1],
                                (world - np.array([0, 0, 0])) @ basis[2]), axis=-1)
        support = np.unique(np.floor(coordinates).reshape(-1, 2).astype(int), axis=0)
        actual_depth = np.array([[1, 0], [2, 3]], float)
        actual_mask = actual_depth > 0
        depth, visible, occluded, supported = plane_depth_image(
            np.array([0, 0, 1]), 2, camera, 1, 1, 0, 0, (2, 2),
            1, support, np.zeros(3), basis[1], basis[2], actual_depth, actual_mask)
        np.testing.assert_allclose(depth[np.isfinite(depth)], [2, 2, 2])
        self.assertTrue(occluded[0, 0])
        self.assertFalse(visible[0, 0])
        self.assertTrue(visible[0, 1])  # invalid actual depth does not invent occlusion
        self.assertTrue(np.all(supported))

    def test_supplied_opengl_transform_is_converted_and_validated(self):
        opengl_pose = np.eye(4)
        opengl_pose[:3, 3] = [1, 2, 3]
        converted = opengl_pose_to_opencv(opengl_pose)
        self.assertEqual(converted[:3, 3].tolist(), [1, 2, 3])
        np.testing.assert_array_equal(converted[:3, :3], np.diag([1, -1, -1]))
        with self.assertRaisesRegex(ValueError, "4x4 homogeneous"):
            validate_pose(np.eye(3), "bad")
        invalid = np.eye(4); invalid[3, 0] = 1
        with self.assertRaisesRegex(ValueError, "last row"):
            validate_pose(invalid, "bad")

    def test_promotes_pycolmap_three_by_four_rigid_pose(self):
        pose = np.array([[1, 0, 0, 2], [0, 1, 0, 3], [0, 0, 1, 4]], dtype=float)
        promoted = homogeneous_pose(pose, "pycolmap")
        np.testing.assert_array_equal(promoted[:3], pose)
        np.testing.assert_array_equal(promoted[3], [0, 0, 0, 1])

    def test_footprint_contains_only_near_plane_points_in_shared_basis(self):
        estimate = SimpleNamespace(normal=np.array([0., 0., 1.]), offset=0.)
        points = np.array([[0, 0, 0.02], [0.2, 0, 0.04], [1, 1, 0.5]])
        _, axis_x, axis_y = floor_basis(estimate.normal)
        cells, near, _ = footprint_cells(estimate, points, 0.1, np.zeros(3), axis_x, axis_y, 0.08)
        self.assertEqual(near.tolist(), [True, True, False])
        self.assertEqual(len(cells), 2)

    def test_supplied_pinhole_metadata_rejects_nonfinite_intrinsics(self):
        import json

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "transformations_colmap.json"
            data = {"w": 2, "h": 2, "fl_x": 1, "fl_y": 1, "cx": 0, "cy": 0,
                    "frames": [{"file_path": "./images/frame_1.jpg", "transform_matrix": np.eye(4).tolist()}]}
            path.write_text(json.dumps(data))
            _, poses = supplied_metadata(path.parent)
            self.assertIn("frame_1", poses)
            data["fl_x"] = float("nan")
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "finite"):
                supplied_metadata(path.parent)

    def test_bad_depth_input_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "frame.jpg"
            cv2.imwrite(str(image_path), np.zeros((2, 2, 3), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "Reference depth must be uint16"):
                load_depth_map(root / "missing.png", "reference_depth", (2, 2))

    def test_wp2_mvsa_depth_uses_declared_units(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "frame_1.npy"
            np.save(path, np.array([[1.0, 0.0], [2.0, np.nan]], dtype=np.float32))
            sfm_depth = load_depth_map(path, "wp2_mvsa", (2, 2), sfm_scale=3.0, mvsa_units="sfm")
            meter_depth = load_depth_map(path, "wp2_mvsa", (2, 2), sfm_scale=3.0, mvsa_units="meters")

        np.testing.assert_allclose(sfm_depth[0, 0], 3.0)
        np.testing.assert_allclose(meter_depth[0, 0], 1.0)
        self.assertFalse(np.isfinite(sfm_depth[1, 1]))


if __name__ == "__main__":
    unittest.main()
