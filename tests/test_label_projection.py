import numpy as np

from src.labeling import project_box_to_world


def test_projects_valid_camera_z_samples_through_camera_pose():
    depth = np.array([[2.0, 2.0], [2.0, 0.0]], dtype=np.float32)
    pose = np.eye(4)
    pose[:3, 3] = [10, 20, 30]
    result = project_box_to_world([0, 0, 2, 2], depth, {"fx": 1, "fy": 1, "cx": 0, "cy": 0}, pose)
    assert result["point_count"] == 3
    assert np.allclose(result["position"], [10, 20, 32])


def test_rejects_boxes_without_enough_valid_depth():
    depth = np.array([[0, np.nan], [-1, np.inf]], dtype=np.float32)
    assert (
        project_box_to_world([0, 0, 2, 2], depth, {"fx": 1, "fy": 1, "cx": 0, "cy": 0}, np.eye(4))
        is None
    )


def test_clips_boxes_and_rejects_degenerate_geometry():
    depth = np.ones((2, 2), dtype=np.float32)
    result = project_box_to_world(
        [-5, -5, 2, 2], depth, {"fx": 1, "fy": 1, "cx": 0, "cy": 0}, np.eye(4)
    )
    assert result["point_count"] == 4
    assert (
        project_box_to_world([2, 2, 3, 3], depth, {"fx": 1, "fy": 1, "cx": 0, "cy": 0}, np.eye(4))
        is None
    )


def test_camera_z_not_range_and_rotated_world_projection():
    from scipy.spatial.transform import Rotation

    depth = np.full((5, 5), 2.0, dtype=np.float32)
    depth[0, 0] = 100.0  # reject a remote background outlier at a box edge
    c2w = np.eye(4)
    c2w[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    c2w[:3, 3] = [10.0, 20.0, 30.0]
    result = project_box_to_world(
        [0, 0, 5, 5], depth, {"fx": 2.0, "fy": 2.0, "cx": 2.0, "cy": 2.0}, c2w
    )
    np.testing.assert_allclose(result["position"], [12.0, 20.0, 30.0], atol=1e-9)
    assert result["point_count"] == 24
    assert result["depth_median"] == 2.0
    assert np.asarray(result["bounds_world"]).shape == (2, 3)


def test_resized_camera_intrinsics_preserve_projected_mesh_rays():
    from src.camera_contracts import Camera

    camera = Camera(
        "offcenter", 13, 9, np.array([[8.0, 0.0, 4.2], [0.0, 7.0, 2.7], [0.0, 0.0, 1.0]]), np.eye(4)
    )
    width, height = 8, 6
    depth = np.full((height, width), 3.0)
    resized = camera.resized(width, height)
    intrinsics = resized.intrinsics
    box = [0, 0, width, height]
    points = project_box_to_world(
        box,
        depth,
        {
            "fx": intrinsics[0, 0],
            "fy": intrinsics[1, 1],
            "cx": intrinsics[0, 2],
            "cy": intrinsics[1, 2],
        },
        np.eye(4),
    )
    yy, xx = np.mgrid[:height, :width]
    expected = np.column_stack(
        (
            (xx.ravel() - intrinsics[0, 2]) * 3 / intrinsics[0, 0],
            (yy.ravel() - intrinsics[1, 2]) * 3 / intrinsics[1, 1],
            np.full(width * height, 3.0),
        )
    )
    np.testing.assert_allclose(points["position"], np.median(expected, axis=0))
