"""CPU-only synthetic checks for New Home's offline view comparison renderer."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / "experiments/new-home-volumetric/compare_views.py"
SPEC = importlib.util.spec_from_file_location("new_home_compare_views", SCRIPT)
compare_views = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare_views)


def test_world_floor_transform_round_trip():
    angle = np.pi / 2
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    origin = np.array([1.0, 2.0, 3.0])
    scale = 2.0
    floor = np.array([[2.0, 4.0, 1.0]])
    world = compare_views.floor_to_world(floor, (rotation, origin, scale))
    np.testing.assert_allclose((world - origin) @ rotation.T * scale, floor)


def test_cpu_mesh_renderer_respects_integer_pixel_centres_and_depth():
    vertices = np.array([[-1, -1, 2], [1, -1, 2], [0, 1, 2]], dtype=float)
    faces = np.array([[0, 1, 2]])
    colours = np.tile([255, 0, 0, 255], (3, 1))
    camera = np.eye(4)
    k = np.array([[2, 0, 2], [0, 2, 2], [0, 0, 1]], dtype=float)
    rgb, depth = compare_views.rasterize_vertex_rgb(
        vertices, faces, colours, camera, k, width=5, height=5
    )
    assert rgb[2, 2].tolist() == [255, 0, 0]
    assert depth[2, 2] == pytest.approx(2.0)
    assert depth[0, 0] == 0


def test_cpu_mesh_renderer_clips_crossing_triangle_at_gsplat_near_plane():
    vertices = np.array([[-0.02, -0.02, 0.005], [0.04, -0.05, 0.1], [0, 0.05, 0.1]])
    faces = np.array([[0, 1, 2]])
    colours = np.tile([40, 180, 220, 255], (3, 1))
    intrinsics = np.array([[40, 0, 15.5], [0, 40, 15.5], [0, 0, 1]])
    rgb, depth = compare_views.rasterize_vertex_rgb(
        vertices, faces, colours, np.eye(4), intrinsics, 32, 32, near=0.01
    )
    covered = depth > 0
    assert covered.any()
    assert depth[covered].min() >= 0.01
    assert rgb[covered].any()


def test_camera_pose_is_valid_opencv_extrinsic():
    record = compare_views.camera_from_pose(
        "synthetic",
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        8,
        6,
        np.array([[4.0, 0, 3.5], [0, 4.0, 2.5], [0, 0, 1]]),
    )
    rotation = np.asarray(record["world_to_camera"])[:3, :3]
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-8)


def test_novel_search_returns_five_distinct_perturbed_poses():
    class Camera:
        def __init__(self, name, width, height, intrinsics, world_to_camera):
            self.name = name
            self.width = width
            self.height = height
            self.intrinsics = intrinsics
            self.world_to_camera = world_to_camera
            self.camera_to_world = np.linalg.inv(world_to_camera)
            self.centre = self.camera_to_world[:3, 3]

    cameras = []
    for index, x in enumerate((-1.0, 0.0, 1.0)):
        pose = np.eye(4)
        pose[0, 3] = x
        cameras.append(Camera(f"capture{index}", 8, 6, np.eye(3), np.linalg.inv(pose)))
    mesh_vertices = np.array([[-3, -3, 0], [3, -3, 0], [3, 3, 3], [-3, 3, 3]])
    k = np.array([[4, 0, 3.5], [0, 4, 2.5], [0, 0, 1]])
    novel, unsolved = compare_views.make_novel_records(
        cameras,
        (np.eye(3), np.zeros(3), 1.0),
        mesh_vertices,
        np.array([[0, 1, 2], [0, 2, 3]]),
        k,
        8,
        6,
        Camera,
        count=5,
    )
    assert len(novel) == 5
    assert unsolved["unsolved"] == 0
    capture_centres = np.stack([camera.centre for camera in cameras])
    for camera, provenance in novel:
        assert np.linalg.norm(camera.centre - capture_centres, axis=1).min() >= 0.20
        assert provenance["source_rgb_available"] is False


def test_novel_search_reports_unsolved_positions_without_raising():
    class Camera:
        def __init__(self, name, width, height, intrinsics, world_to_camera):
            self.name = name
            self.width = width
            self.height = height
            self.intrinsics = intrinsics
            self.world_to_camera = world_to_camera
            self.camera_to_world = np.linalg.inv(world_to_camera)
            self.centre = self.camera_to_world[:3, 3]

    pose = np.eye(4)
    camera = Camera("capture", 8, 6, np.eye(3), np.linalg.inv(pose))
    # Dense synthetic surface makes every tested perturbation fail the vertex-clearance guard.
    axis = np.arange(-1.2, 1.21, 0.05)
    dense_surface = np.array(np.meshgrid(axis, axis, axis, indexing="ij")).reshape(3, -1).T
    degenerate_faces = np.repeat(np.arange(len(dense_surface))[:, None], 3, axis=1)
    novel, report = compare_views.make_novel_records(
        [camera],
        (np.eye(3), np.zeros(3), 1.0),
        dense_surface,
        degenerate_faces,
        np.eye(3),
        8,
        6,
        Camera,
        count=5,
    )
    assert novel == []
    assert report["unsolved"] == 5
    assert report["rejected_candidates"]["triangle_surface_collision"] > 0


def test_large_wall_triangle_blocks_camera_at_interior_point():
    wall = np.array([[-5.0, 0.0, -5.0], [5.0, 0.0, -5.0], [0.0, 0.0, 5.0]])
    surface_index = compare_views.build_triangle_surface_index(wall, np.array([[0, 1, 2]]))
    assert compare_views.nearby_triangle_surface_distance(
        np.array([0.0, 0.0, 0.0]), surface_index
    ) == pytest.approx(0.0)


def test_novel_base_search_includes_skipped_captures_deterministically():
    order = compare_views.novel_base_order(camera_count=6, requested=5)
    assert order == [0, 1, 2, 4, 5, 3]


def test_novel_search_reaches_an_initially_skipped_capture():
    class Camera:
        def __init__(self, name, width, height, intrinsics, world_to_camera):
            self.name = name
            self.width = width
            self.height = height
            self.intrinsics = intrinsics
            self.world_to_camera = world_to_camera
            self.camera_to_world = np.linalg.inv(world_to_camera)
            self.centre = self.camera_to_world[:3, 3]

    cameras = []
    for index in range(6):
        pose = np.eye(4)
        pose[0, 3] = index * 10.0
        cameras.append(Camera(f"cam{index}", 8, 6, np.eye(3), np.linalg.inv(pose)))

    directions = (
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (1, 1, 0),
        (-1, 1, 0),
        (1, -1, 0),
        (-1, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    )
    blocked_points = []
    for base_index in compare_views.novel_base_order(6, 5)[:-1]:
        centre = cameras[base_index].centre
        for radius in (0.25, 0.40, 0.60, 0.85, 1.10):
            for dx, dy, dz in directions:
                delta = np.array([dx + dz * 0, 0.0, dy + dz], dtype=float)
                if np.linalg.norm(delta) > 1e-8:
                    blocked_points.append(centre + delta / np.linalg.norm(delta) * radius)
    vertices, faces = [], []
    for point in blocked_points:
        base = len(vertices)
        vertices.extend((point + [-0.02, 0, 0], point + [0.02, 0, 0], point + [0, 0.02, 0]))
        faces.append([base, base + 1, base + 2])

    novel, report = compare_views.make_novel_records(
        cameras,
        (np.eye(3), np.zeros(3), 1.0),
        np.asarray(vertices),
        np.asarray(faces),
        np.eye(3),
        8,
        6,
        Camera,
        count=5,
    )
    assert len(novel) == 5
    assert report["capture_bases_considered"][-1] == 3
    assert {provenance["base_capture"] for _, provenance in novel} == {"cam3"}


def test_exterior_camera_uses_transformed_floor_up():
    angle = np.deg2rad(35)
    rotation = np.array(
        [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    )
    transform = (rotation, np.zeros(3), 1.0)
    floor_up = compare_views.floor_world_axes(transform)[2]

    def look_at(eye, target, up):
        forward = target - eye
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, up)
        right = right / np.linalg.norm(right)
        down = np.cross(forward, right)
        camera_to_world = np.eye(4)
        camera_to_world[:3, :3] = np.column_stack((right, down, forward))
        camera_to_world[:3, 3] = eye
        return np.linalg.inv(camera_to_world)

    w2c = compare_views.exterior_world_to_camera(
        np.array([4.0, -3.0, 5.0]), np.zeros(3), transform, look_at
    )
    camera_up_world = np.linalg.inv(w2c)[:3, 1] * -1
    assert float(camera_up_world @ floor_up) > 0.5


def test_exterior_eye_is_outside_both_mesh_and_splat_bounds():
    mesh_bounds = (np.array([-1.0, -2.0, 0.0]), np.array([1.0, 2.0, 2.5]))
    splat_bounds = (np.array([-1.5, -1.0, -0.2]), np.array([2.0, 1.5, 2.8]))
    eye = compare_views.exterior_position_outside_bounds(mesh_bounds, splat_bounds)
    assert np.any((eye < mesh_bounds[0]) | (eye > mesh_bounds[1]))
    assert np.any((eye < splat_bounds[0]) | (eye > splat_bounds[1]))


def test_invalid_mesh_transform_rejected():
    with pytest.raises(ValueError):
        compare_views.floor_transform(
            {
                "world_to_floor": {
                    "rotation": np.eye(3).tolist(),
                    "origin": [0, 0, 0],
                    "metres_per_unit": 0,
                }
            }
        )
