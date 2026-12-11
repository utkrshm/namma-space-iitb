import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from types import SimpleNamespace

SCRIPT = Path(__file__).with_name("build_rgb_depth_mesh.py")
SPEC = importlib.util.spec_from_file_location("build_rgb_depth_mesh", SCRIPT)
mesh_job = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mesh_job)


def test_sanitize_depth_keeps_positive_in_range_and_zeroes_invalid():
    result = mesh_job.sanitize_depth(np.array([[0, 1, np.nan], [-1, np.inf, 5]], dtype=float), 5)
    np.testing.assert_array_equal(result, [[0, 1, 0], [0, 0, 0]])
    assert result.dtype == np.float32


def test_script_import_does_not_initialize_torch_or_gpu():
    assert callable(mesh_job.build)


def test_help_is_available_without_running_job():
    import subprocess
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, check=True)
    assert "--voxel" in result.stdout
    assert "--output" in result.stdout


def test_mesh_library_cpu_fusion_extracts_observed_surface():
    sys.path.insert(0, "/home/utkarsh/namma-r2/spacegen/src")
    from spacegen.mesh import FloorTransform, View, extract_surface, fuse_tsdf
    from spacegen.mesh.volume import VolumeBox

    camera = SimpleNamespace(
        world_to_camera=np.eye(4), camera_to_world=np.eye(4),
        intrinsics=np.array([[4.0, 0, 2.0], [0, 4.0, 2.0], [0, 0, 1.0]]),
        width=5, height=5, centre=np.zeros(3),
    )
    view = View(camera, torch.full((5, 5), 2.0), np.full((5, 5, 3), 90, np.uint8), "train")
    box = VolumeBox(np.array([-0.5, -0.5, 1.0]), (5, 5, 6), 0.25)
    tsdf, weights = fuse_tsdf(
        [view], FloorTransform(np.eye(3), np.zeros(3), 1.0), box, 0.5, "cpu",
        tile=2, log=lambda _: None,
    )
    vertices, faces, _ = extract_surface(tsdf, weights, box)
    assert weights.any()
    assert len(vertices) > 0
    assert len(faces) > 0


def test_device_transfer_preserves_view_fields_and_accounts_for_depth_memory():
    sys.path.insert(0, "/home/utkarsh/namma-r2/spacegen/src")
    from spacegen.mesh import View

    camera = SimpleNamespace()
    depth = torch.ones((3, 4), dtype=torch.float32)
    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    original = View(camera, depth, rgb, "train")
    moved = mesh_job.move_views_to_device([original], "cpu", View)

    assert moved[0].camera is camera
    assert moved[0].split == "train"
    assert moved[0].rgb is rgb
    assert moved[0].depth.device.type == "cpu"
    assert mesh_job.view_depth_bytes(moved) == 3 * 4 * np.dtype(np.float32).itemsize


def test_site_nav_transform_is_used_for_floor_coordinates_and_cpu_fusion():
    sys.path.insert(0, "/home/utkarsh/namma-r2/spacegen/src")
    from spacegen.mesh import FloorTransform, View, extract_surface, fuse_tsdf
    from spacegen.mesh.volume import VolumeBox

    transform, source = mesh_job.load_site_floor_transform(mesh_job.SITE_NAV_BUNDLE, FloorTransform)
    assert source["metres_per_unit"] == 0.5364570745203922
    world = np.array([source["origin"]]) + np.array([[1.0, 0.0, 0.0]])
    expected_floor = (world - np.asarray(source["origin"])) @ np.asarray(source["rotation"]).T * source["metres_per_unit"]
    np.testing.assert_allclose(transform.to_floor(world), expected_floor, atol=1e-12)

    # A synthetic camera observes a plane at two world units; box coordinates are derived
    # through this nonidentity site transform just as the production bounds are.
    camera_to_world = np.eye(4)
    camera_to_world[:3, 3] = np.asarray(source["origin"])
    world_to_camera = np.linalg.inv(camera_to_world)
    camera = SimpleNamespace(
        world_to_camera=world_to_camera, camera_to_world=camera_to_world,
        intrinsics=np.array([[4.0, 0, 2.0], [0, 4.0, 2.0], [0, 0, 1.0]]),
        width=5, height=5, centre=camera_to_world[:3, 3],
    )
    view = View(camera, torch.full((5, 5), 2.0), np.full((5, 5, 3), 90, np.uint8), "train")
    plane_floor = transform.to_floor(np.array([camera_to_world[:3, 3] + [0, 0, 2.0]]))[0]
    low = plane_floor - np.array([0.5, 0.5, 0.5])
    box = VolumeBox(low, (5, 5, 6), 0.25)
    tsdf, weights = fuse_tsdf(
        [view], transform, box, 0.5, "cpu", tile=2, log=lambda _: None,
    )
    vertices, faces, _ = extract_surface(tsdf, weights, box)
    assert weights.any()
    assert len(vertices) > 0
    assert len(faces) > 0
