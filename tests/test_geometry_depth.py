import json

import numpy as np
from PIL import Image

from src.camera_contracts import Camera
from src.geometry import fuse_rgbd, selected_depth


def test_geometry_selected_depth_retains_camera_z_units_and_filters_confidence(tmp_path):
    selected = tmp_path / "selected"
    selected.mkdir()
    depth = np.array([[0.2, 12.0], [np.inf, 3.0]], dtype=np.float32)
    confidence = np.array([[1.0, 0.0], [1.0, 0.25]], dtype=np.float32)
    np.savez(selected / "view.npz", depth=depth, confidence=confidence)

    result = selected_depth(tmp_path, tmp_path / "view.png")

    assert result is not None
    values, weights = result
    assert values[0, 0] == np.float32(0.2)
    assert values[0, 1] == 0.0  # zero confidence is not a usable observation
    assert values[1, 0] == 0
    assert values[1, 1] == 3.0
    assert weights[0, 1] == 0
    assert weights[1, 1] == 0.25


def test_geometry_selected_depth_rejects_mismatched_confidence(tmp_path):
    selected = tmp_path / "selected"
    selected.mkdir()
    np.savez(
        selected / "bad.npz",
        depth=np.ones((2, 3), np.float32),
        confidence=np.ones((3, 2), np.float32),
    )

    try:
        selected_depth(tmp_path, tmp_path / "bad.jpg")
    except ValueError as error:
        assert "matching 2D arrays" in str(error)
    else:
        raise AssertionError("mismatched depth and confidence must fail")


def test_quadric_decimation_caps_real_mesh_without_changing_world_frame(tmp_path, monkeypatch):
    o3d = __import__("open3d")
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=2.0, resolution=48)
    center = np.array([3.0, -2.0, 5.0])
    mesh.translate(center)
    mesh.paint_uniform_color([0.25, 0.5, 0.75])
    original_colors = np.asarray(mesh.vertex_colors).copy()
    raw_triangles = len(mesh.triangles)

    # Substitute only TSDF extraction: decimation and both mesh writers are real.
    class Volume:
        def integrate(self, *_args):
            pass

        def extract_triangle_mesh(self):
            return mesh

    monkeypatch.setattr(o3d.pipelines.integration, "ScalableTSDFVolume", lambda **_kwargs: Volume())
    selected = tmp_path / "depth" / "selected"
    selected.mkdir(parents=True)
    np.savez(selected / "view.npz", depth=np.ones((8, 8), np.float32))
    image = tmp_path / "view.png"
    Image.new("RGB", (8, 8), (64, 128, 192)).save(image)
    camera = Camera("view.png", 8, 8, np.array([[8, 0, 4], [0, 8, 4], [0, 0, 1]]), np.eye(4))
    output = tmp_path / "geometry"
    fuse_rgbd([camera], [image], tmp_path / "depth", output, {"max_triangles": 400})
    result = o3d.io.read_triangle_mesh(str(output / "mesh.ply"))

    assert raw_triangles > 400
    assert 0 < len(result.triangles) <= 400
    # Decimation changes vertex density, so vertex averages are not geometric centers.
    # A translated sphere checks that world coordinates and scale survive the export.
    vertices = np.asarray(result.vertices)
    np.testing.assert_allclose((vertices.min(axis=0) + vertices.max(axis=0)) / 2, center, atol=0.05)
    np.testing.assert_allclose(np.linalg.norm(vertices - center, axis=1), 2.0, atol=0.08)
    np.testing.assert_allclose(
        np.asarray(result.vertex_colors).mean(axis=0), original_colors.mean(axis=0), atol=1 / 255
    )
    assert (output / "mesh.glb").stat().st_size > 100
    report = json.loads((output / "manifest.json").read_text())
    assert report["raw_triangles"] == raw_triangles
    assert report["triangles"] == len(result.triangles)
    assert report["triangle_budget"] == 400
    assert report["decimation_method"] == "open3d_quadric_decimation"
    assert report["integrated_views"] == 1
    assert report["input"] == "original RGB + depth/selected/*.npz"
    assert report["depth_units"] == "SfM camera-Z units"
