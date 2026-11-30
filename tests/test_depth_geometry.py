from types import SimpleNamespace

import numpy as np
import pytest

from src.depth.geometry import choose_sources, model_camera, observed_points


class Camera:
    """Minimal geometric camera fixture, not a model inference substitute."""

    def __init__(self, centre=(0, 0, 0), width=100, height=100):
        self.width, self.height = width, height
        self.centre = np.asarray(centre, float)
        self.camera_to_world = np.eye(4)
        self.camera_to_world[:3, 3] = centre
        self.world_to_camera = np.linalg.inv(self.camera_to_world)
        self.intrinsics = np.array([[100.0, 0, 50], [0, 100, 50], [0, 0, 1]])

    def resized(self, width, height):
        result = Camera(self.centre, width, height)
        result.intrinsics = self.intrinsics.copy()
        result.intrinsics[0] *= width / self.width
        result.intrinsics[1] *= height / self.height
        return result


def test_projection_is_camera_z_not_range_and_uses_world_pose():
    camera = Camera((1, 0, 0))
    pixels, depth = observed_points(
        camera, np.array([[1.2, 0.2, 2], [1, 0, -1], [9, 0, 1]]), (50, 50)
    )
    assert pixels.tolist() == [[30, 30]]
    assert depth.tolist() == [2]


def test_mvsa_pose_scale_and_pixel_convention_do_not_mutate_camera():
    camera = Camera((1, 2, 3))
    k, pose = model_camera(camera, 0.25)
    np.testing.assert_allclose(pose[:3, 3], [0.25, 0.5, 0.75])
    assert k[0, 2] == 50.5
    assert camera.intrinsics[0, 2] == 50
    np.testing.assert_equal(camera.camera_to_world[:3, 3], [1, 2, 3])
    with pytest.raises(ValueError):
        model_camera(camera, np.nan)


def test_sources_use_tracks_and_reject_colocated_camera():
    cameras = [Camera(), Camera((0.2, 0, 0)), Camera((-0.3, 0, 0)), Camera()]
    points = np.array([[0, 0, 3], [0.1, 0, 3], [0, 0.1, 3]])
    solution = SimpleNamespace(
        cameras=cameras, points=points, point_views=[np.array([0, 1, 2, 3])] * 3
    )
    plan = choose_sources(solution, count=2)
    assert plan[0] == [1, 2]
    assert 0 not in plan[0] and 3 not in plan[0]
    # Global SfM gauge changes cannot change selected views.
    scaled = SimpleNamespace(
        cameras=[Camera(c.centre * 10) for c in cameras],
        points=points * 10,
        point_views=solution.point_views,
    )
    assert choose_sources(scaled, count=2) == plan
