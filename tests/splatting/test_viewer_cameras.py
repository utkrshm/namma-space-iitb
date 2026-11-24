"""Camera file compatibility for the local Gaussian viewer."""

import json

import pytest

from src.splatting.viewer import load_viewer_cameras


def test_spacegen_camera_list_preserves_pose_and_name(tmp_path):
    path = tmp_path / "cameras.json"
    path.write_text(
        json.dumps(
            {
                "camera_convention": "opencv_world_to_camera",
                "cameras": [
                    {
                        "name": "00123.jpg",
                        "width": 640,
                        "height": 480,
                        "intrinsics": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
                        "world_to_camera": [[1, 0, 0, 2], [0, 1, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]],
                    }
                ],
            }
        )
    )

    camera = load_viewer_cameras(path)[0]

    assert camera.frame_id == "00123.jpg"
    assert camera.camera_to_world[:3, 3].tolist() == [-2, -3, -4]
    assert camera.intrinsics[0, 2] == 320


def test_spacegen_camera_convention_is_required(tmp_path):
    path = tmp_path / "cameras.json"
    path.write_text(json.dumps({"camera_convention": "camera_to_world", "cameras": []}))

    with pytest.raises(ValueError, match="OpenCV world-to-camera"):
        load_viewer_cameras(path)
