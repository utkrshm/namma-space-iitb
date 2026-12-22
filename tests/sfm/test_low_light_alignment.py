import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.sfm.low_light_alignment import align_poses, merge_poses
from src.sfm.low_light_benchmark import split_names


def test_aligns_collinear_corridor_with_bad_shared_pose_and_preserves_unique_frames():
    scale, offset = 2.7, np.array([2, -4, 8])
    turn = Rotation.from_euler("xyz", [12, 23, -40], degrees=True).as_matrix()
    reference, moving = {}, {}
    for i in range(15):
        name = f"{i:03d}.png"
        center = np.array([0, 0, i])
        view = Rotation.from_euler("y", i, degrees=True).as_matrix()
        if i < 14:
            reference[name] = {
                "center": (scale * turn @ center + offset).tolist(),
                "world_from_camera": (turn @ view).tolist(),
            }
        moving[name] = {"center": center.tolist(), "world_from_camera": view.tolist()}
    moving["007.png"] = {"center": [100, 100, 100], "world_from_camera": np.eye(3).tolist()}

    fit = align_poses(reference, moving)
    assert fit["status"] == "ok"
    assert fit["shared"] == 14
    assert fit["inliers"] == 13
    assert fit["scale"] == pytest.approx(scale)
    merged = merge_poses(reference, moving, fit)
    assert len(merged) == 15
    assert merged["007.png"]["subset"] == "gpu"
    assert merged["014.png"]["subset"] == "cpu"
    np.testing.assert_allclose(merged["014.png"]["center"], scale * turn @ [0, 0, 14] + offset)
    np.testing.assert_allclose(
        merged["014.png"]["world_from_camera"],
        turn @ Rotation.from_euler("y", 14, degrees=True).as_matrix(),
    )


def test_pure_rotation_has_no_observable_scale():
    poses = {str(i): {"center": [0, 0, 0], "world_from_camera": np.eye(3)} for i in range(8)}
    fit = align_poses(poses, poses)
    assert fit["status"] == "no_baseline"
    with pytest.raises(ValueError, match="unaligned"):
        merge_poses(poses, poses, fit)


def test_split_covers_all_frames_with_exact_odd_overlap():
    names = [f"{i:03d}.png" for i in range(60)]
    gpu, cpu = split_names(names, 17, 0.65)
    assert sorted(set(gpu) | set(cpu)) == names
    assert gpu[-17:] == cpu[:17]
    assert len(set(gpu) & set(cpu)) == 17
