import json

import numpy as np
import pycolmap as pc
import pytest

from spacegen.sfm.temporal_support import Limits, View, analyze_clip, excursions, filter_model


def _sequence():
    views = []
    for i, x in enumerate([0, 1, 50, 51, 4, 5]):
        ids = set(range(100, 180) if i in (2, 3) else range(80))
        views.append(View(i, i, str(i), 10 * i, i, i / 4, np.array([x, 0, 0]), np.eye(3), ids, ids))
    return views


def test_supported_bypass_removes_only_interior():
    views = _sequence()
    limits = Limits()
    (event,) = excursions(views, analyze_clip(views, limits), limits)
    assert [r["source_id"] for r in event["removed"]] == [20, 30]
    assert event["bridge"]["reliable_shared"] == 80


@pytest.mark.parametrize("case", ["slow", "missing", "unsupported", "implausible", "no_jump"])
def test_do_not_delete_ambiguous_views(case):
    views = _sequence()
    limits = Limits()
    if case == "slow":
        limits = Limits(max_bridge_s=0.6)
    elif case == "missing":
        for view in views[3:]:
            view.position += 1
    elif case == "unsupported":
        views[4].reliable = set(range(10))
    elif case == "implausible":
        for view in views[4:]:
            view.center[0] += 100
    else:
        for i, view in enumerate(views):
            view.center[0] = i
    assert not excursions(views, analyze_clip(views, limits), limits)


def test_binary_round_trip_preserves_break_and_source_ids(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    model = pc.Reconstruction()
    camera = pc.Camera.create_from_model_name(1, "PINHOLE", 500, 640, 480)
    model.add_camera_with_trivial_rig(camera)
    rows = []
    for i, x in enumerate([0, 1, 50, 51, 4, 5, 100, 101]):
        name = f"{i}.jpg"
        rows.append({"name": name, "index": 10 * i, "timestamp_s": i / 4})
        image = pc.Image(name=f"0/{name}", keypoints=np.zeros((2, 2)), camera_id=1, image_id=i + 1)
        model.add_image_with_trivial_frame(image, pc.Rigid3d(pc.Rotation3d(), [-x, 0.0, 0.0]))

    for group in ([1, 2, 5, 6], [3, 4], [7, 8]):
        for j in range(2):
            track = pc.Track([pc.TrackElement(i, j) for i in group])
            key = model.add_point3D(np.array([0.0, 0.0, 10.0]), track)
            model.points3D[key].error = 1.0
    model.write_binary(str(source))
    frames = tmp_path / "part1" / "frames"
    frames.mkdir(parents=True)
    (frames / "frames.json").write_text(json.dumps({"frames": rows}))

    output = tmp_path / "result"
    report = filter_model(source, tmp_path, output, Limits(min_shared=1, min_bridge=2))
    clip = report["clips"]["part1"]
    assert clip["kept_source_ids"] == [0, 10, 40, 50, 60, 70]
    assert [link["to"] for link in clip["breaks"]] == [60]
    assert report["after"] == {"registered": 6, "landmarks": 4, "observations": 12}
    assert pc.Reconstruction(str(source)).num_reg_images() == 8
    saved = pc.Reconstruction(str(output / "model"))
    assert set(saved.reg_image_ids()) == {1, 2, 5, 6, 7, 8}
    assert saved.is_valid()
