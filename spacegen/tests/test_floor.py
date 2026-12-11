"""CPU tests of the floor (`spacegen.floor`), the scale estimate (`spacegen.scale`) and their
use in `spacegen.scene_frame`, on synthetic rooms built for each hazard. Metres in the
scene builders; the estimates are compared in an arbitrary SfM gauge."""

import json
import math

import numpy as np

from spacegen.contracts import Camera, look_at
from spacegen.floor import dense_points, estimate_floor
from spacegen.scale import ScaleVote, estimate_scale, metric_depth_vote
from spacegen.scene_frame import FRAME_VERSION, SceneFrame, estimate_frame, run_frame
from spacegen.sfm import Solution

EYE = 1.5  # metres: camera height above the floor it stands on
CEILING = 2.7
ROOM = (6.0, 5.0)


def _camera(name, eye, target, portrait=False):
    width, height = (240, 320) if portrait else (320, 240)
    k = np.array([[260.0, 0, (width - 1) / 2], [0, 260.0, (height - 1) / 2], [0, 0, 1]])
    return Camera(name, width, height, k, look_at(np.asarray(eye), np.asarray(target)))


def _walk(rng, count, region, ground=0.0, pitch=(-0.6, -0.2), portrait=False):
    """Cameras ``EYE`` above ``ground`` at random plan positions in ``region``
    ((x0, x1), (y0, y1)), looking in random directions, pitched down by ``pitch`` (the
    vertical component of the unit-ish look direction)."""
    cameras = []
    for number in range(count):
        x, y = rng.uniform(*region[0]), rng.uniform(*region[1])
        eye = np.array([x, y, ground + EYE + rng.normal(0, 0.03)])
        angle = rng.uniform(0, 2 * math.pi)
        target = eye + np.array([math.cos(angle), math.sin(angle), rng.uniform(*pitch)])
        cameras.append(_camera(f"{number}", eye, target, portrait))
    return cameras


def _box_points(rng, count, low, high):
    return rng.uniform(low, high, (count, 3))


def _room_points(rng, floor_count=3000, ceiling_count=1500, hole=None, floor_z=0.0):
    """Floor (minus ``hole``, a plan box hidden under furniture), walls, ceiling and some
    clutter, in metres."""
    floor = np.c_[
        rng.uniform(0, ROOM[0], (floor_count * 2, 1)), rng.uniform(0, ROOM[1], floor_count * 2)
    ]
    if hole is not None:
        (x0, x1), (y0, y1) = hole
        inside = (floor[:, 0] > x0) & (floor[:, 0] < x1) & (floor[:, 1] > y0) & (floor[:, 1] < y1)
        floor = floor[~inside]
    floor = np.c_[floor[:floor_count], rng.normal(floor_z, 0.004, min(floor_count, len(floor)))]
    walls = []
    for _ in range(4000):
        side = rng.integers(4)
        t, z = rng.uniform(0, 1), rng.uniform(0, CEILING)
        corner = [
            (t * ROOM[0], 0),
            (t * ROOM[0], ROOM[1]),
            (0, t * ROOM[1]),
            (ROOM[0], t * ROOM[1]),
        ]
        walls.append([*corner[side], z])
    ceiling = np.c_[
        rng.uniform(0, ROOM[0], ceiling_count),
        rng.uniform(0, ROOM[1], ceiling_count),
        rng.normal(CEILING, 0.004, ceiling_count),
    ]
    clutter = _box_points(rng, 1500, [0, 0, 0.05], [ROOM[0], ROOM[1], CEILING - 0.05])
    return np.vstack((floor, np.array(walls), ceiling, clutter))


def _bed(rng, top=0.55, count=9000, area=((0.3, 2.3), (0.3, 1.8))):
    (x0, x1), (y0, y1) = area
    surface = np.c_[
        rng.uniform(x0, x1, count), rng.uniform(y0, y1, count), rng.normal(top, 0.01, count)
    ]
    side = np.c_[rng.uniform(x0, x1, 800), np.full(800, y1), rng.uniform(0, top, 800)]
    return np.vstack((surface, side))


def _gauge(cameras, points, angle=0.6, scale=0.37, shift=(4.0, -1.0, 2.0)):
    """The scene in an arbitrary SfM gauge; returns (camera_to_world, points, rotation)."""
    axis = np.array([1.0, 0.4, 0.2]) / np.linalg.norm([1.0, 0.4, 0.2])
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rotation = np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * skew @ skew
    moved = []
    for camera in cameras:
        to_world = camera.camera_to_world
        new = np.eye(4)
        new[:3, :3] = rotation @ to_world[:3, :3]
        new[:3, 3] = scale * rotation @ to_world[:3, 3] + np.asarray(shift)
        moved.append(camera.moved(np.linalg.inv(new)))
    return moved, scale * points @ rotation.T + np.asarray(shift), rotation


def _check(estimate, rotation, scale, ground=0.0, height=EYE, max_deg=1.0):
    """The floor is the plane z = ``ground`` (metres) and up is +z."""
    up = rotation @ [0, 0, 1]
    assert estimate.found
    assert np.degrees(np.arccos(np.clip(estimate.normal @ up, -1, 1))) < max_deg
    assert abs(estimate.camera_height / scale - height) < 0.04, estimate.camera_height / scale


def _c2w(cameras):
    return np.stack([c.camera_to_world for c in cameras])


def test_a_bed_with_many_more_points_than_the_floor_is_not_the_floor():
    """Bedroom: the bedsheet has 3× the floor's points (vyas_room, room_m_block). Half
    the cameras film the bed from above, held at the usual height (room_m_block)."""
    rng = np.random.default_rng(10)
    bed_area = ((0.3, 2.3), (0.3, 1.8))
    points = np.vstack((_room_points(rng, hole=bed_area), _bed(rng, area=bed_area)))
    cameras = _walk(rng, 60, ((2.8, 5.5), (0.5, 4.5))) + _walk(
        rng, 60, bed_area, pitch=(-3.0, -1.5)
    )
    cameras, points, rotation = _gauge(cameras, points)

    estimate = estimate_floor(_c2w(cameras), points)

    _check(estimate, rotation, 0.37)
    layers = estimate.evidence["layers"]
    bed = [layer for layer in layers if layer["verdict"].startswith("furniture")]
    assert bed and bed[0]["support"] > 2 * layers[estimate.evidence["floor_layer"]]["support"]
    assert not estimate.evidence["multi_level"]


def test_b_a_glossy_floor_mirroring_the_room_below_it_is_still_the_floor():
    """Polished marble (new_home): SfM triangulates a mirrored room under the floor,
    including the ceiling, a dense horizontal plane far below the floor. Reflections are
    view-dependent: their tracks are short."""
    rng = np.random.default_rng(11)
    real = _room_points(rng, floor_count=1500, ceiling_count=4000)
    above = real[real[:, 2] > 0.05]
    mirrored = above[rng.random(len(above)) < 0.6] * [1, 1, -1]
    points = np.vstack((real, mirrored))
    tracks = np.r_[rng.integers(5, 25, len(real)), rng.integers(2, 4, len(mirrored))]
    blank = np.ones(len(points), bool)  # all but 150 real ceiling points (used below)
    blank[: len(real)] = ~((real[:, 2] > 2.6) & (rng.random(len(real)) < 0.96))
    cameras = _walk(rng, 100, ((0.8, 5.2), (0.8, 4.2)))
    cameras, points, rotation = _gauge(cameras, points, scale=2.5)

    for given in (tracks, None):  # also without track lengths: the mirror test alone
        estimate = estimate_floor(_c2w(cameras), points, given)
        _check(estimate, rotation, 2.5)
        verdicts = [layer["verdict"] for layer in estimate.evidence["layers"]]
        assert any(v.startswith("reflection: mirror image") for v in verdicts), verdicts

    # The real ceiling is blank (150 points), so the mirror test finds no partners and no
    # tracks are given: the mirrored ceiling lies under the floor's footprint, seen
    # "through" an opaque floor.
    estimate = estimate_floor(_c2w(cameras), points[blank])
    _check(estimate, rotation, 2.5)
    verdicts = [layer["verdict"] for layer in estimate.evidence["layers"]]
    assert any(v == "reflection: seen through a higher surface" for v in verdicts), verdicts


def test_c_a_sparse_floor_is_found_from_its_few_points_or_from_dense_depth():
    """Plain tiles: few SfM points on the floor, many on the bed."""
    rng = np.random.default_rng(12)
    bed_area = ((0.3, 2.3), (0.3, 1.8))
    cameras = _walk(rng, 80, ((2.8, 5.5), (0.5, 4.5)))
    for floor_count, with_dense in ((300, False), (40, True)):
        points = np.vstack(
            (_room_points(rng, floor_count=floor_count, hole=bed_area), _bed(rng, area=bed_area))
        )
        dense = None
        if with_dense:
            # Depth maps see the plain floor everywhere (noisier than SfM).
            dense = np.c_[
                rng.uniform(0, ROOM[0], 4000),
                rng.uniform(0, ROOM[1], 4000),
                rng.normal(0, 0.008, 4000),
            ]
            dense = dense[~((dense[:, 0] < 2.3) & (dense[:, 1] < 1.8))]
        moved, points, rotation = _gauge(cameras, points)
        if dense is not None:
            _, dense, _ = _gauge(cameras, dense)
        estimate = estimate_floor(_c2w(moved), points, dense=dense)
        _check(estimate, rotation, 0.37)


def test_d_two_floor_levels_pick_the_one_under_most_of_the_camera_path():
    """A raised platform 0.3 m up over half the room: people stand on it and hold the
    phone at the usual height above it."""
    rng = np.random.default_rng(13)
    lower = _room_points(rng, floor_count=2500)
    lower = lower[~((lower[:, 0] > 3.0) & (lower[:, 2] < 0.3))]
    platform = np.c_[
        rng.uniform(3.0, ROOM[0], 2500), rng.uniform(0, ROOM[1], 2500), rng.normal(0.3, 0.004, 2500)
    ]
    riser = np.c_[np.full(400, 3.0), rng.uniform(0, ROOM[1], 400), rng.uniform(0, 0.3, 400)]
    points = np.vstack((lower, platform, riser))
    for upper_share, ground in ((0.75, 0.3), (0.25, 0.0)):
        count = round(100 * upper_share)
        cameras = _walk(rng, count, ((3.2, 5.8), (0.3, 4.7)), ground=0.3) + _walk(
            rng, 100 - count, ((0.2, 2.8), (0.3, 4.7))
        )
        moved, gauged, rotation = _gauge(cameras, points)
        estimate = estimate_floor(_c2w(moved), gauged)
        expected = np.median([c.centre[2] for c in cameras]) - ground
        _check(estimate, rotation, 0.37, ground, expected)
        assert estimate.evidence["multi_level"]
        assert estimate.confidence < 1.0


def test_d_a_large_level_wins_even_when_camera_heights_drift():
    """A main floor over three quarters of the room and a sunken quarter 0.4 m down, where
    the solve drifted so cameras over the main floor are not raised (coorg's foyer): the
    larger level under most cameras is the floor, and two levels are reported."""
    rng = np.random.default_rng(19)
    lower = _room_points(rng, floor_count=1200, floor_z=-0.4)
    lower = lower[lower[:, 0] < 1.5]
    main = _room_points(rng, floor_count=4000)
    main = main[main[:, 0] >= 1.5]
    points = np.vstack((lower, main))
    # All cameras 1.5 m above the sunken floor: over the main floor they are not raised.
    cameras = _walk(rng, 75, ((1.8, 5.8), (0.3, 4.7)), ground=-0.4) + _walk(
        rng, 25, ((0.1, 1.3), (0.3, 4.7)), ground=-0.4
    )
    moved, gauged, rotation = _gauge(cameras, points)
    estimate = estimate_floor(_c2w(moved), gauged)
    _check(estimate, rotation, 0.37, height=EYE - 0.4)
    assert estimate.evidence["multi_level"]
    floor = estimate.evidence["layers"][estimate.evidence["floor_layer"]]
    assert floor["level_reason"].startswith("larger than the lower surface")


def test_e_a_pitched_portrait_phone_and_a_turn_on_the_spot():
    """Portrait frames pitched 30–60° down, and a capture turning on the spot (the old
    tolerances scaled with how far the camera walked, so they were almost zero here)."""
    rng = np.random.default_rng(14)
    points = _room_points(rng)
    for region in (((0.5, 5.5), (0.5, 4.5)), ((2.95, 3.05), (2.45, 2.55))):
        cameras = _walk(rng, 80, region, pitch=(-1.7, -0.6), portrait=True)
        moved, gauged, rotation = _gauge(cameras, points, angle=2.0, scale=11.0)
        _check(estimate_floor(_c2w(moved), gauged), rotation, 11.0)


def test_floor_does_not_depend_on_the_gauge_scale():
    rng = np.random.default_rng(15)
    bed_area = ((0.3, 2.3), (0.3, 1.8))
    points = np.vstack((_room_points(rng, hole=bed_area), _bed(rng, area=bed_area)))
    cameras = _walk(rng, 80, ((2.8, 5.5), (0.5, 4.5)))
    heights = []
    for scale in (0.01, 100.0):
        moved, gauged, _ = _gauge(cameras, points, scale=scale)
        heights.append(estimate_floor(_c2w(moved), gauged).camera_height / scale)
    assert abs(heights[0] - heights[1]) < 0.01


def test_no_floor_falls_back_to_the_cameras_up():
    """A table-top capture: nothing horizontal below the cameras."""
    rng = np.random.default_rng(16)
    points = _box_points(rng, 3000, [0, 0, 0], [1, 1, 1])
    cameras = _walk(rng, 40, ((0, 1), (0, 1)))
    estimate = estimate_floor(_c2w(cameras), points)
    assert not estimate.found and estimate.confidence == 0
    assert estimate.normal @ [0, 0, 1] > 0.8


def test_dense_points_back_project_depth_maps_onto_the_floor(tmp_path):
    """Own-MVS z-depth of the floor (z = 0) for cameras looking down; holes filled by the
    fitted monocular depth (inverse depth = a·mono + b)."""
    rng = np.random.default_rng(17)
    cameras = _walk(rng, 6, ((1, 4), (1, 3)), pitch=(-1.2, -0.8))
    paths, rows, columns = [], *np.mgrid[0:60, 0:80]
    (tmp_path / "depth" / "mvs").mkdir(parents=True)
    alignment = {}
    for index, camera in enumerate(cameras):
        small = camera.resized(80, 60)
        k, to_world = small.intrinsics, small.camera_to_world
        rays = np.stack(
            ((columns - k[0, 2]) / k[0, 0], (rows - k[1, 2]) / k[1, 1], np.ones_like(rows)), -1
        )
        world_rays = rays @ to_world[:3, :3].T
        depth = -to_world[2, 3] / world_rays[..., 2]  # z-depth along the camera axis
        depth = np.where(world_rays[..., 2] < 0, depth, 0)
        stereo = np.where(columns < 40, depth, 0)  # stereo measured the left half only
        np.save(tmp_path / "depth" / "mvs" / f"{index:05d}.npy", stereo.astype(np.float16))
        mono = np.where(depth > 0, (1 / np.maximum(depth, 1e-6) - 0.1) / 2.0, 0)
        np.save(tmp_path / "depth" / f"{index:05d}.npy", mono.astype(np.float32))
        alignment[f"{index:05d}"] = {"a": 2.0, "b": 0.1, "points": 100, "error": 0.01}
        paths.append(tmp_path / f"{index:05d}.jpg")
    (tmp_path / "depth" / "alignment.json").write_text(json.dumps(alignment))
    solution = Solution(cameras, paths, np.zeros((0, 3)), np.zeros((0, 3)), [], [{}] * len(cameras))

    cloud = dense_points(tmp_path, solution, stride=2)
    assert len(cloud) > 1000
    assert np.percentile(np.abs(cloud[:, 2]), 95) < 0.01


def test_dense_points_ignores_nonfinite_and_nonpositive_depth(tmp_path):
    (tmp_path / "depth" / "mvs").mkdir(parents=True)
    depth = np.array([[1.0, np.nan], [np.inf, -1.0]], dtype=np.float32)
    np.save(tmp_path / "depth" / "mvs" / "frame.npy", depth)
    camera = _walk(np.random.default_rng(31), 1, ((1, 2), (1, 2)))[0]
    solution = Solution(
        [camera], [tmp_path / "frame.jpg"], np.zeros((0, 3)), np.zeros((0, 3)), [], [{}]
    )

    cloud = dense_points(tmp_path, solution, stride=1)

    assert cloud.shape == (1, 3)
    assert np.isfinite(cloud).all()


def test_dense_points_returns_none_when_every_sampled_depth_is_invalid(tmp_path):
    (tmp_path / "depth" / "mvs").mkdir(parents=True)
    np.save(tmp_path / "depth" / "mvs" / "frame.npy", np.array([[np.nan, 0.0], [-1.0, np.inf]]))
    camera = _walk(np.random.default_rng(32), 1, ((1, 2), (1, 2)))[0]
    solution = Solution(
        [camera], [tmp_path / "frame.jpg"], np.zeros((0, 3)), np.zeros((0, 3)), [], [{}]
    )

    assert dense_points(tmp_path, solution, stride=1) is None


def test_scale_from_the_camera_height_prior_and_extra_votes(tmp_path):
    result = estimate_scale(3.0)
    assert math.isclose(result["metres_per_unit"], 0.5) and math.isclose(
        result["relative_error"], 0.1
    )
    assert result["low"] < 0.5 < result["high"]

    # A second, equally certain vote halves the variance; an unused one changes nothing.
    vote = ScaleVote("door", 0.55, 0.1, True)
    combined = estimate_scale(3.0, votes=[vote, ScaleVote("x", 5.0, 0.01, False)])
    assert 0.5 < combined["metres_per_unit"] < 0.55
    assert math.isclose(combined["relative_error"], 0.1 / math.sqrt(2))
    assert len(combined["votes"]) == 3

    # The ceiling check, and the configurable assumption.
    assert estimate_scale(3.0, ceiling_height_units=5.4)["checks"]["ceiling_height_m"]["ok"]
    assert not estimate_scale(3.0, 1.2, ceiling_height_units=5.4)["checks"]["ceiling_height_m"][
        "ok"
    ]

    (tmp_path / "scale.json").write_text(json.dumps({"a": {"scale": 2.0}, "b": {"scale": 2.0}}))
    metric = metric_depth_vote(tmp_path / "scale.json")
    assert math.isclose(metric.metres_per_unit, 0.5) and not metric.used
    assert metric_depth_vote(tmp_path / "missing.json") is None


def test_scene_frame_records_floor_evidence_and_reads_version_1_files(tmp_path):
    rng = np.random.default_rng(18)
    bed_area = ((0.3, 2.3), (0.3, 1.8))
    points = np.vstack((_room_points(rng, hole=bed_area), _bed(rng, area=bed_area)))
    cameras = _walk(rng, 60, ((2.8, 5.5), (0.5, 4.5)))

    frame = estimate_frame(cameras, points)
    assert frame.version == FRAME_VERSION and frame.floor_found
    assert abs(frame.camera_height - EYE) < 0.04
    assert abs(frame.metres_per_unit - 1.0) < 0.03
    assert frame.scale["checks"]["ceiling_height_m"]["ok"]
    assert 0 < frame.floor_confidence <= 1 and frame.floor_evidence["layers"]

    # A version 1 file (the old floor rule) still loads, and run_frame remakes it.
    old = frame.to_dict()
    for key in ("version", "floor_confidence", "scale", "floor_evidence"):
        del old[key]
    old["camera_height"] = 0.95  # the bed top's
    (tmp_path / "scene_frame.json").write_text(json.dumps(old))
    loaded = SceneFrame.load(tmp_path / "scene_frame.json")
    assert loaded.version == 1 and loaded.floor_confidence is None
    assert math.isclose(loaded.metres_per_unit, 1.5 / 0.95)
    remade = run_frame(tmp_path, cameras, points)
    assert remade.version == FRAME_VERSION and abs(remade.camera_height - EYE) < 0.04
    assert SceneFrame.load(tmp_path / "scene_frame.json").version == FRAME_VERSION
