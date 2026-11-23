"""Openings in walls (`spacegen.reflectors`): mirror, glass, doorway or unknown, decided
from the capture's own geometry. One test per failure seen on real captures."""

import numpy as np

from spacegen.contracts import Camera, look_at
from spacegen.reflectors import (
    MIRROR_MATCH,
    Evidence,
    Symmetry,
    _merge,
    _surrounds,
    decide,
    layer_planes,
    majority_label,
    mirror_symmetry,
    read_reflectors,
    seen_through,
    walk_through,
)
from spacegen.sfm import Solution

H = 1.4  # camera height (world units)
# A wall y = 0 facing the room at y < 0 (n · x + d = −y); an opening x ∈ [−0.6, 0.6],
# z ∈ [0, 2.1] in it (u = x, v = z).
PLANE = [0.0, -1.0, 0.0, 0.0]
AXES = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
BOUNDS = [-0.6, 0.6, 0.0, 2.1]
# Cues of a clear mirror image (see `decide`).
MIRROR_CUES = {
    "label": "mirror",
    "symmetry": 0.9,
    "loose": 0.9,
    "behind_points": 1000,
    "bottom_below_cameras": 1.0,
}


def room(rng, count=4000) -> np.ndarray:
    """Points in front of the wall: floor, ceiling, a side wall and some boxes."""
    floor = np.c_[rng.uniform(-1.5, 1.5, count), rng.uniform(-3, 0, count), np.zeros(count)]
    ceiling = np.c_[rng.uniform(-1.5, 1.5, count), rng.uniform(-3, 0, count), np.full(count, 2.6)]
    side = np.c_[np.full(count, -1.5), rng.uniform(-3, 0, count), rng.uniform(0, 2.6, count)]
    boxes = rng.uniform([-1, -2.5, 0], [1, -0.5, 0.8], (count // 2, 3))
    return np.concatenate([floor, ceiling, side, boxes])


def test_a_doorway_into_a_corridor_shows_no_mirror_image():
    """Floor, ceiling and side wall continue through a doorway, so their points reflect
    onto real points in front, as through a mirror. The old diagonal control scored this
    0.49 (an opaque mirror); the control along the normal keeps that invariance."""
    rng = np.random.default_rng(3)
    points = room(rng)
    seen = points[rng.choice(len(points), 400, replace=False)]
    mirror = seen * [1, -1, 1] + rng.normal(0, 0.01, seen.shape)

    count = 400
    corridor = np.concatenate(
        [
            np.c_[rng.uniform(-1.5, 1.5, count), rng.uniform(0.1, 4, count), np.zeros(count)],
            np.c_[rng.uniform(-1.5, 1.5, count), rng.uniform(0.1, 4, count), np.full(count, 2.6)],
            np.c_[np.full(count, -1.5), rng.uniform(0.1, 4, count), rng.uniform(0, 2.6, count)],
            np.c_[rng.uniform(-1.5, 1.5, count), np.full(count, 4.0), rng.uniform(0, 2.6, count)],
        ]
    )
    doorway = corridor[rng.choice(len(corridor), 400, replace=False)]

    mirror_score = mirror_symmetry(mirror, PLANE, points, H)["score"]
    doorway_score = mirror_symmetry(doorway, PLANE, points, H)["score"]
    assert mirror_score > 2 * MIRROR_MATCH, mirror_score
    assert doorway_score < 0.1, doorway_score


def test_a_window_does_not_match_its_own_surface():
    """A plane fitted slightly off a window cuts through the thick slab of depth points on
    the glass and its wall: points just behind it reflect onto the slab just in front.
    Only points well behind the plane count, so the check abstains."""
    rng = np.random.default_rng(4)
    points = room(rng)
    # The window's depth: a noisy slab around y = 0 (σ 5 cm), as its own monocular depth
    # gives it; the plane is fitted 5 cm into the room.
    slab = np.c_[
        rng.uniform(-0.6, 0.6, 3000), rng.normal(0.0, 0.05, 3000), rng.uniform(0.9, 2, 3000)
    ]
    wrong = [0.0, -1.0, 0.0, -0.05]
    behind = slab[slab[:, 1] > 0.0]
    front = np.concatenate([points, slab])
    assert mirror_symmetry(behind, wrong, front, H) is None


def test_cameras_walking_through_an_opening_make_it_a_doorway():
    """A capture that walks through the opening: a doorway, whatever the symmetry says.
    A walk across the plane's line beyond the opening (another room) does not count."""
    through = np.c_[np.zeros(20), np.linspace(-2, 2, 20), np.full(20, 1.4)]
    beside = np.c_[np.full(20, 4.0), np.linspace(-2, 2, 20), np.full(20, 1.4)]
    assert walk_through(through, PLANE, AXES, BOUNDS, H) == 1
    assert walk_through(beside, PLANE, AXES, BOUNDS, H) == 0

    kind, _ = decide({**MIRROR_CUES, "walk_through": 1})
    assert kind == "doorway"
    kind, _ = decide(dict(MIRROR_CUES))
    assert kind == "mirror"


def camera(eye, target, name) -> Camera:
    k = np.array([[100.0, 0, 79.5], [0, 100.0, 59.5], [0, 0, 1]])
    return Camera(name, 160, 120, k, look_at(np.asarray(eye, float), np.asarray(target, float)))


def test_points_also_seen_from_the_far_side_make_a_doorway():
    """Points behind the opening that front cameras see through it and cameras in the
    next room see directly are a real room: a doorway. Through a mirror, no camera on
    the far side observes them (a mirror image is only seen through the mirror)."""
    rng = np.random.default_rng(5)
    front = [camera((x, -2.5, 1.4), (0, 2, 1.2), f"f{i}") for i, x in enumerate((-0.4, 0, 0.4))]
    far = [camera((x, 3.5, 1.4), (0, 1, 1.2), f"b{i}") for i, x in enumerate((-0.3, 0.3))]
    behind = np.c_[rng.uniform(-0.3, 0.3, 60), rng.uniform(1.5, 2.5, 60), rng.uniform(0.5, 1.8, 60)]

    def solution(views) -> Solution:
        cameras = front + far
        frames = [{"index": i, "timestamp_s": float(i)} for i in range(len(cameras))]
        return Solution(cameras, [], behind, np.zeros_like(behind), views, frames)

    seen_by_all = [np.arange(5)] * len(behind)
    found, far_seen = seen_through(
        Evidence(solution(seen_by_all), len(behind), [0, 0, 1], H), PLANE, AXES, BOUNDS
    )
    assert len(found) == len(behind) and far_seen.all()
    front_only = [np.arange(3)] * len(behind)
    found, far_seen = seen_through(
        Evidence(solution(front_only), len(behind), [0, 0, 1], H), PLANE, AXES, BOUNDS
    )
    assert len(found) == len(behind) and not far_seen.any()

    cues = {**MIRROR_CUES, "far_seen": 60, "far_share": 1.0}
    assert decide(cues)[0] == "doorway"


def test_no_mirror_image_is_glass_only_above_the_floor():
    """Without a mirror image, an opening with a sill is glass (solid for navigation); one
    reaching the floor could be an open doorway, so the rules abstain."""
    window = {"symmetry": 0.0, "walk_through": 0, "far_seen": 0, "bottom_below_cameras": 0.4}
    door = {"symmetry": 0.0, "walk_through": 0, "far_seen": 0, "bottom_below_cameras": 1.0}
    assert decide(window)[0] == "glass"
    assert decide(door)[0] == "unknown"
    assert decide({"symmetry": None, "bottom_below_cameras": 0.4})[0] == "unknown"


def test_the_majority_label_is_the_same_on_every_run():
    """A 2–2 tie went to whichever label Python's per-process string hash put first."""
    assert majority_label(["windowpane", "mirror", "mirror", "windowpane"]) == "mirror"
    assert majority_label(["windowpane", "glass"]) == "glass"
    assert majority_label(["windowpane", "windowpane", "mirror"]) == "windowpane"


def planes(kinds, frames) -> dict:
    count = len(kinds)
    return {
        "version": 4,
        "planes": [PLANE] * count,
        "tau": 0.03,
        "kinds": kinds,
        "axes": [AXES] * count,
        "bounds": [BOUNDS] * count,
        "opaque": [k in ("floor", "mirror") for k in kinds],
        "frames": frames,
        "stems": {str(i): [f"{i:05d}"] for i in range(count)},
    }


def test_the_reflection_layer_keeps_every_mirror_and_no_doorway():
    """The plane cap (each plane costs a render pass) dropped a mirror seen in few frames;
    now it applies after the decision, and doorways reflect nothing."""
    kinds = ["floor", "glass", "glass", "doorway", "unknown", "glass", "mirror"]
    layer = layer_planes(planes(kinds, [100, 30, 20, 50, 10, 9, 3]), limit=4)
    assert layer["kinds"] == ["floor", "glass", "glass", "unknown", "mirror"]
    assert layer["stems"]["4"] == ["00006"]
    assert layer_planes(planes(["doorway"], [5])) is None


def test_old_reflector_files_still_read():
    """Before version 4, ``kinds`` were the segmenter's labels; only an opaque mirror was
    a confirmed one."""
    old = planes(["floor", "mirror", "mirror", "windowpane"], [9, 5, 5, 5])
    old.pop("version")
    old["opaque"] = [True, True, False, False]
    value = read_reflectors(old)
    assert value["kinds"] == ["floor", "mirror", "unknown", "unknown"]
    assert value["labels"] == [None, "mirror", "mirror", "windowpane"]


def corridor(rng, count=400) -> np.ndarray:
    """A corridor behind the doorway continuing the room's floor, ceiling and side wall,
    with a back wall 4 m behind it."""
    return np.concatenate(
        [
            np.c_[rng.uniform(-1.5, 1.5, count), rng.uniform(0.1, 4, count), np.zeros(count)],
            np.c_[rng.uniform(-1.5, 1.5, count), rng.uniform(0.1, 4, count), np.full(count, 2.6)],
            np.c_[np.full(count, -1.5), rng.uniform(0.1, 4, count), rng.uniform(0, 2.6, count)],
            np.c_[rng.uniform(-1.5, 1.5, count), np.full(count, 4.0), rng.uniform(0, 2.6, count)],
        ]
    )


def test_the_plane_search_finds_a_mirror_whose_wall_plane_is_off():
    """The vyas wardrobe mirror scored 0.07 on its fitted plane and stayed a hole: a few
    degrees of plane error move reflected points far more than the match distance. The
    search over yaw and offset recovers the mirror and its plane; a doorway into a
    corridor stays below the mirror threshold at every plane tried."""
    rng = np.random.default_rng(7)
    points = room(rng)
    seen = points[rng.choice(len(points), 1500, replace=False)]
    mirror = seen * [1, -1, 1] + rng.normal(0, 0.01, seen.shape)
    symmetry = Symmetry(points, H)
    up = [0.0, 0.0, 1.0]

    # The fitted plane: 6° and 8 cm off the true wall y = 0.
    angle = np.radians(6.0)
    off = [np.sin(angle), -np.cos(angle), 0.0, -0.08]
    assert symmetry.score(mirror, off)["score"] < 0.1
    found = symmetry.search(mirror, off, AXES, BOUNDS, up)
    assert found["score"] > 2 * MIRROR_MATCH and found["stable"] > 2 * MIRROR_MATCH
    normal = np.asarray(found["plane"][:3])
    assert np.degrees(np.arccos(abs(normal @ [0, -1, 0]))) < 2.5
    assert abs(found["plane"][3]) < 0.05

    doorway = symmetry.search(corridor(rng), PLANE, AXES, BOUNDS, up)
    assert doorway["score"] < MIRROR_MATCH, doorway["score"]


def test_a_mirror_and_archways_on_one_wall_stay_apart():
    """new_home: a mirror and two archways along one wall line merged into one rectangle
    (single linkage with a growing spread). Openings separated by wall stay apart; the
    regions of one opening from several frames still merge."""
    rng = np.random.default_rng(8)

    def region(stem, u_low, u_high, kind):
        points = np.c_[rng.uniform(u_low, u_high, 200), np.zeros(200), rng.uniform(0.2, 2.0, 200)]
        normal = np.array([0.0, -1.0, 0.0])
        return {"normal": normal, "points": points, "kind": kind, "stem": stem, "index": 0}

    candidates = [region(f"{i:05d}", -0.5, 0.5, "mirror") for i in range(3)]
    candidates += [region(f"{i:05d}", 1.4, 2.4, "windowpane") for i in range(3, 6)]
    candidates += [region(f"{i:05d}", 3.3, 4.3, "windowpane") for i in range(6, 9)]
    merged = _merge(candidates, np.array([0.0, 0.0, 1.0]), H)
    assert len(merged) == 3
    assert sorted(m["frames"] for m in merged) == [3, 3, 3]
    assert {m["kind"] for m in merged} == {"mirror", "windowpane"}


def test_a_region_cut_by_the_image_border_gets_no_ring_plane():
    """A window cut by the image border has wall on one side only; its ring plane came
    out 39–57° off the wall."""
    import cv2

    def ring_of(region):
        grown = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=3)
        return grown.astype(bool) & ~region

    inside = np.zeros((120, 80), bool)
    inside[30:70, 20:50] = True
    cut = np.zeros((120, 80), bool)
    cut[30:70, 55:80] = True
    assert _surrounds(ring_of(inside), inside)
    assert not _surrounds(ring_of(cut), cut)


def test_glass_needs_a_mirror_image_at_its_own_plane_to_be_a_mirror():
    """Floor-to-ceiling glass doors to a balcony (segmenter: windowpane) reached 0.57-0.73
    at the best of the searched planes while their fitted plane scored below 0. Without
    the segmenter's mirror label, the fitted plane must show the mirror image too."""
    door = {**MIRROR_CUES, "label": "windowpane", "symmetry_at_plane": -0.06}
    assert decide(dict(door))[0] == "unknown"
    assert decide({**door, "symmetry_at_plane": 0.21})[0] == "mirror"
    assert decide({**MIRROR_CUES, "symmetry_at_plane": -1.9})[0] == "mirror"
