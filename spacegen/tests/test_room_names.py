"""Room names from photos (`spacegen.room_names`): the vote rule, frame → room assignment on the
synthetic two-room scene of ``test_pois`` (no segmenter), and the real model on real frames
(CUDA and the cached Qwen3.5-4B weights; skipped otherwise)."""

from pathlib import Path

import numpy as np
import pytest
from test_pois import CFG, world  # noqa: F401  (module fixture: two rooms joined by a doorway)

from spacegen.pois_rooms import finish_rooms, split_rooms
from spacegen.room_names import frame_rooms, pick_frames, smooth, vote
from spacegen.sfm.solve import Solution

NEW_HOME = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/round2/new_home")


def test_one_misread_bed_does_not_flip_a_living_room():
    zones = ["living room"] * 12 + ["bedroom"] + ["hallway or corridor"] * 7
    result = vote(zones)
    assert result["label"] == "living room"
    assert result["confidence_level"] == "high"


def test_bedroom_filmed_partly_from_its_corridor_stays_a_bedroom():
    zones = ["bedroom"] * 6 + ["hallway or corridor"] * 10 + ["study or office"] * 4
    result = vote(zones)
    assert result["label"] == "bedroom" and result["confidence_level"] == "high"
    assert vote(["bedroom", "living room", "living room", "living room"])["label"] == "living room"


def test_kitchen_in_an_open_space_is_part_of_an_open_plan_label():
    zones = ["dining room"] * 8 + ["kitchen"] * 6 + ["living room"] * 5 + ["hallway or corridor"]
    result = vote(zones)
    assert result["category"] == "dining room"
    assert result["label"] == "dining room + kitchen + living room"
    assert result["confidence_level"] == "medium"


def test_corridor_needs_most_images_and_unknowns_lower_the_confidence():
    assert vote(["hallway or corridor"] * 4 + ["entrance or foyer"] * 2)["label"] == (
        "hallway or corridor"
    )
    assert vote(["hallway or corridor"] * 3 + ["living room"] * 3)["category"] == "living room"
    assert vote(["dressing room"] * 2 + ["unknown"] * 4)["confidence_level"] == "low"
    assert vote(["living room"] * 3 + ["dining room"] * 3)["confidence_level"] == "low"
    assert vote(["unknown", "a garage"])["category"] == "unknown"


def test_smooth_and_pick_frames():
    labels = np.array([1] * 10 + [2] * 2 + [1] * 10 + [0] * 3 + [2] * 12)
    out = smooth(labels)
    assert (out[:22] == 1).all() and (out[-12:] == 2).all()
    purity = np.linspace(0, 1, 40)
    picked = pick_frames(np.arange(40), purity, 6)
    assert len(picked) == 6 and picked == sorted(picked) and picked[-1] == 39


def test_frames_go_to_the_room_they_look_at(world):  # noqa: F811
    """Cameras of each ring look into their own room; points are their depth lifted to the world
    (one viewing camera each), as SfM points with their tracks would be."""
    cams, depths, _, grid = world
    rng = np.random.default_rng(3)
    points, views = [], []
    for i, (camera, depth) in enumerate(zip(cams, depths, strict=True)):
        ys, xs = np.nonzero(depth > 0)
        pick = rng.choice(len(xs), min(60, len(xs)), replace=False)
        k = camera.intrinsics
        z = depth[ys[pick], xs[pick]]
        local = np.stack(
            ((xs[pick] - k[0, 2]) / k[0, 0] * z, (ys[pick] - k[1, 2]) / k[1, 1] * z, z), 1
        )
        points.append(local @ camera.camera_to_world[:3, :3].T + camera.centre)
        views += [np.array([i])] * len(pick)
    points = np.concatenate(points).astype(np.float32)
    solution = Solution(
        cams, [Path(c.name) for c in cams], points, np.zeros_like(points), views, []
    )

    room_map = split_rooms(grid, CFG)
    finish_rooms(grid, room_map)
    labels, purity = frame_rooms(solution, grid, room_map)
    labels = smooth(labels)

    left = room_map.room_index_at(grid, (3.0, 2.0))
    right = room_map.room_index_at(grid, (9.0, 3.5))
    per_ring = 7 * 8  # 7 standing points × 8 headings
    assert (labels[: per_ring - 8] == left).mean() > 0.9
    assert (labels[-per_ring + 8 :] == right).mean() > 0.9
    assert purity.max() <= 1.0


@pytest.mark.cuda
def test_real_model_names_real_frames():
    """Qwen3.5-4B in 4-bit on new_home frames: a kitchen with hob and chimney, the TV lounge."""
    images = NEW_HOME / "sfm" / "undistorted" / "images"
    if not (images / "00789.jpg").exists():
        pytest.skip("new_home capture not on this machine")
    torch = pytest.importorskip("torch")
    pytest.importorskip("bitsandbytes")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from spacegen.room_names import PhotoNamer

    try:
        namer = PhotoNamer("Qwen/Qwen3.5-4B", four_bit=True)
    except OSError:
        pytest.skip("Qwen/Qwen3.5-4B weights not cached")
    try:
        assert namer.zone(images / "00789.jpg")["zone"] == "kitchen"
        assert namer.zone(images / "00624.jpg")["zone"] == "living room"
        assert namer.sign([images / "00624.jpg"]) is None
    finally:
        namer.close()
