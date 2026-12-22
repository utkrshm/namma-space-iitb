import json
import sqlite3
from contextlib import closing
from itertools import pairwise

import pycolmap as pc
import pytest

from spacegen.sfm.revisit_windows import (
    block_ranges,
    build_windows,
    make_plan,
    mapping_options,
    read_frames,
)


def test_boundaries_and_full_coverage():
    assert block_ranges(131) == [(0, 131)]
    assert block_ranges(150) == [(0, 150)]
    assert block_ranges(151) == [(0, 130), (85, 151)]
    assert sum(len(block_ranges(n)) for n in [687, 1598, 1037, 314]) == 35
    for count in range(30, 2000):
        ranges = block_ranges(count)
        assert ranges[0][0] == 0 and ranges[-1][1] == count
        for (a, b), (c, d) in pairwise(ranges):
            assert a < c < b < d and b - c == 45


def clip(part):
    images = part / "frames/images"
    images.mkdir(parents=True)
    frames = [{"name": f"{i:05}.jpg", "timestamp_s": i / 2} for i in range(32)]
    for frame in frames:
        (images / frame["name"]).touch()
    path = images.parent / "frames.json"
    path.write_text(json.dumps({"frames": frames}))
    return path, frames


def graph(part, block, frames, edges):
    path = part / f"sfm/block_{block}/database/database.db"
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE images(image_id INTEGER, name TEXT)")
        db.execute("CREATE TABLE two_view_geometries(pair_id INTEGER)")
        db.executemany(
            "INSERT INTO images VALUES (?, ?)",
            [(i, frame["name"]) for i, frame in enumerate(frames, 1)],
        )
        db.executemany(
            "INSERT INTO two_view_geometries VALUES (?)",
            [(pc.image_pair_to_pair_id(i, i + 1),) for i in edges],
        )
        db.commit()
    return path


def test_plan_and_stale_manifest(tmp_path):
    out = tmp_path / "maps"
    for part in [tmp_path / "part10", tmp_path / "part2"]:
        path, frames = clip(part)
        graph(part, 0, frames, range(1, 31, 2))
        graph(part, 1, frames[:-1], range(1, 31))
        chosen = graph(part, 3, frames, range(1, 30))

    build_windows(tmp_path, out, plan_only=True)
    assert json.loads((out / "plan.json").read_text()) == ["p2_000", "p10_000"]
    first = json.loads((out / "block_plan.json").read_text())[0]
    assert first["database"] == str(chosen)
    assert first["shared_with_previous"] == 0
    assert not (out / "blocks").exists()
    with pytest.raises(ValueError, match="Unknown windows"):
        build_windows(tmp_path, out, only=["p1_000"])

    frames[-1]["timestamp_s"] += 1
    path.write_text(json.dumps({"frames": frames}))
    with pytest.raises(ValueError, match=r"manifests\.json"):
        build_windows(tmp_path, out, plan_only=True)


def test_disconnected_and_missing_inputs(tmp_path):
    part = tmp_path / "part1"
    _, frames = clip(part)
    with pytest.raises(FileNotFoundError, match="databases"):
        make_plan(tmp_path)
    graph(part, 0, frames, [i for i in range(1, 32) if i != 16])
    with pytest.raises(ValueError, match="connected views"):
        make_plan(tmp_path)
    (part / "frames/images/00000.jpg").unlink()
    with pytest.raises(FileNotFoundError, match=r"00000\.jpg"):
        make_plan(tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        {"timestamp_s": float("nan")},
        {"timestamp_s": float("inf")},
        {"timestamp_s": 0},
        {"timestamp_s": None},
        {"timestamp_s": -1},
        {"position": 0},
        {"index": 3},
        {"name": "00000.jpg"},
        {"name": "../00001.jpg"},
    ],
)
def test_invalid_manifest(tmp_path, change):
    path, frames = clip(tmp_path)
    frames[1].update(change)
    path.write_text(json.dumps({"frames": frames}))
    with pytest.raises(ValueError):
        read_frames(path.parent)


def test_cpu_settings():
    options = mapping_options(["a.jpg"], 3)
    ba = options.mapper.bundle_adjustment
    assert set(options.image_names) == {"a.jpg"}
    assert options.num_threads == options.mapper.num_threads == 3
    assert ba.ceres.solver_options.num_threads == 3
    assert not options.mapper.global_positioning.use_gpu and not ba.ceres.use_gpu
    assert not (ba.refine_focal_length or ba.refine_extra_params or ba.refine_principal_point)
