import json

from spacegen.sfm.sequence_audit import (
    _best_pair,
    _frame_metadata,
    _gap_starts,
    _image_identity,
    discover_models,
)


def test_overlay_uses_only_landmarks_in_both_selected_views():
    left = {1: {7, 8, 9}, 2: {10}}
    right = {3: {7, 10}, 4: {8, 9, 10}}
    assert _best_pair(left, right) == (1, 4, {8, 9})


def test_sample_name_is_not_source_frame_id():
    assert _image_identity("2/01025.jpg", {})["frame_id"] is None


def test_break_on_skipped_samples_and_long_intervals_not_source_index_stride():
    metadata = {
        ("part1", f"{i}.jpg"): {"position": i, "index": 20 * i, "timestamp_s": t}
        for i, t in enumerate([0, 1, 1.1, 2, 3, 7])
    }
    rows = [_image_identity(f"0/{i}.jpg", metadata) for i in (0, 1, 3, 4, 5)]
    gaps = _gap_starts(rows, metadata)
    assert list(gaps) == ["0/3.jpg", "0/5.jpg"]
    assert gaps["0/3.jpg"]["missing_samples"] == 1
    assert gaps["0/5.jpg"]["to_frame"] == 100


def test_frame_metadata_uses_frames_json_name_and_index(tmp_path):
    frames = tmp_path / "part1" / "frames"
    frames.mkdir(parents=True)
    (frames / "frames.json").write_text(
        json.dumps({"frames": [{"name": "00007.jpg", "index": 91, "timestamp_s": 2.75}]})
    )

    metadata = _frame_metadata(tmp_path)
    identity = _image_identity("0/00007.jpg", metadata)

    assert identity == {
        "clip": "part1",
        "frame_id": 91,
        "timestamp": 2.75,
        "image": "0/00007.jpg",
    }


def test_duplicate_image_names_stay_separate_by_clip(tmp_path):
    for part in ("part1", "part2"):
        frames = tmp_path / part / "frames"
        frames.mkdir(parents=True)
        (frames / "frames.json").write_text(
            json.dumps({"frames": [{"name": "00007.jpg", "index": 7, "timestamp_s": 1.0}]})
        )

    metadata = _frame_metadata(tmp_path)

    assert _image_identity("0/00007.jpg", metadata)["clip"] == "part1"
    assert _image_identity("1/00007.jpg", metadata)["clip"] == "part2"


def test_discover_models_supports_both_snapshot_roots(tmp_path):
    first = tmp_path / "recovery" / "joint-02" / "snapshots" / "step-1"
    second = tmp_path / "recovery" / "mapping" / "snapshots" / "step-2"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    (first / "cameras.bin").touch()
    (second / "cameras.bin").touch()

    assert discover_models(tmp_path) == [first, second]
