import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sjt_sequence import combine_clips, sequence_candidates


def test_combine_clips_hardlinks_and_retains_clip_timestamps(tmp_path):
    clips = []
    for clip_id, timestamps in (("part1", [1.2, 2.4]), ("part2", [0.1])):
        root = tmp_path / clip_id
        (root / "images").mkdir(parents=True)
        frames = []
        for index, timestamp in enumerate(timestamps):
            name = f"{index:05d}.jpg"
            (root / "images" / name).write_bytes(f"{clip_id}-{index}".encode())
            frames.append({"name": name, "timestamp_s": timestamp, "index": index})
        (root / "frames.json").write_text(json.dumps({"frames": frames}))
        clips.append({"id": clip_id, "frames_dir": root})

    result = combine_clips(clips, tmp_path / "combined")
    assert [frame["position"] for frame in result["frames"]] == [0, 1, 2]
    assert [frame["timestamp_s"] for frame in result["frames"]] == [1.2, 2.4, 0.1]
    assert [frame["clip_id"] for frame in result["frames"]] == ["part1", "part1", "part2"]
    original = clips[0]["frames_dir"] / "images" / "00000.jpg"
    aggregate = tmp_path / "combined/images/part1_00000.jpg"
    assert os.path.samefile(original, aggregate)
    assert combine_clips(clips, tmp_path / "combined") == result


def test_sequence_candidates_drop_cross_clip_sequential_and_add_retrievals():
    frames = [{"clip_id": clip} for clip in ("p1", "p1", "p2", "p2", "p3", "p3")]
    baseline = [(0, 1, "sequential"), (1, 2, "sequential"), (2, 3, "sequential")]
    pairs, candidates = sequence_candidates(
        [object()] * len(frames), frames, baseline,
        first_clip_id="p1", latest_clip_id="p3", boundary_count=1,
    )
    assert (1, 2, "sequential") not in pairs
    assert (0, 1, "sequential") in pairs and (2, 3, "sequential") in pairs
    assert (1, 2, "retrieval") in pairs
    assert (0, 5, "retrieval") in pairs  # first head to latest tail
    assert {item["candidate_group"] for item in candidates} >= {
        "adjacent_clip_boundary", "first_head_latest_tail", "first_head_other_clip_tail"
    }


def test_sequence_candidates_reject_mismatched_inputs():
    with pytest.raises(ValueError, match="same length"):
        sequence_candidates([], [{"clip_id": "a"}], [], first_clip_id="a", latest_clip_id="a")
