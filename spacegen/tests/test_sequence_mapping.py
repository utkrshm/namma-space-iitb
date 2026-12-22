import json

import pytest

from spacegen.sfm.sequence_mapping import load_retrieval_pairs


def test_load_retrieval_pairs_accepts_valid_records(tmp_path):
    path = tmp_path / "pairs.json"
    records = [{"a": 0, "b": 3, "image_a": "00000.jpg", "image_b": "00300.jpg",
                "matches": [[1, 2]], "accepted": True}]
    path.write_text(json.dumps(records))
    assert load_retrieval_pairs(path) == records


def test_load_retrieval_pairs_accepts_rejected_record_without_matches(tmp_path):
    path = tmp_path / "pairs.json"
    record = {"a": 0, "b": 3, "image_a": "00000.jpg", "image_b": "00300.jpg",
              "matches": [], "accepted": False, "reason": "not enough inliers"}
    path.write_text(json.dumps([record]))
    assert load_retrieval_pairs(path) == [record]


def test_load_retrieval_pairs_rejects_accepted_record_without_matches(tmp_path):
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps([{"a": 0, "b": 3, "image_a": "00000.jpg",
                                 "image_b": "00300.jpg", "matches": [], "accepted": True}]))
    with pytest.raises(ValueError, match="at least one match"):
        load_retrieval_pairs(path)


@pytest.mark.parametrize("payload", [{}, [{"matches": [[1, 2, 3]]}], [{"matches": []}]])
def test_load_retrieval_pairs_rejects_invalid_records(tmp_path, payload):
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_retrieval_pairs(path)
