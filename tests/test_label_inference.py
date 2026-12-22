import numpy as np
import pytest

from src.labeling.inference import (
    KEY_FEATURES,
    PROMPT,
    build_prompt,
    checked_feature,
    deduplicate,
    image_zones,
    key_feature,
    normalized_name,
    same_sign,
    valid_box,
    vote,
)
from src.labeling.model import PhotoNamer


def test_public_space_names_are_not_limited_to_home_categories():
    result = vote(["Laboratory", "laboratory", "reception", "unknown"])
    assert result["label"] == "laboratory"
    assert result["confidence"] == 0.5
    assert vote(["unknown"])["label"] == "unknown"
    assert normalized_name(" Conference_Room ") == "conference room"
    assert (
        vote(["ticket hall", "ticket hall", "platform", "platform"])["label"]
        == "platform + ticket hall"
    )


def test_boxes_validate_full_image_normalized_coordinates():
    assert valid_box([0, 0, 1000, 1000]) is not None
    for box in (None, [0, 0, 1], [0, 0, 1, np.nan], [-1, 0, 1, 1], [5, 0, 1, 1]):
        assert valid_box(box) is None


def test_image_zones_follow_labels_and_capture_order_without_mesh():
    answers = {
        0: {"zone": "Corridor"},
        3: {"zone": "hallway"},
        6: {"zone": "unknown"},
        9: {"zone": "Laboratory"},
    }
    centers = np.zeros((10, 3))
    centers[3, 0] = 2
    centers[9, 0] = 10
    rooms, assignments = image_zones(answers, centers)
    assert assignments == {0: "room-1", 3: "room-1", 6: None, 9: "room-2"}
    assert [room["label"] for room in rooms] == ["hallway or corridor", "laboratory"]
    assert rooms[0]["centre_m"] == [1, 0]
    assert "camera-path" in rooms[0]["boundary_source"]


def test_dedup_retains_observations_and_sign_identity():
    def record(x, text=None):
        return {
            "category": "exit",
            "text": text,
            "position": [x, 0, 0],
            "centre_m": [x, 0, 0],
            "confidence": 0.6,
            "evidence": [{"position_world": [x, 0, 0]}],
        }

    results = deduplicate([record(0), record(0.2), record(2), record(0.1, "EXIT A")])
    assert len(results) == 3
    assert len(results[0]["evidence"]) == 2
    assert results[0]["position"] == [0.1, 0, 0]
    assert results[0]["centre_m"] == [0.1, 0, 0]


def test_prompt_suffix_contract_is_verbatim():
    instructions = "\nCUSTOM: doors only.\nDo not rewrite this suffix.  "
    assert build_prompt(instructions) == PROMPT + instructions
    assert "home during" not in PROMPT


def test_dedup_world_floor_agreement_under_rotated_scaled_frame():
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_euler("xyz", [0.2, 0.4, 1.0]).as_matrix() * 2
    origin = np.array([3.0, 4.0, 5.0])
    positions = [
        np.array([1.0, 2.0, 3.0]),
        np.array([1.1, 2.03, 3.1]),
        np.array([1.05, 2.02, 3.02]),
    ]
    records = [
        {
            "category": "sign",
            "text": "Lab 4",
            "position": p.tolist(),
            "centre_m": (rotation @ p + origin).tolist(),
            "confidence": 0.6,
            "evidence": [{"position_world": p.tolist()}],
        }
        for p in positions
    ]
    result = deduplicate(records, radius=0.8)
    assert len(result) == 1
    np.testing.assert_allclose(
        rotation @ result[0]["position"] + origin, result[0]["centre_m"], atol=1e-10
    )


def test_missing_model_is_not_empty_success():
    # Load failure is deliberately not swallowed. No inference or model download is requested.
    with pytest.raises((OSError, ValueError, ImportError, RuntimeError)):
        PhotoNamer("/nonexistent-local-label-model", device="cpu")


def test_default_model_resolves_to_provisioned_registry_snapshot(tmp_path, monkeypatch):
    from src.labeling.model import DEFAULT_MODEL_ID, resolve_model_path

    monkeypatch.setenv("MAKE_TWIN_WEIGHTS", str(tmp_path))
    assert resolve_model_path() == tmp_path / "qwen3.5-4b"
    assert resolve_model_path(DEFAULT_MODEL_ID) == tmp_path / "qwen3.5-4b"
    assert resolve_model_path("org/custom-model") == "org/custom-model"


def test_only_key_navigation_features_are_kept():
    assert key_feature("Staircase") == "stairs"
    assert key_feature("fire_exit") == "fire exit"
    assert key_feature(" Emergency  Exit Sign ") == "fire exit"
    assert key_feature("podium") == "lectern"
    assert key_feature("Room number") == "room name"
    for clutter in ("floor tiles", "door handle", "light switch", "wall cladding", None, ""):
        assert key_feature(clutter) is None
    for name in KEY_FEATURES:
        assert f"- {name}:" in PROMPT


def test_text_features_need_real_room_or_floor_text():
    assert checked_feature("room name", "405A") == ("room name", "405A")
    assert checked_feature("room name", "Dr. Vikas  Vijayvargiya") == (
        "room name",
        "Dr. Vikas Vijayvargiya",
    )
    assert checked_feature("room name", "4") == ("floor number", "4")
    assert checked_feature("floor number", "412") == ("room name", "412")
    assert checked_feature("floor number", "4th Floor") == ("floor number", "4th Floor")
    assert checked_feature("room name", "Fire Exit") == ("fire exit", None)
    assert checked_feature("stairs", "STAIRS") == ("stairs", None)
    for category, text in (
        ("floor number", "G,2,4,6,8"),
        ("room name", None),
        ("room name", "SILENCE LECTURE IN PROGRESS"),
        ("room name", "STAFF ONLY"),
        ("room name", "V Our Care Units Dental Unit Ophthalmic Unit ENT"),
        ("fire exit", "FIRE Extinguisher"),
        ("room name", "SUCCESS DEPENDS ON THE SECOND LETTER"),
        ("room name", "Maximum Capacity 253 Persons"),
        ("room name", "ALICOLOR"),
        ("door handle", "x"),
    ):
        assert checked_feature(category, text) == (None, None)
    assert checked_feature("room name", "HOMI BHABHA GALLERY")[0] == "room name"
    assert checked_feature("room name", "EXIT") == ("fire exit", None)


def test_sign_readings_merge_misspellings_but_not_room_numbers():
    assert same_sign("Dr.Vikas vijayvargiya", "Dr. Vikas Vijayargiya")
    assert same_sign("Lakshmi A", "Lakshmi A Student Counsellor")
    assert same_sign("411A37", "411-A37")
    assert not same_sign("405", "405A")
    assert not same_sign("412", "413")
    assert same_sign(None, None)
    assert checked_feature("room name", "Lakshmi A Student Counsellor")[0] == "room name"
