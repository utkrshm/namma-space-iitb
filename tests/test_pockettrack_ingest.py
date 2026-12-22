import json
import logging

import av
import numpy as np
import pytest

from src.camera_config import IngestConfig
from src.contracts import StageContext
from src.ingest import run
from src.ingest.pockettrack import PocketTrackOptions, _intrinsics, _select, ingest_pockettrack


def make_capture(path, count=24, dark=False):
    path.mkdir()
    with av.open(str(path / "video.mp4"), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(count):
            y, x = np.indices((48, 64))
            checker = ((x + i) // 4 + y // 4) % 2
            image = np.repeat(
                (checker * (80 if dark else 100) + (5 if dark else 50)).astype("uint8")[:, :, None],
                3,
                axis=2,
            )
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    track = {
        "frame_layout": ["t", "px", "py", "pz", "qx", "qy", "qz", "qw", "tracking", "zoom"],
        "camera": {"fx": 50, "fy": 52, "cx": 31, "cy": 23},
        "coordinates": "test coordinates",
        "tracking_codes": {"0": "lost", "1": "good", "2": "weak"},
        "frames": [
            [i / 10, i * 0.03, 0, 0, 0, 0, 0, 1, 0 if i == 4 else 2, 1] for i in range(count)
        ],
    }
    (path / "track.json").write_text(json.dumps(track))
    (path / "meta.json").write_text("{}")


def test_ingest_real_video_and_dispatch(tmp_path):
    capture = tmp_path / "capture"
    make_capture(capture)
    ctx = StageContext(
        {"ingest": {"max_gap_s": 0.2, "max_long_side": 64}},
        capture,
        tmp_path / "out",
        logging.getLogger(),
    )
    run(ctx)
    root = ctx.output_root / "ingest"
    listing = json.loads((root / "frames.json").read_text())
    assert listing["kind"] == "pockettrack"
    assert listing["pairing"] == "index_provisional"
    assert len(listing["frames"]) >= 3
    for frame in listing["frames"]:
        assert frame["tracking_status"] == "weak"
        assert frame["video_pts"] is not None and frame["video_time_base"]
        assert frame["track_t"] == frame["index"] / 10
        assert (root / "images" / frame["name"]).exists()
        assert (root / "features_images" / frame["name"]).exists()
    assert json.loads((root / "ingest_inputs.json").read_text())["files"]["track.json"]


def test_rotation_intrinsics():
    camera = {"fx": 100, "fy": 120, "cx": 10, "cy": 20}
    assert _intrinsics(camera, (100, 80), (40, 50), 90) == pytest.approx(
        {"fx": 60, "fy": 50, "cx": 9.75, "cy": 44.25}
    )
    assert _intrinsics(camera, (100, 80), (50, 40), 180) == pytest.approx(
        {"fx": 50, "fy": 60, "cx": 44.25, "cy": 29.25}
    )


def test_no_global_cap_and_loss_policy():
    n = 1202
    rows = [[i, i, 0, 0, 0, 0, 0, 1, 2, 1] for i in range(n)]
    config = IngestConfig(max_frames=3)
    selected = _select(
        np.arange(n), np.ones(n), np.zeros(n), rows, {"2": "weak"}, config, PocketTrackOptions()
    )
    assert len(selected) > 500
    assert not _select(
        np.arange(n),
        np.ones(n),
        np.zeros(n),
        rows,
        {"2": "weak"},
        config,
        PocketTrackOptions(allow_weak=False),
    )


def test_angle_and_lost_admission():
    rows = [
        [0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
        [1, 0, 0, 0, 0, 0, 0.2, 0.98, 1, 1],
        [2, 0, 0, 0, 0, 0, 0.2, 0.98, 0, 1],
        [3, 0, 0, 0, 0, 0, 0.2, 0.98, 1, 1],
    ]
    config = IngestConfig(max_gap_s=100)
    args = (np.arange(4), np.ones(4), np.zeros(4), rows, {"1": "good", "0": "lost"}, config)
    assert _select(*args, PocketTrackOptions()) == [0, 1]
    assert _select(*args, PocketTrackOptions(allow_lost=True)) == [0, 1]
    rows[0][8] = rows[1][8] = rows[3][8] = 0
    assert not _select(*args, PocketTrackOptions())
    assert _select(*args, PocketTrackOptions(allow_lost=True)) == [0]


def test_reject_unknown_layout(tmp_path):
    capture = tmp_path / "capture"
    make_capture(capture)
    track_path = capture / "track.json"
    track = json.loads(track_path.read_text())
    track["frame_layout"] = []
    track_path.write_text(json.dumps(track))
    with pytest.raises(ValueError, match="layout"):
        ingest_pockettrack(capture, tmp_path / "out", IngestConfig())


def test_named_video_and_config_dispatch(tmp_path):
    capture = tmp_path / "capture"
    make_capture(capture)
    (capture / "video.mp4").rename(capture / "recording.MOV")
    track_path = capture / "track.json"
    track = json.loads(track_path.read_text())
    track["video"] = {"file": "recording.MOV", "width": 64, "height": 48}
    track["frames"][0][9] = 2
    track_path.write_text(json.dumps(track))
    ctx = StageContext(
        {"ingest": {"max_gap_s": 0.2}, "pockettrack": {"clahe_contrast_threshold": 256}},
        capture,
        tmp_path / "out",
        logging.getLogger(),
    )
    run(ctx)
    listing = json.loads((ctx.output_root / "ingest" / "frames.json").read_text())
    assert listing["video_file"] == "recording.MOV"
    assert listing["nonunit_zoom_present"] and listing["frame_count_verified"]
    assert all(frame["clahe_applied"] for frame in listing["frames"])
    assert (
        "recording.MOV"
        in json.loads((ctx.output_root / "ingest" / "ingest_inputs.json").read_text())["files"]
    )


def test_input_validation_and_bounded_prefix(tmp_path):
    capture = tmp_path / "capture"
    make_capture(capture)
    track_path = capture / "track.json"
    track = json.loads(track_path.read_text())
    config = IngestConfig(max_gap_s=0.2)
    bounded = ingest_pockettrack(capture, tmp_path / "bounded", config, max_source_frames=15)
    assert bounded["decoded_frames"] == 15 and not bounded["frame_count_verified"]
    track["frames"].pop()
    track_path.write_text(json.dumps(track))
    with pytest.raises(ValueError, match="frame count mismatch"):
        ingest_pockettrack(capture, tmp_path / "out", config)
    track["video"] = {"width": 42}
    track_path.write_text(json.dumps(track))
    with pytest.raises(ValueError, match="width"):
        ingest_pockettrack(capture, tmp_path / "out", config)
    track["video"] = {"file": "other.mp4"}
    track_path.write_text(json.dumps(track))
    with pytest.raises(ValueError, match="reference"):
        ingest_pockettrack(capture, tmp_path / "out", config)
    (capture / "other.mov").touch()
    with pytest.raises(ValueError, match="exactly one video"):
        ingest_pockettrack(capture, tmp_path / "out", config)


def test_invalid_options():
    with pytest.raises(ValueError):
        PocketTrackOptions(translation_step=float("nan"))
    with pytest.raises(ValueError):
        PocketTrackOptions(allow_weak=1)
    with pytest.raises(ValueError):
        PocketTrackOptions(clahe_luma_threshold=float("nan"))


def test_distortion_ingest_to_calibration(tmp_path):
    from src.sfm.mapping import supplied_intrinsics

    capture = tmp_path / "capture"
    make_capture(capture)
    path = capture / "track.json"
    track = json.loads(path.read_text())
    track["camera"].update({"distortion_coefficients": [0, 0, 0, 0], "k1": 0})
    path.write_text(json.dumps(track))
    result = ingest_pockettrack(capture, tmp_path / "out", IngestConfig(max_gap_s=0.2))
    assert result["camera"] == track["camera"]
    frame = result["frames"][0]
    assert frame["intrinsics"]["distortion_coefficients"] == [0, 0, 0, 0]
    assert frame["intrinsics"]["k1"] == 0
    supplied_intrinsics(frame)
    frame["intrinsics"]["distortion_coefficients"][0] = 0.01
    with pytest.raises(ValueError, match="unsupported distortion"):
        supplied_intrinsics(frame)
    track["camera"]["distortion_coefficients"][0] = 0.01
    path.write_text(json.dumps(track))
    with pytest.raises(ValueError, match="unsupported distortion"):
        ingest_pockettrack(capture, tmp_path / "rejected", IngestConfig())
    assert not (tmp_path / "rejected" / "frames.json").exists()


def test_dark_contrast_uses_luminance_for_clahe(tmp_path):
    capture = tmp_path / "capture"
    make_capture(capture, dark=True)
    config = IngestConfig(max_gap_s=0.2)
    result = ingest_pockettrack(capture, tmp_path / "out", config)
    assert all(frame["clahe_luma_contrast"] >= 45 for frame in result["frames"])
    assert all(frame["clahe_luma_median"] < 75 for frame in result["frames"])
    assert all(frame["clahe_applied"] for frame in result["frames"])
    disabled = ingest_pockettrack(
        capture, tmp_path / "disabled", config, PocketTrackOptions(clahe_luma_threshold=0)
    )
    assert all(not frame["clahe_applied"] for frame in disabled["frames"])
