import json
import sqlite3

import pytest

from src.config import load_config
from src.sfm.pockettrack import run_pockettrack


def test_pretriangulated_config_path(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[scene]\nid="test"\n[pockettrack]\npretriangulated_model="model"\n')
    assert load_config(config)["pockettrack"]["pretriangulated_model"] == str(tmp_path / "model")


def test_real_colmap_pretriangulated_handoff_and_pose_rejection(tmp_path):
    pycolmap = pytest.importorskip("pycolmap")
    ingest = tmp_path / "ingest"
    images = ingest / "images"
    images.mkdir(parents=True)
    frames = []
    for i in range(2):
        name = f"{i}.jpg"
        (images / name).write_bytes(b"original jpeg bytes")
        frames.append(
            {
                "name": name,
                "position": i,
                "width": 640,
                "height": 480,
                "intrinsics": {"fx": 500, "fy": 500, "cx": 319.5, "cy": 239.5},
                "zoom": 1,
                "pockettrack": {"pose": [i, 0, 0, 0, 0, 0, 1]},
            }
        )
    (ingest / "frames.json").write_text(json.dumps({"frames": frames}))
    database = tmp_path / "snapshot.db"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE images(image_id INTEGER, name TEXT, camera_id INTEGER)")
        db.executemany("INSERT INTO images VALUES(?,?,?)", [(1, "0.jpg", 1), (2, "1.jpg", 1)])
    source = tmp_path / "full" / "triangulated"
    source.mkdir(parents=True)
    (source / "cameras.txt").write_text("1 PINHOLE 640 480 500 500 320 240\n")
    (source / "images.txt").write_text(
        "1 0 1 0 0 0 0 0 1 0.jpg\n320 240 1\n2 0 1 0 0 -1 0 0 1 1.jpg\n195 240 1\n"
    )
    (source / "points3D.txt").write_text("1 0 0 -4 100 150 200 0 1 0 2 0\n")
    pycolmap.Reconstruction(source).write(source)
    (source.parent / "report.json").write_text(
        json.dumps(
            {
                "selected_frames": 2,
                "registered_images": 2,
                "fixed_pose_checks_passed": 2,
                "points3D": 1,
                "observations": 2,
            }
        )
    )
    result = run_pockettrack(
        ingest, tmp_path / "sfm", matching_database=database, pretriangulated_model=source
    )
    assert result["largest_model"]["registered"] == 2
    assert (tmp_path / "sfm/undistorted/images/0.jpg").read_bytes() == b"original jpeg bytes"
    report = json.loads((tmp_path / "sfm/pockettrack_report.json").read_text())
    assert report["heldout_validation"]["status"] == "not_run"
    frames[1]["pockettrack"]["pose"][0] = 2
    (ingest / "frames.json").write_text(json.dumps({"frames": frames}))
    with pytest.raises(ValueError, match="fixed pose differs"):
        run_pockettrack(
            ingest, tmp_path / "bad", matching_database=database, pretriangulated_model=source
        )
    assert not (tmp_path / "bad/undistorted").exists()
