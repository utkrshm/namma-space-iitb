"""CPU integration checks for mesh retry artifact validation/finalization."""

import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest


EXPERIMENT = Path(__file__).parents[1] / "experiments/new-home-volumetric"


def load_module(filename, name):
    spec = importlib.util.spec_from_file_location(name, EXPERIMENT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validate_mesh = load_module("validate_mesh_retry.py", "validate_mesh_retry")
finalize_retry = load_module("finalize_mesh_retry.py", "finalize_mesh_retry")


def make_mesh(mesh: Path):
    mesh.mkdir(parents=True)
    tsdf = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    weight = np.ones((2, 3, 4), dtype=np.uint16)
    np.savez_compressed(mesh / "volume.npz", tsdf=tsdf, weight=weight)
    (mesh / "volume.json").write_text(json.dumps({
        "arrays": {
            "tsdf": {"shape_xyz": [2, 3, 4], "dtype": "float32"},
            "weight": {"shape_xyz": [2, 3, 4], "dtype": "uint16"},
        },
        "box": {"shape_xyz": [2, 3, 4]},
    }))
    for filename in ("mesh.ply", "mesh.glb", "mesh_web.glb", "mesh.json"):
        (mesh / filename).write_bytes(b"mesh artifact")


def test_validates_real_compressed_volume_npz_and_all_mesh_outputs(tmp_path):
    mesh = tmp_path / "mesh"
    make_mesh(mesh)

    result = validate_mesh.validate_mesh(mesh)

    assert result["volume_shape_xyz"] == [2, 3, 4]
    assert result["zip_crc"] == "valid"
    assert result["mesh_outputs"] == "nonempty"


def test_rejects_bad_volume_metadata_and_missing_web_mesh(tmp_path):
    mesh = tmp_path / "mesh"
    make_mesh(mesh)
    metadata = json.loads((mesh / "volume.json").read_text())
    metadata["box"]["shape_xyz"] = [9, 9, 9]
    (mesh / "volume.json").write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="box shape"):
        validate_mesh.validate_mesh(mesh)

    (mesh / "mesh_web.glb").unlink()
    with pytest.raises(RuntimeError, match="mesh_web.glb"):
        validate_mesh.validate_mesh(mesh)


def test_finalization_requires_five_captured_novel_and_overview_panels(tmp_path):
    run = tmp_path / "retry"
    comparison = run / "comparison"
    comparison.mkdir(parents=True)
    records = []
    for group, prefix in (("captured_views", "capture"), ("novel_views", "novel")):
        records.extend((group, {"panel": f"{prefix}-{index}.png"}) for index in range(5))
    manifest = {"captured_views": [], "novel_views": []}
    for group, record in records:
        manifest[group].append(record)
        (comparison / record["panel"]).write_bytes(b"png")
    for path in (comparison / "overview/top_down.png", comparison / "overview/outside.png"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")
    (comparison / "camera_manifest.json").write_text(json.dumps(manifest))

    result = finalize_retry.finalize(run)

    report = json.loads((run / "report.json").read_text())
    assert result["captured_views"] == result["novel_views"] == 5
    assert report["volume_parameters"]["device"] == "cuda:0"
    assert (run / "comparison.zip").is_file()
    with zipfile.ZipFile(run / "comparison.zip") as archive:
        assert "comparison/camera_manifest.json" in archive.namelist()

    manifest["novel_views"].pop()
    (comparison / "camera_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="expected 5 captured and 5 novel"):
        finalize_retry.finalize(run)
