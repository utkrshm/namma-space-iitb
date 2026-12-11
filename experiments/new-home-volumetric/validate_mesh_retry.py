"""Validate volumetric and surface artifacts from a mesh retry."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np


def validate_mesh(mesh: Path) -> dict:
    required_files = (
        "volume.npz",
        "volume.json",
        "mesh.ply",
        "mesh.glb",
        "mesh_web.glb",
        "mesh.json",
    )
    for filename in required_files:
        path = mesh / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"missing or empty mesh output: {path}")

    metadata = json.loads((mesh / "volume.json").read_text())
    archive_path = mesh / "volume.npz"
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("volume.npz failed ZIP CRC validation")
        if not {"tsdf.npy", "weight.npy"} <= set(archive.namelist()):
            raise RuntimeError("volume.npz is missing tsdf or weight arrays")

    # Open the NPZ by path: NumPy's NpzFile expects a path or file object, not ZipFile.
    with np.load(archive_path, allow_pickle=False) as arrays:
        for name in ("tsdf", "weight"):
            array = arrays[name]
            if array.ndim != 3 or not all(size > 0 for size in array.shape):
                raise RuntimeError(f"{name} is not a nonempty 3-D volume")
            expected = metadata["arrays"][name]
            if list(array.shape) != expected["shape_xyz"] or str(array.dtype) != expected["dtype"]:
                raise RuntimeError(f"{name} shape/dtype disagrees with volume.json")
        if list(arrays["tsdf"].shape) != metadata["box"]["shape_xyz"]:
            raise RuntimeError("volume arrays disagree with volume.json box shape")

    return {
        "mesh": str(mesh),
        "volume_shape_xyz": metadata["box"]["shape_xyz"],
        "zip_crc": "valid",
        "mesh_outputs": "nonempty",
    }


if __name__ == "__main__":
    print(json.dumps(validate_mesh(Path(sys.argv[1]))))
