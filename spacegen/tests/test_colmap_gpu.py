"""The GPU mapper path of ``spacegen.sfm.mapping.run_mapper`` against the in-process CPU path.

Needs a real capture's SfM database and ``SPACEGEN_COLMAP_PYTHON`` pointing at a CUDA build of
pycolmap; skipped otherwise. Takes about 10 minutes (two global mappings of 216 frames).
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from spacegen.sfm.mapping import run_mapper

RUN = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/room_m_block_v4")
GPU_PYTHON = os.environ.get("SPACEGEN_COLMAP_PYTHON", "")


def centres(model):
    return {im.name: im.projection_center() for im in model.images.values() if im.has_pose}


@pytest.mark.cuda
@pytest.mark.skipif(
    not (RUN / "sfm" / "database.db").exists() or not GPU_PYTHON,
    reason="needs the capture and a GPU pycolmap",
)
def test_gpu_mapper_matches_cpu(tmp_path, monkeypatch):
    database = tmp_path / "database.db"
    shutil.copy(RUN / "sfm" / "database.db", database)
    images = RUN / "frames" / "images"

    (tmp_path / "gpu").mkdir()
    gpu = run_mapper(tmp_path / "gpu", database, images, "global")
    assert '"gpu-subprocess"' in (tmp_path / "gpu" / "mapper.json").read_text()

    monkeypatch.delenv("SPACEGEN_COLMAP_PYTHON")
    (tmp_path / "cpu").mkdir()
    cpu = run_mapper(tmp_path / "cpu", database, images, "global")
    assert '"cpu-in-process"' in (tmp_path / "cpu" / "mapper.json").read_text()

    assert gpu[0].num_reg_images() == cpu[0].num_reg_images() == 216
    assert gpu[0].num_points3D() == cpu[0].num_points3D()
    a, b = centres(cpu[0]), centres(gpu[0])
    difference = max(np.linalg.norm(a[name] - b[name]) for name in a)
    size = np.median([np.linalg.norm(c - np.mean(list(a.values()), axis=0)) for c in a.values()])
    assert difference / size < 1e-5  # identical up to floating point on this capture
    assert (tmp_path / "gpu" / "sparse" / "0" / "cameras.bin").exists()
