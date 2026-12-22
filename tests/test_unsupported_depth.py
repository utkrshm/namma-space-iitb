import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.depth.pipeline import fuse_cached_depth
from src.training.train import validate_training_priors


def test_empty_fusion_preserves_invalid_view(tmp_path):
    for name in ("mono", "mvsa", "silica"):
        (tmp_path / name).mkdir()
    shape = (4, 4)
    np.savez(tmp_path / "mono/a.npz", inverse_depth=np.ones(shape))
    np.savez(tmp_path / "mvsa/a.npz", depth=np.full(shape, np.nan))
    np.savez(
        tmp_path / "silica/a.npz", disparity=np.ones(shape), reflective_mask=np.ones(shape, bool)
    )
    image = tmp_path / "a.jpg"
    image.write_bytes(b"image")
    camera = SimpleNamespace(
        world_to_camera=np.eye(4), resized=lambda w, h: SimpleNamespace(intrinsics=np.eye(3))
    )
    solution = SimpleNamespace(
        image_paths=[image], cameras=[camera], points=np.empty((0, 3)), point_views=[]
    )
    report = fuse_cached_depth(
        solution, tmp_path, {}, logging.getLogger(__name__), [shape], [[]], {}
    )
    with np.load(tmp_path / "selected/a.npz") as data:
        assert np.isnan(data["depth"]).all()
        assert not data["confidence"].any()
        assert not data["source"].any()
    assert report["unsupported_views"] == 1
    assert report["frames"][0]["unsupported_reason"]


def test_training_priors_require_scene_support_and_all_files(tmp_path):
    (tmp_path / "selected").mkdir()
    np.savez(
        tmp_path / "selected/a.npz", depth=np.full((2, 2), np.nan), confidence=np.zeros((2, 2))
    )
    np.savez(tmp_path / "selected/b.npz", depth=np.ones((2, 2)), confidence=np.ones((2, 2)))
    assert validate_training_priors(tmp_path, [Path("a.jpg"), Path("b.jpg")]) == (1, 1)
    with pytest.raises(ValueError, match="scene has no"):
        validate_training_priors(tmp_path, [Path("a.jpg")])
    with pytest.raises(ValueError, match="missing"):
        validate_training_priors(tmp_path, [Path("b.jpg"), Path("c.jpg")])
