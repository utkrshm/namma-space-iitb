"""CPU asset-routing checks; no model inference substitutes."""

import pytest

from src.depth.inference import cached_mvsa_download


def test_cached_mvsa_accepts_setup_managed_checkpoint_symlink(tmp_path):
    actual = tmp_path / "actual.ckpt"
    actual.write_bytes(b"asset-routing fixture")
    link = tmp_path / "mvsanywhere_hero.ckpt"
    link.symlink_to(actual)
    download = cached_mvsa_download(link)
    assert download("https://example.test/mvsanywhere_hero.ckpt", link) is None
    assert actual.read_bytes() == b"asset-routing fixture"
    with pytest.raises(RuntimeError, match="destination"):
        download("https://example.test/mvsanywhere_hero.ckpt", tmp_path / "other.ckpt")
    with pytest.raises(RuntimeError, match="unprovisioned"):
        download("https://example.test/other_model.ckpt", link)
