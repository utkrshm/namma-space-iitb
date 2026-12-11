"""CPU-only checks for the cached extension bootstrap wrappers."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

DIRECTORY = Path(__file__).parent


@pytest.mark.parametrize("name", ["splat_mesh_with_volume", "compare_views"])
def test_cached_loader_path_exists_without_mocks(name):
    module = load_script(name)

    expected_path = DIRECTORY.parent / "mirror-seg-n-depth/splat-adapter/cached_gsplat.py"
    assert module.CACHED_GSPLAT == expected_path.resolve()
    assert module.CACHED_GSPLAT.is_file()


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, DIRECTORY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["splat_mesh_with_volume", "compare_views"])
def test_bootstrap_calls_cached_loader_and_reports_hash(monkeypatch, capsys, name):
    module = load_script(name)
    calls = []

    class SyntheticLoader:
        @staticmethod
        def exec_module(module):
            module.ensure_extension = lambda: calls.append("ensure") or {"sha256": "abc123"}

    monkeypatch.setattr(module.CACHED_GSPLAT.__class__, "is_file", lambda _: True)
    monkeypatch.setattr(module.importlib.util, "module_from_spec", lambda _: SimpleNamespace())
    monkeypatch.setattr(
        module.importlib.util,
        "spec_from_file_location",
        lambda *args: SimpleNamespace(loader=SyntheticLoader()),
    )
    # The synthetic loader avoids importing torch or initializing CUDA.
    assert module.ensure_cached_gsplat() == {"sha256": "abc123"}
    assert calls == ["ensure"]
    assert "abc123" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["splat_mesh_with_volume", "compare_views"])
def test_bootstrap_fails_clearly_when_cached_loader_is_missing(monkeypatch, name):
    module = load_script(name)
    monkeypatch.setattr(module.CACHED_GSPLAT.__class__, "is_file", lambda _: False)
    with pytest.raises(FileNotFoundError, match="cached gsplat loader not found"):
        module.ensure_cached_gsplat()
