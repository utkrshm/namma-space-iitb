"""Explicit capture-specific paths; no machine-local defaults."""

import os
from pathlib import Path


def configured(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set {name}; see evaluation/README.md")
    return Path(value).expanduser().resolve()


def link_metric_maps(source: Path, target: Path) -> None:
    """Share map files only; metadata is always local to the run."""
    if target.is_symlink():
        raise RuntimeError(f"Refusing shared metadata directory: {target}")
    target.mkdir(exist_ok=True)
    manifest = target / "manifest.json"
    if manifest.is_symlink():
        raise RuntimeError("Refusing linked metric metadata")
    for source_map in source.glob("frame_*.npy"):
        destination = target / source_map.name
        if not destination.exists():
            destination.symlink_to(source_map.resolve())
    manifest.write_text((source / "manifest.json").read_text())
