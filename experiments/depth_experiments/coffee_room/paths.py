"""Explicit capture-specific paths; no machine-local defaults."""

import os
from pathlib import Path


def configured(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set {name} to the appropriate input or output path")
    path = Path(value).expanduser()
    if name == "EVAL_OUT":
        if path.is_symlink():
            raise ValueError(f"Refusing symlink output root: {path}")
        protect_configured_inputs(path)
    return path.resolve()


def validate_output(output: Path, data: Path) -> Path:
    """Reject output inside the capture, including through existing symlinks."""
    output = output.resolve()
    data = data.resolve()
    if output.is_relative_to(data) or data.is_relative_to(output):
        raise ValueError(f"Output and capture must be separate: {output}, {data}")
    return output


def require_absent(path: Path) -> None:
    protect_configured_inputs(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing existing stage output: {path}")


def protect_configured_inputs(output: Path) -> None:
    root = os.environ.get('EVAL_OUT')
    if root:
        root = Path(root).expanduser().absolute()
        absolute = output.expanduser().absolute()
        if absolute.is_relative_to(root) and not output.resolve().is_relative_to(root.resolve()):
            raise ValueError(f'Stage output escapes output root through a symlink: {output}')
    protected = ("EVAL_DATA", "EVAL_METRIC_MODEL", "EVAL_RELATIVE_MODEL", "EVAL_STEREO_REPO",
                 "EVAL_SPACEGEN_REPO", "EVAL_MVSA_REPO", "EVAL_MVSA_WEIGHTS", "EVAL_R1_PREDICTIONS")
    for variable in protected:
        if os.environ.get(variable):
            validate_output(output, Path(os.environ[variable]).expanduser())
    validate_output(output, Path(__file__).resolve().parents[1])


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
