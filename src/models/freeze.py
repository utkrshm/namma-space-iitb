"""Freeze only this project's installed dependency closure from the shared environment.

No resolver export is used: every emitted requirement comes from ``uv pip freeze``.
Unrelated shared projects, editable installs and their private dependencies stay out.
"""

import importlib.metadata as metadata
import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def dependency_closure(requirements):
    pending = [(Requirement(item), set()) for item in requirements]
    visited = set()
    names = set()
    while pending:
        requirement, parent_extras = pending.pop()
        if requirement.marker and not any(
            requirement.marker.evaluate({"extra": extra}) for extra in parent_extras | {""}
        ):
            continue
        name = canonicalize_name(requirement.name)
        extras = frozenset(requirement.extras)
        if (name, extras) in visited:
            continue
        visited.add((name, extras))
        installed = metadata.distribution(name)
        if requirement.specifier and not requirement.specifier.contains(installed.version):
            raise RuntimeError(f"Installed {name}=={installed.version} violates {requirement}")
        names.add(name)
        pending.extend((Requirement(item), set(extras)) for item in installed.requires or [])
    return names


def freeze(project_root: Path):
    project = tomllib.loads((project_root / "pyproject.toml").read_text())
    names = dependency_closure(project["project"]["dependencies"])
    result = subprocess.run(
        ["uv", "pip", "freeze", "--python", sys.executable],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = []
    for line in result.stdout.splitlines():
        if line and not line.startswith(("#", "-e ")):
            if canonicalize_name(Requirement(line).name) in names:
                lines.append(line)
    frozen = {canonicalize_name(Requirement(line).name) for line in lines}
    if frozen != names:
        raise RuntimeError(f"Missing frozen distributions: {names - frozen}")
    header = (
        f"# Machine generated from uv pip freeze --python {sys.executable}\n"
        "# Filtered to pyproject.toml's installed transitive dependency closure.\n"
        "# Regenerate with the same Python: PYTHONPATH=. python -m src.models.freeze\n"
        "--extra-index-url https://download.pytorch.org/whl/cu126\n"
    )
    (project_root / "requirements.txt").write_text(header + "\n".join(sorted(lines)) + "\n")


if __name__ == "__main__":
    freeze(Path(__file__).resolve().parents[2])
