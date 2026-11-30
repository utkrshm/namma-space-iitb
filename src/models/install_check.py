"""Refuse dependency replacements in a reused environment; missing packages are safe."""

import importlib.metadata as metadata
import json
import sys
from pathlib import Path


def check_install(requirements: Path):
    conflicts = []
    for line in requirements.read_text().splitlines():
        if not line or line.startswith(("#", "--")):
            continue
        name, separator, expected = line.partition("==")
        if not separator:
            name, separator, expected = line.partition(" @ ")
        try:
            installed = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        if separator == "==":
            if installed.version != expected:
                conflicts.append(f"{name}: installed {installed.version}, requested {expected}")
        else:
            direct = json.loads(installed.read_text("direct_url.json") or "{}")
            requested_commit = expected.rsplit("@", 1)[-1]
            if direct.get("vcs_info", {}).get("commit_id") != requested_commit:
                conflicts.append(f"{name}: installed source differs from frozen {expected}")
    if conflicts:
        raise RuntimeError(
            "Refusing to replace shared dependencies. Coordinate the versions or explicitly choose "
            "UV_PROJECT_ENVIRONMENT on another machine:\n" + "\n".join(conflicts)
        )


if __name__ == "__main__":
    check_install(Path(sys.argv[1]))
