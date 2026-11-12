"""Build the navigation map (walkable grid + sample routes) of a finished run.

    uv run python scripts/navmap.py RUN [--out DIR] [--frames all|odd|even]

Writes ``<out>/nav/`` (default ``RUN/nav``); see the docstring of ``spacegen.navmap``.
CPU only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spacegen.navmap import build_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: RUN)")
    parser.add_argument("--frames", choices=["all", "odd", "even"], default="all")
    args = parser.parse_args()

    indices = None
    if args.frames != "all":
        # Resolved after loading: odd/even by camera index.
        indices = args.frames
    grid = build_run(args.run, args.out, indices=indices)
    print(json.dumps(grid.stats, indent=1))


if __name__ == "__main__":
    main()
