"""Find points of interest and rooms of a finished run and write the search + route demo.

    uv run python scripts/pois.py RUN [--out DIR] [--nav DIR] [--manual FILE]

Writes ``<out>/pois/{pois.json, rooms.png, thumbs/, search_demo.json, seg/}`` and
``<out>/nav_demo.html`` (default ``--out`` is RUN, which is not written when ``--out`` is
given). Reads the navigation grid from ``--nav`` / ``<out>/nav`` / ``RUN/nav`` and builds it
when missing. Labels come from the ADE20K segmenter (GPU, a few minutes) and are cached.
See the docstrings of ``spacegen.pois`` (manual layer) and ``spacegen.pois_search``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spacegen.pois import build_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: RUN)")
    parser.add_argument("--nav", type=Path, default=None, help="folder with grid.json + grid.npz")
    parser.add_argument("--manual", type=Path, default=None, help="pois_manual.json")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    contract = build_run(args.run, args.out, None, args.manual, args.nav, args.device)
    print(json.dumps(contract["stats"], indent=1))


if __name__ == "__main__":
    main()
