"""Run incremental SfM over the cached SJT clip databases."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from spacegen.sfm.sequence_mapping import load_retrieval_pairs, map_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/sjt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/sjt/recovery/mapping"))
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--part", help="map one named part first, e.g. part1")
    parser.add_argument("--max-runtime", type=int, default=-1, help="mapper runtime cap in seconds")
    args = parser.parse_args()
    available_cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, set(available_cpus[:args.threads]))
    parts = sorted(args.root.glob("part*/"))
    if args.part:
        parts = [args.root / args.part]
    if not parts:
        parser.error(f"no part*/ directories under {args.root}")
    args.output.mkdir(parents=True, exist_ok=True)
    existing_files = list(args.output.iterdir())
    launch_log = args.output / "run.log"
    safe_empty_log = existing_files == [launch_log] and launch_log.stat().st_size == 0
    database_exists = (args.output / "database.db").is_file()
    if existing_files and not safe_empty_log and not database_exists:
        parser.error(f"refusing to overwrite non-empty output directory: {args.output}")
    if args.pairs:
        records = load_retrieval_pairs(args.pairs)
        retrieval_path = args.output / "retrieval_pairs.json"
        retrieval_text = json.dumps(records, indent=2) + "\n"
        if retrieval_path.exists():
            if retrieval_path.read_text() != retrieval_text:
                parser.error(f"refusing to replace different pair input: {retrieval_path}")
        else:
            retrieval_path.write_text(retrieval_text)
    else:
        records = []
    map_sequence(parts, args.output, args.threads, records, args.max_runtime)


if __name__ == "__main__":
    main()
