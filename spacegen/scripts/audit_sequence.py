"""Audit the largest available incremental sequence snapshot."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pycolmap

from spacegen.sfm.sequence_audit import audit_model, discover_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/sjt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/sjt/recovery/audit"))
    parser.add_argument(
        "--model", type=Path, help="explicit model directory (contains cameras.bin)"
    )
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, set(cpus[:3]))
    candidates = [args.model] if args.model else discover_models(args.root)
    if not candidates:
        parser.error(f"no incremental model snapshots found under {args.root / 'recovery'}")
    model_sizes = [
        (pycolmap.Reconstruction(str(path)).num_reg_images(), path) for path in candidates
    ]
    _, model_path = max(model_sizes)
    audit_model(model_path, args.root, args.output)
    print(f"Audited {model_path}; report: {args.output / 'report.json'}")


if __name__ == "__main__":
    main()
