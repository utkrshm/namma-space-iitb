"""Solve an independent local video bridge between adjacent retained source indices."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc

from spacegen.sfm.temporal_bridge import audit, cached_features, extract, save, solve, track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", required=True, help="snapshot clip directory (zero based)")
    parser.add_argument("--gap", nargs=2, type=int, required=True)
    parser.add_argument("--overlap", type=int, default=8)
    parser.add_argument("--stride", type=int, default=7)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument(
        "--cache-db", type=Path, help="Use original within-clip matches as additional constraints"
    )
    parser.add_argument(
        "--reuse", type=Path, help="Reuse extraction and LK tracks from another output"
    )
    args = parser.parse_args()
    cv2.setNumThreads(args.threads)
    out = args.output
    snapshot = pc.Reconstruction(args.snapshot)
    if args.audit_only or args.reuse:
        source = args.reuse or out
        info = json.loads((source / "frames.json").read_text())
        if [info["left"], info["right"]] != args.gap or info["manifest"] != str(
            args.manifest.resolve()
        ):
            parser.error("cached window does not match inputs")
        if args.reuse and not args.audit_only:
            out.mkdir(parents=True, exist_ok=False)
            for name in ("frames.json", "images", "tracks.npz"):
                (out / name).symlink_to((source / name).resolve())
    else:
        info = extract(args.manifest, out, *args.gap, args.overlap, args.stride)
    if not args.audit_only:
        left = next(f for f in info["frames"] if f["index"] == args.gap[0])
        camera = snapshot.find_image_with_name(f"{args.prefix}/{left['selected_name']}").camera
        if args.reuse:
            with np.load(out / "tracks.npz") as data:
                tracks = dict(data)
        else:
            tracks = track(out, info["frames"])
        cached = cached_features(args.cache_db, info) if args.cache_db else None
        save(
            out / "inputs.json",
            dict(
                snapshot=str(args.snapshot.resolve()),
                prefix=args.prefix,
                cache_db=str(args.cache_db.resolve()) if args.cache_db else None,
                cached_pairs=len(cached[1]) if cached else 0,
            ),
        )
        solve(out, tracks, camera, args.threads, cached)
    audit(out, info, snapshot, args.prefix)


if __name__ == "__main__":
    main()
