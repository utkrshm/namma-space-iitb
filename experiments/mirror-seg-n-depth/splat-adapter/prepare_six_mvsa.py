"""Reuse safe known-pose maps and remove holdout sources from the other two."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--six", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frame_rows = json.loads((args.baseline / "frames/frames.json").read_text())["frames"]
    positions = {Path(row["name"]).stem: row["position"] for row in frame_rows}
    selection = json.loads((args.six / "selection.json").read_text())["frames"]
    with np.load(args.six / "job.npz", allow_pickle=False) as source:
        paths = source["paths"]
        poses = source["poses"]
        intrinsics = source["intrinsics"]
    stems = np.array([Path(path).stem for path in paths])
    sources = np.full((len(paths), 7), -1, np.int64)
    rows = []
    for row in selection:
        index = row["index"]
        if stems[index] != row["id"] or positions[row["id"]] % 8 == 0:
            raise ValueError("invalid six-frame selection or held-out target")
        safe = [s["index"] for s in row["sources"] if positions[s["id"]] % 8 != 0]
        if len(safe) < 2 or any(stems[s["index"]] != s["id"] for s in row["sources"]):
            raise ValueError("invalid or insufficient safe sources")
        sources[index, : len(safe)] = safe
        rows.append({"id": row["id"], "reused": len(safe) == len(row["sources"]), "sources": safe})

    depth = args.output / "depth"
    target = depth / "mvsa"
    target.mkdir(parents=True, exist_ok=False)
    np.savez(
        depth / "mvsa_job.npz",
        paths=paths,
        stems=stems,
        k=intrinsics,
        world_from_camera=poses,
        sources=sources,
        grid=np.array([250, 250]),
        metres_per_unit=np.array(1.0),
    )
    for row in rows:
        if row["reused"]:
            shutil.copyfile(args.six / "mvsa" / f"{row['id']}.npy", target / f"{row['id']}.npy")
    (args.output / "source-policy.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
