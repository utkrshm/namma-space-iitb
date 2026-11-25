"""Make an isolated MVSA job with no held-out target or source image inference."""

import argparse
import json
from pathlib import Path

import numpy as np


def training_sources(sources, positions, every=8):
    """Retain original source indices, removing held-out targets and sources."""
    sources = np.asarray(sources)
    positions = np.asarray(positions)
    if sources.ndim != 2 or positions.shape != (len(sources),) or every < 2:
        raise ValueError("invalid source matrix, positions, or holdout interval")
    if np.any((sources < -1) | (sources >= len(positions))):
        raise ValueError("invalid MVSA source index")
    train = positions % every != 0
    result = np.full(sources.shape, -1, dtype=sources.dtype)
    for i, row in enumerate(sources):
        if train[i]:
            kept = [j for j in row if j >= 0 and train[j]]
            result[i, : len(kept)] = kept
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frames = json.loads((args.baseline / "frames/frames.json").read_text())["frames"]
    positions = {Path(f["name"]).stem: f["position"] for f in frames}
    if len(positions) != len(frames):
        raise ValueError("duplicate frame stems")
    with np.load(args.baseline / "depth/mvsa_job.npz", allow_pickle=False) as source:
        job = {key: source[key] for key in source.files}
    indexes = np.array([positions[stem] for stem in job["stems"]])
    sources = training_sources(job["sources"], indexes)
    job["sources"] = sources

    output = args.output / "depth"
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / "mvsa_job.npz", **job)
    counts = (sources >= 0).sum(axis=1)
    train = indexes % 8 != 0
    report = {
        "source_job": str(args.baseline / "depth/mvsa_job.npz"),
        "holdout": "source position divisible by eight",
        "training_targets": int(train.sum()),
        "training_targets_with_at_least_two_sources": int((train & (counts >= 2)).sum()),
        "heldout_targets_inferred": 0,
        "heldout_source_views": 0,
        "note": "Original SfM tracks used all frames; held-out geometry leakage remains.",
    }
    (args.output / "source-policy.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
