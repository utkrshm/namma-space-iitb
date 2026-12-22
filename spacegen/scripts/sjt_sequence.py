"""Combine per-clip SpaceGen frame sets and prepare verified cross-clip pairs.

Clip descriptors are ordered dictionaries with ``id`` and ``frames_dir`` (the directory
containing ``frames.json`` and ``images/``). Frame timestamps remain clip-local; ``position``
is the global chronological order in the combined manifest.
"""

from __future__ import annotations

import json
import os
from itertools import pairwise
from pathlib import Path


def combine_clips(clips: list[dict], output_dir: str | Path) -> dict:
    """Hardlink clip images into a stable aggregate and write aggregate ``frames.json``."""
    output = Path(output_dir)
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    combined = []
    for clip in clips:
        clip_id = str(clip["id"])
        source_dir = Path(clip["frames_dir"])
        listing = json.loads((source_dir / "frames.json").read_text())
        for clip_position, record in enumerate(listing["frames"]):
            source = source_dir / "images" / record["name"]
            name = f"{clip_id}_{clip_position:05d}{source.suffix.lower()}"
            target = image_dir / name
            if target.exists():
                if not os.path.samefile(source, target):
                    raise FileExistsError(f"Aggregate frame already exists: {target}")
            else:
                os.link(source, target)
            combined.append({
                **record,
                "name": name,
                "clip_id": clip_id,
                "clip_position": clip_position,
                "position": len(combined),
            })
    if not combined:
        raise ValueError("No frames found in the supplied clips")
    result = {"kind": "sjt_sequence", "clips": [str(c["id"]) for c in clips], "frames": combined}
    (output / "frames.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def sequence_candidates(
    descriptors,
    frames: list[dict],
    baseline_pairs: list[tuple[int, int, str]],
    *,
    first_clip_id: str,
    latest_clip_id: str,
    boundary_count: int = 3,
) -> tuple[list[tuple[int, int, str]], list[dict]]:
    """Remove cross-clip sequential links and add explicit adjacent-boundary retrievals.

    The extra retrieval set links the first clip head to the latest clip tail and to every
    other clip tail. Call :func:`verify_sequence_candidates` to LightGlue-verify them.
    """
    if len(descriptors) != len(frames):
        raise ValueError("descriptors and frames must have the same length")
    if boundary_count < 1:
        raise ValueError("boundary_count must be positive")
    clip_ids = [str(frame["clip_id"]) for frame in frames]
    present = list(dict.fromkeys(clip_ids))
    if first_clip_id not in present or latest_clip_id not in present:
        raise ValueError("first/latest clip ID is absent from frames")

    pairs = [
        (int(i), int(j), kind)
        for i, j, kind in baseline_pairs
        if not (kind == "sequential" and clip_ids[int(i)] != clip_ids[int(j)])
    ]
    already = {(min(i, j), max(i, j)) for i, j, _ in pairs}
    heads = [i for i, clip in enumerate(clip_ids) if clip == first_clip_id][:boundary_count]
    candidates = []
    targets = [c for c in present if c != first_clip_id]
    for target_clip in targets:
        tails = [i for i, clip in enumerate(clip_ids) if clip == target_clip][-boundary_count:]
        for i in heads:
            for j in tails:
                pair = (min(i, j), max(i, j))
                if pair not in already:
                    already.add(pair)
                    pairs.append((*pair, "retrieval"))
                    group = (
                        "first_head_latest_tail"
                        if target_clip == latest_clip_id
                        else "first_head_other_clip_tail"
                    )
                    candidates.append(
                        {
                            "i": pair[0],
                            "j": pair[1],
                            "kind": "retrieval",
                            "candidate_group": group,
                        }
                    )

    # Ensure all consecutive clip boundaries have explicit tail/head retrieval attempts.
    for left, right in pairwise(present):
        tail = max(i for i, clip in enumerate(clip_ids) if clip == left)
        head = min(i for i, clip in enumerate(clip_ids) if clip == right)
        pair = (tail, head)
        if pair not in already:
            already.add(pair)
            pairs.append((*pair, "retrieval"))
            candidates.append(
                {
                    "i": tail,
                    "j": head,
                    "kind": "retrieval",
                    "candidate_group": "adjacent_clip_boundary",
                }
            )
    return sorted(pairs), candidates


def verify_sequence_candidates(cache, features, candidates, config, device):
    """Run existing ALIKED/LightGlue matching and return matches plus auditable records."""
    from spacegen.sfm.features import match_pairs

    matches, records = match_pairs(cache, features, candidates, config, device)
    metadata = []
    for candidate, record in zip(candidates, records, strict=True):
        metadata.append({**candidate, **record, "verification": "ALIKED+LightGlue"})
    return matches, metadata
