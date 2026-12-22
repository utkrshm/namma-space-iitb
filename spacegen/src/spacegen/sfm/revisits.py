"""Sequence-level retrieval helpers for discovering revisits across video clips."""

from __future__ import annotations

from collections import Counter

import numpy as np


def colmap_to_aliked(keypoints: np.ndarray) -> np.ndarray:
    """Undo mapping.py's half-pixel shift, retaining COLMAP row order for NN remapping."""
    return keypoints[:, :2] - 0.5


def rank_cross_clip(
    descriptors: np.ndarray, clip_ids: np.ndarray, top_k: int = 8
) -> list[tuple[int, int, float]]:
    """Return diverse, non-adjacent global-descriptor matches from different clips."""
    if descriptors.ndim != 2 or len(descriptors) != len(clip_ids):
        raise ValueError("descriptors must be a matrix with one clip ID per row")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    normalized = descriptors / np.maximum(np.linalg.norm(descriptors, axis=1, keepdims=True), 1e-12)
    scores = normalized @ normalized.T
    candidates = []
    for i in range(len(scores)):
        order = np.argsort(scores[i])[::-1]
        kept_per_clip: Counter[int] = Counter()
        for j in order:
            j = int(j)
            if clip_ids[i] == clip_ids[j] or i == j:
                continue
            if kept_per_clip[int(clip_ids[j])] >= top_k:
                continue
            kept_per_clip[int(clip_ids[j])] += 1
            if i < j:
                candidates.append((i, j, float(scores[i, j])))
    return sorted(candidates, key=lambda row: row[2], reverse=True)


def rank_within_clip(
    descriptors: np.ndarray,
    clip_ids: np.ndarray,
    positions: np.ndarray,
    top_k: int = 5,
    minimum_gap: int = 4,
) -> list[tuple[int, int, float]]:
    """Return diverse, nonlocal retrieval pairs from the same clip."""
    if len(descriptors) != len(clip_ids) or len(positions) != len(clip_ids):
        raise ValueError("descriptors, clip IDs, and positions must have equal lengths")
    if top_k < 1 or minimum_gap < 1:
        raise ValueError("top_k and minimum_gap must be positive")
    normalized = descriptors / np.maximum(np.linalg.norm(descriptors, axis=1, keepdims=True), 1e-12)
    scores = normalized @ normalized.T
    pairs = {}
    for i in range(len(scores)):
        candidates = [
            j
            for j in range(len(scores))
            if clip_ids[i] == clip_ids[j]
            and abs(int(positions[i]) - int(positions[j])) >= minimum_gap
        ]
        candidates.sort(key=lambda j: scores[i, j], reverse=True)
        for j in candidates[:top_k]:
            pair = (min(i, j), max(i, j))
            pairs[pair] = max(pairs.get(pair, -1.0), float(scores[i, j]))
    return sorted(
        ((i, j, score) for (i, j), score in pairs.items()), key=lambda row: row[2], reverse=True
    )


def sequence_votes(matches: list[tuple[int, int, float]], radius: int = 3) -> list[dict]:
    """Group retrieval neighbors into temporal runs, allowing either playback direction."""
    if radius < 0:
        raise ValueError("radius cannot be negative")
    ordered = sorted(matches, key=lambda row: (row[0], row[1]))
    groups: list[list[tuple[int, int, float]]] = []
    for match in ordered:
        for group in groups:
            a, b, _ = group[-1]
            da, db = match[0] - a, match[1] - b
            prior_direction = np.sign(group[-1][1] - group[0][1]) if len(group) > 1 else np.sign(db)
            if (
                0 < da <= radius + 1
                and 0 < abs(db) <= radius + 1
                and np.sign(db) == prior_direction
            ):
                group.append(match)
                break
        else:
            groups.append([match])
    return [
        {
            "matches": group,
            "votes": len(group),
            "direction": "reverse" if len(group) > 1 and group[-1][1] < group[0][1] else "forward",
        }
        for group in groups
    ]
