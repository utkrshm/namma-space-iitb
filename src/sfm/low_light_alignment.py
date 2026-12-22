"""Join pose sets in the first run's arbitrary world gauge using exact frame names."""

from itertools import combinations

import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation


def align_poses(reference: dict, moving: dict) -> dict:
    """Robust Sim(3) fit: x_ref = scale * R @ x_moving + t; camera axes are COLMAP's."""
    names = sorted(reference.keys() & moving.keys())
    failure = {"status": "insufficient_overlap", "shared": len(names)}
    if len(names) < 6:
        return failure

    def arrays(poses):
        return (
            np.array([poses[n]["center"] for n in names]),
            np.array([poses[n]["world_from_camera"] for n in names]),
        )

    a, ar = arrays(reference)
    b, br = arrays(moving)
    # Center-only rotation is poorly constrained in a straight corridor. Each shared
    # orientation independently proposes a rotation, while baseline lengths supply scale.
    rotations = ar @ br.transpose(0, 2, 1)
    span = float(np.percentile(pdist(a), 75))
    moving_span = float(np.percentile(pdist(b), 75))
    if min(span, moving_span) < 1e-8:
        return dict(failure, status="no_baseline")

    def residuals(s, r, t):
        center = np.linalg.norm(s * (b @ r.T) + t - a, axis=1) / span
        angle = Rotation.from_matrix(rotations @ r.T).magnitude() * (180 / np.pi)
        return center, angle

    # Deterministically subsample hypotheses on long overlaps. Score all shared names.
    indices = np.unique(np.linspace(0, len(names) - 1, min(len(names), 16), dtype=int))
    best_score, best = None, None
    for i, j in combinations(indices, 2):
        delta = b[j] - b[i]
        length = np.linalg.norm(delta)
        if length < 0.2 * moving_span or np.linalg.norm(a[j] - a[i]) < 0.2 * span:
            continue
        for r in (rotations[i], rotations[j]):
            rotated = r @ delta
            scale = float((a[j] - a[i]) @ rotated / length**2)
            if scale <= 0:
                continue
            shift = (a[i] + a[j] - scale * r @ (b[i] + b[j])) / 2
            center, angle = residuals(scale, r, shift)
            mask = (center < 0.05) & (angle < 5.0)
            score = (int(mask.sum()), -float(np.median(center + angle / 100)))
            if best_score is None or score > best_score:
                best_score, best = score, mask

    minimum = max(6, int(np.ceil(0.65 * len(names))))
    if best is None or best.sum() < minimum:
        return dict(
            failure, status="inconsistent_overlap", inliers=0 if best is None else int(best.sum())
        )

    r = Rotation.from_matrix(rotations[best]).mean().as_matrix()
    a0, b0 = a[best].mean(axis=0), b[best].mean(axis=0)
    centered = (b[best] - b0) @ r.T
    denom = float(np.sum(centered**2))
    if denom < (0.05 * moving_span) ** 2:
        return dict(failure, status="no_inlier_baseline")
    scale = float(np.sum((a[best] - a0) * centered) / denom)
    shift = a0 - scale * r @ b0
    center, angle = residuals(scale, r, shift)
    mask = (center < 0.05) & (angle < 5.0)
    if scale <= 0 or mask.sum() < minimum:
        return dict(failure, status="inconsistent_refit", inliers=int(mask.sum()))

    return {
        "status": "ok",
        "shared": len(names),
        "inliers": int(mask.sum()),
        "scale": scale,
        "rotation": r.tolist(),
        "translation": shift.tolist(),
        "reference_span": span,
        "center_median_pct": float(100 * np.median(center)),
        "center_p90_pct": float(100 * np.percentile(center, 90)),
        "angle_median_deg": float(np.median(angle)),
        "angle_p90_deg": float(np.percentile(angle, 90)),
    }


def merge_poses(reference: dict, moving: dict, fit: dict) -> dict:
    """Preserve one pose per name, take the GPU pose on duplicates, and keep each camera's K."""
    if fit["status"] != "ok":
        raise ValueError("Cannot merge unaligned poses")
    s, r, t = fit["scale"], np.array(fit["rotation"]), np.array(fit["translation"])
    joined = {name: dict(pose, subset="gpu") for name, pose in reference.items()}
    for name in moving.keys() - reference.keys():
        pose = moving[name]
        joined[name] = dict(
            pose,
            subset="cpu",
            center=(s * r @ pose["center"] + t).tolist(),
            world_from_camera=(r @ pose["world_from_camera"]).tolist(),
        )
    return dict(sorted(joined.items()))
