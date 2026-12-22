"""Review completed SJT SfM blocks without modifying inputs or merging models.

Reads PART/frames/frames.json and PART/sfm/report.json plus each primary sparse
model. Writes only PART/independent_review/{report.json,block_*.png}.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation
from sjt_local_calibration import compare, poses


def summary(values):
    if not len(values):
        return {"median": None, "p90": None, "max": None}
    return {
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "max": float(np.max(values)),
    }


def block_checks(names, times, track):
    registered = np.array([name in track for name in names], dtype=bool)
    kept = np.flatnonzero(registered)
    gaps = np.diff(times[kept])
    distance = angles = np.empty(0)
    if len(kept) > 1:
        centers, rotations = map(np.array, zip(*(track[names[i]] for i in kept), strict=True))
        distance = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        relative = rotations[:-1].transpose(0, 2, 1) @ rotations[1:]
        angles = np.degrees(Rotation.from_matrix(relative).magnitude())

    speed = distance / gaps
    angular_rate = angles / gaps
    speed_stats, angular_stats = summary(speed), summary(angular_rate)
    median_speed = speed_stats["median"]
    # These are inspection flags, not a model acceptance gate.
    speed_limit = 12 * median_speed if median_speed else None
    angular_limit = max(90, 6 * angular_stats["median"]) if len(gaps) else None
    fast = speed > speed_limit if speed_limit is not None else np.zeros(len(gaps), dtype=bool)
    turns = angular_rate > angular_limit if len(gaps) else np.zeros(0, dtype=bool)
    flags = [
        {
            "from": names[kept[j]],
            "to": names[kept[j + 1]],
            "to_timestamp_s": float(times[kept[j + 1]]),
            "dt_s": float(gaps[j]),
            "missing_between": int(kept[j + 1] - kept[j] - 1),
            "speed_model_units_per_s": float(speed[j]),
            "rotation_deg": float(angles[j]),
            "rotation_deg_per_s": float(angular_rate[j]),
            "fast_translation": bool(fast[j]),
            "fast_rotation": bool(turns[j]),
        }
        for j in np.flatnonzero(fast | turns)
    ]
    result = {
        "expected": len(names),
        "registered": len(kept),
        "coverage": len(kept) / len(names),
        "missing": [names[i] for i in np.flatnonzero(~registered)],
        "timestamp_range_s": [float(times[0]), float(times[-1])],
        "expected_pair_dt_s": summary(np.diff(times)),
        "registered_pair_dt_s": summary(gaps),
        "translation_model_units_per_s": speed_stats,
        "rotation_deg": summary(angles),
        "rotation_deg_per_s": angular_stats,
        "translation_flag_threshold_model_units_per_s": speed_limit,
        "rotation_flag_threshold_deg_per_s": angular_limit,
        "flagged_pairs": flags,
    }
    return result, (times, registered, times[kept[1:]], speed, angular_rate, fast, turns)


def plot(path, title, result, series):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    times, registered, ends, speed, angular_rate, fast, turns = series
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True, layout="constrained")
    axes[0].plot(times[registered], np.ones(registered.sum()), "|", label="Registered")
    axes[0].plot(times[~registered], np.zeros((~registered).sum()), "r|", label="Missing")
    axes[0].set_yticks([0, 1], ["Missing", "Registered"])
    axes[0].set_ylim(-0.4, 1.4)
    for ax, values, flags, label in (
        (axes[1], speed, fast, "Translation\n(model units/s)"),
        (axes[2], angular_rate, turns, "Rotation\n(deg/s)"),
    ):
        ax.plot(ends, values, ".-", markersize=3, linewidth=0.8)
        ax.scatter(ends[flags], values[flags], color="tab:red", s=20, label="Flagged pair")
        if flags.any():
            ax.legend(loc="upper right")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Capture time (s); rates shown at the end of each registered pair")
    fig.suptitle(f"{title} — {result['registered']}/{result['expected']} registered")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def review(part):
    sfm_report = part / "sfm/report.json"
    source = json.loads(sfm_report.read_text())
    frames = json.loads((part / "frames/frames.json").read_text())["frames"]
    names = [f["name"] for f in frames]
    times = np.array([f["timestamp_s"] for f in frames], dtype=float)
    if not names or len(names) != source["frames"] or len(set(names)) != len(names):
        raise ValueError("Expected unique frame names and a frame count matching the SfM report")
    if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError("Expected finite, strictly increasing clip timestamps")
    if not source["blocks"]:
        raise ValueError("SfM report contains no blocks")

    blocks, tracks, series = [], [], []
    for i, block in enumerate(source["blocks"]):
        lo, hi = block["start"], block["end"]
        if not 0 <= lo < hi <= len(names):
            raise ValueError(f"Invalid block_{i} range [{lo}, {hi})")
        model = part / f"sfm/block_{i}/sparse/0"
        track = poses(pycolmap.Reconstruction(model))
        result, samples = block_checks(names[lo:hi], times[lo:hi], track)
        if len(track) != result["registered"] or len(track) != block["registered"]:
            raise ValueError(f"Registration count or frame membership mismatch: {model}")
        blocks.append(
            dict(result, block=i, start=lo, end=hi, model=str(model), plot=f"block_{i}.png")
        )
        tracks.append(track)
        series.append(samples)

    overlaps = []
    for left, right in combinations(blocks, 2):
        lo, hi = max(left["start"], right["start"]), min(left["end"], right["end"])
        if lo < hi:
            i, j = left["block"], right["block"]
            overlap = compare(tracks[i], tracks[j], names[lo:hi])
            overlaps.append(dict(overlap, left=i, right=j, start=lo, end=hi, expected=hi - lo))

    out = part / "independent_review"
    out.mkdir(exist_ok=True)
    for block, samples in zip(blocks, series, strict=True):
        plot(out / block["plot"], f"{part.name} / block_{block['block']}", block, samples)
    report = out / "report.json"
    report.write_text(
        json.dumps(
            {"source": str(sfm_report), "blocks": blocks, "overlaps": overlaps},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", type=Path)
    args = parser.parse_args()
    try:
        print(review(args.part.resolve()))
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"Cannot review {args.part}: {error}\n")
