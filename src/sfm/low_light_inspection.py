"""Frame-by-frame registration evidence and representative matched-image panels."""

import csv
import json
from pathlib import Path

import cv2

from ..preprocessing.low_light import LOW_LIGHT_METHODS


def inspect_benchmark(capture: Path, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = json.loads((capture / "frames.json").read_text())["frames"]
    names = [f["name"] for f in frames]
    timestamps = [f["timestamp_s"] for f in frames]
    results = {
        m: json.loads((output / m / "full_gpu" / "result.json").read_text())
        for m in LOW_LIGHT_METHODS
    }
    poses = {m: results[m]["poses"] for m in LOW_LIGHT_METHODS}
    dark = sorted(frames, key=lambda f: f["median_luma"])[: len(frames) // 4]
    dark_names = {f["name"] for f in dark}
    registered = {m: set(p) for m, p in poses.items()}
    merged = {
        m: set(json.loads(path.read_text()))
        if (path := output / m / "merged_poses.json").exists()
        else None
        for m in LOW_LIGHT_METHODS
    }

    with (output / "frames.csv").open("w", newline="") as file:
        fields = ["name", "pts", "timestamp_s", "median_luma", "darkest_quartile"]
        metrics = ["registered", "keypoints", "observations", "merged_registered"]
        writer = csv.DictWriter(
            file, fields + [f"{m}_{k}" for m in LOW_LIGHT_METHODS for k in metrics]
        )
        writer.writeheader()
        for frame in frames:
            name = frame["name"]
            row = {k: frame[k] for k in fields[:-1]}
            row["darkest_quartile"] = name in dark_names
            for method in LOW_LIGHT_METHODS:
                row[f"{method}_registered"] = name in registered[method]
                row[f"{method}_keypoints"] = results[method]["keypoints"].get(name)
                row[f"{method}_observations"] = poses[method].get(name, {}).get("observations")
                row[f"{method}_merged_registered"] = (
                    None if merged[method] is None else name in merged[method]
                )
            writer.writerow(row)

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 4), layout="constrained")
    axes[0].plot(timestamps, [f["median_luma"] for f in frames], c="0.25", linewidth=1)
    axes[0].axhline(
        dark[-1]["median_luma"], c="0.55", linestyle="--", label="Darkest quartile cutoff"
    )
    axes[0].legend()
    axes[0].set_ylabel("Median luma [0–255]")
    for i, (m, color) in enumerate(zip(LOW_LIGHT_METHODS, ("#555555", "#127b8c", "#7d3eb5"))):
        axes[1].scatter(timestamps, [i] * len(names), marker="|", s=70, color="0.88")
        good = [t for t, name in zip(timestamps, names) if name in poses[m]]
        axes[1].scatter(good, [i] * len(good), marker="|", s=70, color=color)
    axes[1].set_yticks(range(3), LOW_LIGHT_METHODS)
    axes[1].set_xlabel("Video timestamp (s)")
    axes[1].set_title("Frames registered in the largest full-GPU reconstruction (colored)")
    fig.savefig(output / "registration.png", dpi=140)
    plt.close(fig)

    # Show the darkest example, then a changed outcome (gain first, then loss), then
    # an unchanged registration if available. The same source frame fills each row.
    examples = [("Darkest frame", dark[0])]
    for label, candidates in (
        ("Gained a pose", (registered["gamma"] | registered["clahe"]) - registered["original"]),
        ("Lost a pose", registered["original"] - (registered["gamma"] & registered["clahe"])),
        ("All registered", set.intersection(*registered.values())),
    ):
        example = next(
            (f for f in dark if f["name"] in candidates and f not in [x[1] for x in examples]), None
        )
        if example is not None:
            examples.append((label, example))
    fig, axes = plt.subplots(
        len(examples), 3, figsize=(8, 3.8 * len(examples)), squeeze=False, layout="constrained"
    )
    for row, (label, frame) in zip(axes, examples):
        name = frame["name"]
        for ax, method in zip(row, LOW_LIGHT_METHODS):
            image = cv2.imread(str(capture / method / name))
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            pose = "registered" if name in poses[method] else "no pose"
            ax.set_title(f"{method} — {pose}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(
            f"{label}\n{name} at {frame['timestamp_s']:.2f} s\nLuma {frame['median_luma']:g}",
            fontsize=9,
        )
    fig.savefig(output / "comparison.jpg", dpi=135)
    plt.close(fig)
