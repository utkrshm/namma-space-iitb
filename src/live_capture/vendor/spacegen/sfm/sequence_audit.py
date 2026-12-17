"""Qualitative and quantitative checks for incremental sequence reconstructions."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np


def _frame_metadata(root: Path) -> dict[tuple[str, str], dict]:
    """Index frame metadata by clip and the exact image name in frames.json."""
    result = {}
    for path in sorted(root.glob("part*/frames/frames.json")):
        data = json.loads(path.read_text())
        rows = data if isinstance(data, list) else data.get("frames", [])
        for position, row in enumerate(rows):
            name = row.get("name", row.get("image", row.get("filename", row.get("path", ""))))
            if name:
                result[(path.parents[1].name, Path(name).name)] = {
                    "position": position,
                    **row,
                    "clip": path.parents[1].name,
                }
    return result


def _image_identity(name: str, metadata: dict[tuple[str, str], dict]) -> dict:
    clip_index, _, filename = name.partition("/")
    clip = f"part{int(clip_index) + 1}" if clip_index.isdigit() else "unknown"
    row = metadata.get((clip, Path(filename or name).name), {})
    return {
        "clip": row.get("clip", clip),
        "frame_id": row.get("index", row.get("frame_id", row.get("id"))),
        "timestamp": row.get("timestamp_s", row.get("timestamp")),
        "image": name,
    }


def _gap_starts(rows, metadata):
    """Break at skipped samples or unusually long intervals in the source sequence."""
    times = {}
    for (clip, _), row in metadata.items():
        timestamp = row.get("timestamp_s", row.get("timestamp"))
        if timestamp is not None:
            times.setdefault(clip, []).append(float(timestamp))
    limits = {}
    for clip, stamps in times.items():
        dt = np.diff(sorted(stamps))
        if np.any(dt > 0):
            limits[clip] = 1.5 * np.median(dt[dt > 0])

    gaps = {}
    for a, b in pairwise(rows):
        clip = b["clip"]
        if a["clip"] != clip:
            continue
        start, end = a["timestamp"], b["timestamp"]
        seconds = None if None in (start, end) else float(end) - float(start)
        i, j = (metadata.get((clip, Path(r["image"]).name), {}).get("position") for r in (a, b))
        missing = None if None in (i, j) else j - i - 1
        if missing != 0 or seconds is None or not 0 < seconds <= limits.get(clip, 0):
            gaps[b["image"]] = {
                "clip": clip,
                "from": start,
                "to": end,
                "seconds": seconds,
                "from_frame": a["frame_id"],
                "to_frame": b["frame_id"],
                "missing_samples": missing,
            }
    return gaps


def _best_pair(left, right):
    """Select two views showing the most identical 3D IDs, not a clip-wide union."""
    return max(
        ((a, b, ids & other) for a, ids in left.items() for b, other in right.items()),
        key=lambda pair: len(pair[2]),
    )


def audit_model(model_path: Path, sequence_root: Path, output: Path) -> dict:
    """Audit one on-disk pycolmap Reconstruction and write plots/JSON report."""
    import cv2
    import pycolmap

    model = pycolmap.Reconstruction(str(model_path))
    metadata = _frame_metadata(sequence_root)
    images = [model.images[key] for key in model.images]
    images = [image for image in images if image.has_pose]
    identities = {im.image_id: _image_identity(im.name, metadata) for im in images}
    images.sort(
        key=lambda image: (
            identities[image.image_id]["clip"],
            float(identities[image.image_id]["timestamp"] or 0),
            image.name,
        )
    )
    gaps = _gap_starts([identities[im.image_id] for im in images], metadata)
    errors = np.asarray([point.error for point in model.points3D.values()], dtype=float)
    pose_rows = []
    speeds_by_clip: dict[str, list[float]] = {}
    speed_by_image = {}
    for previous, current in pairwise(images):
        first = _image_identity(previous.name, metadata)
        second = _image_identity(current.name, metadata)
        if first["clip"] != second["clip"] or current.name in gaps:
            continue
        try:
            elapsed = float(second["timestamp"]) - float(first["timestamp"])
        except (TypeError, ValueError):
            continue
        if elapsed <= 0:
            continue
        speed = float(
            np.linalg.norm(current.projection_center() - previous.projection_center()) / elapsed
        )
        speed_by_image[current.name] = speed
        speeds_by_clip.setdefault(first["clip"], []).append(speed)

    thresholds = {}
    for clip, speeds in speeds_by_clip.items():
        median = float(np.median(speeds))
        mad = float(np.median(np.abs(np.asarray(speeds) - median)))
        thresholds[clip] = max(median * 3.0, median + 4.45 * mad)

    for image in images:
        identity = _image_identity(image.name, metadata)
        speed = speed_by_image.get(image.name)
        pose_rows.append(
            {
                **identity,
                "center_xyz": image.projection_center().tolist(),
                "speed_world_units_per_second": speed,
                "anomalous": bool(
                    speed is not None and speed > thresholds.get(identity["clip"], float("inf"))
                ),
            }
        )

    clip_names = sorted({clip for clip, _ in metadata} | {r["clip"] for r in pose_rows})
    by_clip = {clip: set() for clip in clip_names}
    shared = set()
    observations = {clip: {} for clip in clip_names}
    for point_id, point in model.points3D.items():
        registered = [e.image_id for e in point.track.elements if e.image_id in identities]
        clips = {identities[key]["clip"] for key in registered}
        if len(clips) > 1:
            shared.add(point_id)
            for key in registered:
                observations[identities[key]["clip"]].setdefault(key, set()).add(point_id)
        for clip in clips:
            by_clip.setdefault(clip, set()).add(int(point_id))
    links = []
    for first_index, first in enumerate(clip_names):
        for second in clip_names[first_index + 1 :]:
            common = by_clip[first] & by_clip[second]
            if common:
                links.append(
                    {
                        "clip_a": first,
                        "clip_b": second,
                        "unique_shared_tracks": len(common),
                        "track_ids": sorted(common),
                    }
                )
    links.sort(key=lambda row: row["unique_shared_tracks"], reverse=True)

    # COLMAP world is arbitrary; estimate vertical from the median camera up direction.
    up = (
        np.median(
            np.asarray([-image.cam_from_world().rotation.matrix().T[:, 1] for image in images]),
            axis=0,
        )
        if images
        else np.array([0.0, 1.0, 0.0])
    )
    up /= max(np.linalg.norm(up), 1e-12)
    right = np.cross(up, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(up, np.array([1.0, 0.0, 0.0]))
    right /= np.linalg.norm(right)
    forward = np.cross(right, up)
    points = np.asarray(
        [
            point.xyz
            for point in model.points3D.values()
            if point.error <= 2.0 and len(point.track.elements) >= 3
        ],
        dtype=float,
    )

    output.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 7))
    if len(points):
        projected = np.column_stack((points @ right, points @ forward))
        axis.scatter(projected[:, 0], projected[:, 1], s=1, alpha=0.2, label="filtered landmarks")
    for clip in clip_names:
        centers = []
        for row in pose_rows:
            if row["clip"] != clip:
                continue
            if row["image"] in gaps:
                centers.append([np.nan] * 3)
            centers.append(row["center_xyz"])
        if centers:
            axis.plot(centers @ right, centers @ forward, "-o", ms=3, label=clip)
    axis.set(
        xlabel="gravity-relative right (model units)",
        ylabel="gravity-relative forward (model units)",
        title="Top-down sequence audit (vertical estimated from cameras)",
    )
    axis.axis("equal")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "topdown.png", dpi=150)
    plt.close(figure)

    overlays = []
    for link in links[:5]:
        a, b, common = _best_pair(observations[link["clip_a"]], observations[link["clip_b"]])
        panels = []
        for key in (a, b):
            image = model.images[key]
            identity = identities[key]
            image_path = (
                sequence_root / identity["clip"] / "frames" / "images" / Path(image.name).name
            )
            canvas = cv2.imread(str(image_path))
            if canvas is None:
                break
            for observation in image.points2D:
                if observation.has_point3D() and observation.point3D_id in common:
                    color = tuple(
                        int(x)
                        for x in np.random.default_rng(observation.point3D_id).integers(80, 256, 3)
                    )
                    cv2.circle(canvas, tuple(np.rint(observation.xy).astype(int)), 4, color, 2)
            label = (
                f"{identity['clip']} frame {identity['frame_id']} "
                f"t={identity['timestamp']} s | {len(common)} shared IDs"
            )
            canvas = cv2.copyMakeBorder(canvas, 38, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(canvas, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            panels.append(canvas)
        if len(panels) == 2:
            dest = output / "overlays" / f"{link['clip_a']}_{a}_{link['clip_b']}_{b}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            height = max(panel.shape[0] for panel in panels)
            pair = np.hstack(
                [
                    cv2.copyMakeBorder(panel, 0, height - panel.shape[0], 0, 0, cv2.BORDER_CONSTANT)
                    for panel in panels
                ]
            )
            if not cv2.imwrite(str(dest), pair):
                raise OSError(f"Could not write {dest}")
            overlays.append(
                {
                    "images": [identities[a], identities[b]],
                    "shared_observations": len(common),
                    "track_ids": sorted(common),
                    "path": str(dest),
                }
            )

    report = {
        "model": str(model_path),
        "registered_images": len(images),
        "landmarks": len(model.points3D),
        "reprojection_error_median_px": float(np.median(errors)) if len(errors) else None,
        "clip_coverage": {
            clip: sum(row["clip"] == clip for row in pose_rows) for clip in clip_names
        },
        "unique_registered_tracks": {clip: len(ids) for clip, ids in by_clip.items()},
        "unique_cross_clip_tracks": len(shared),
        "missing_temporal_gaps": list(gaps.values()),
        "speed_thresholds": thresholds,
        "poses": pose_rows,
        "anomalous_poses": [row for row in pose_rows if row["anomalous"]],
        "clip_links": links,
        "gravity_up_world": up.tolist(),
        "filtered_landmarks": len(points),
        "overlays": overlays,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def discover_models(root: Path) -> list[Path]:
    """Find saved models beneath recovery snapshot or mapping snapshot folders."""
    return sorted(
        path.parent
        for base in (
            root / "recovery" / "joint-02" / "snapshots",
            root / "recovery" / "mapping" / "snapshots",
        )
        if base.is_dir()
        for path in base.rglob("cameras.bin")
    )
