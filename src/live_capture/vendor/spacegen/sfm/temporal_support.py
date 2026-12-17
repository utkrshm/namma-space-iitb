"""Check temporal links in a registered sequence; never realign unsupported segments."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pycolmap

from .sequence_audit import _frame_metadata, _image_identity


@dataclass(frozen=True)
class Limits:
    max_excursion: int = 3
    max_bridge_s: float = 2.0
    max_error_px: float = 2.0
    min_shared: int = 20
    min_bridge: int = 50
    min_overlap: float = 0.1
    speed_factor: float = 5.0
    max_turn_deg: float = 60.0

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError("Limits must be finite and positive")
        if self.min_bridge < self.min_shared or self.min_overlap > 1:
            raise ValueError("Invalid bridge support thresholds")


@dataclass
class View:
    image_id: int
    frame_id: int
    name: str
    source_id: int
    position: int
    time: float
    center: np.ndarray
    rotation: np.ndarray
    tracks: set[int]
    reliable: set[int]

    def record(self):
        return {
            "image_id": self.image_id,
            "colmap_frame_id": self.frame_id,
            "image": self.name,
            "source_id": self.source_id,
            "position": self.position,
            "timestamp_s": self.time,
            "unique_tracks": len(self.tracks),
            "reliable_tracks": len(self.reliable),
        }


def _views(model, metadata, limits):
    reliable = {k for k, p in model.points3D.items() if 0 <= p.error <= limits.max_error_px}
    clips = defaultdict(list)
    for key in model.reg_image_ids():
        image = model.images[key]
        identity = _image_identity(image.name, metadata)
        clip = identity["clip"]
        if identity["frame_id"] is None or identity["timestamp"] is None:
            raise ValueError(f"Missing source index or timestamp for {image.name}")
        position = metadata[clip, Path(image.name).name]["position"]
        ids = {p.point3D_id for p in image.points2D if p.has_point3D()}
        clips[clip].append(
            View(
                key,
                image.frame_id,
                image.name,
                int(identity["frame_id"]),
                int(position),
                float(identity["timestamp"]),
                image.projection_center(),
                image.cam_from_world().rotation.matrix(),
                ids,
                ids & reliable,
            )
        )

    for clip, views in clips.items():
        views.sort(key=lambda v: v.position)
        if not all(np.isfinite(v.time) for v in views) or any(
            a.time >= b.time or a.position == b.position for a, b in pairwise(views)
        ):
            raise ValueError(f"Ambiguous temporal order in {clip}")
    return clips


def _link(a: View, b: View, limits: Limits) -> dict:
    dt = b.time - a.time
    distance = float(np.linalg.norm(b.center - a.center))
    cosine = (np.trace(b.rotation @ a.rotation.T) - 1) / 2
    shared = len(a.reliable & b.reliable)
    return {
        "from": a.source_id,
        "to": b.source_id,
        "dt_s": dt,
        "distance": distance,
        "speed": distance / dt,
        "rotation_deg": float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
        "shared": len(a.tracks & b.tracks),
        "reliable_shared": shared,
        "overlap": shared / max(1, min(len(a.reliable), len(b.reliable))),
        "weak": shared < limits.min_shared,
    }


def _motion_bad(link, speed_limit, limits):
    return (speed_limit is not None and link["speed"] > speed_limit) or (
        link["rotation_deg"] > limits.max_turn_deg
    )


def analyze_clip(views: list[View], limits: Limits) -> dict:
    """Use model units/s within one clip, calibrated on supported consecutive samples."""
    links = [_link(a, b, limits) for a, b in pairwise(views)]
    baseline = [
        link["speed"]
        for a, b, link in zip(views[:-1], views[1:], links, strict=True)
        if b.position == a.position + 1 and not link["weak"] and link["dt_s"] <= limits.max_bridge_s
    ]
    speed_limit = float(np.median(baseline)) * limits.speed_factor if baseline else None
    for link in links:
        link["jump"] = _motion_bad(link, speed_limit, limits)
    return {"speed_limit": speed_limit, "views": [v.record() for v in views], "links": links}


def excursions(views: list[View], analysis: dict, limits: Limits) -> list[dict]:
    """Require two unsupported jumps and a directly observed, plausible bypass."""
    links = analysis["links"]
    found = []
    left = 0
    while left < len(links):
        entry = links[left]
        left += 1
        if not (entry["weak"] and entry["jump"]):
            continue
        for right in range(left, min(len(links), left + limits.max_excursion)):
            exit_link = links[right]
            if not exit_link["weak"]:
                continue
            a, b = views[left - 1], views[right + 1]
            bridge = _link(a, b, limits)
            if (
                exit_link["jump"]
                and b.position - a.position == right - left + 2
                and bridge["dt_s"] <= limits.max_bridge_s
                and bridge["reliable_shared"] >= limits.min_bridge
                and bridge["overlap"] >= limits.min_overlap
                and not _motion_bad(bridge, analysis["speed_limit"], limits)
            ):
                found.append(
                    {
                        "entry": entry,
                        "exit": exit_link,
                        "bridge": bridge,
                        "removed": [v.record() for v in views[left : right + 1]],
                    }
                )
                left = right + 1
            # Do not span an additional unsupported boundary inside an excursion.
            break
    return found


def _counts(model):
    return {
        "registered": model.num_reg_images(),
        "landmarks": model.num_points3D(),
        "observations": model.compute_num_observations(),
    }


def filter_model(source: Path, root: Path, output: Path, limits: Limits | None = None) -> dict:
    """Read clip-indexed images and part*/frames/frames.json; write model/ and report.json."""
    limits = limits or Limits()
    destination = output / "model"
    if destination.resolve() == source.resolve():
        raise ValueError("Cannot overwrite input model")
    metadata = _frame_metadata(root)
    model = pycolmap.Reconstruction(str(source))
    if not model.is_valid() or not model.num_reg_images():
        raise ValueError("Expected a valid registered model")
    if model.num_reg_frames() != model.num_reg_images():
        raise ValueError("Filtering requires one registered image per frame")

    report = {
        "source": str(source.resolve()),
        "limits": asdict(limits),
        "before": _counts(model),
        "clips": {},
    }
    expected = set(model.reg_image_ids())
    for clip, views in _views(model, metadata, limits).items():
        before = analyze_clip(views, limits)
        events = excursions(views, before, limits)
        report["clips"][clip] = {"before": before, "excursions": events}
        for event in events:
            for row in event["removed"]:
                model.deregister_frame(row["colmap_frame_id"])
                expected.remove(row["image_id"])

    destination.mkdir(parents=True, exist_ok=True)
    model.write_binary(str(destination))
    del model, views
    saved = pycolmap.Reconstruction(str(destination))
    if not saved.is_valid() or set(saved.reg_image_ids()) != expected:
        raise RuntimeError("Saved reconstruction failed validation")
    report["after"] = _counts(saved)
    for clip, views in _views(saved, metadata, limits).items():
        after = analyze_clip(views, limits)
        record = report["clips"][clip]
        record["after"] = after
        record["kept_source_ids"] = [v.source_id for v in views]
        record["breaks"] = [link for link in after["links"] if link["weak"]]

    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
