"""PocketTrack ingest. Poses and their coordinate convention remain as supplied.

Video frames and track rows are paired by index provisionally, not synchronized.
Intrinsics assume the supplied calibration describes the decoded video raster; zoom
is recorded but not applied because its calibration semantics are unspecified.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from ..camera_contracts import file_stamp, write_text_atomic
from .frames import _decode, _rotation, _write, sharpness


@dataclass(frozen=True)
class PocketTrackOptions:
    translation_step: float = 0.12
    angle_step_deg: float = 8.0
    allow_weak: bool = True
    allow_lost: bool = False
    clahe_contrast_threshold: float = 45.0
    clahe_luma_threshold: float = 75.0

    def __post_init__(self):
        for name in (
            "translation_step",
            "angle_step_deg",
            "clahe_contrast_threshold",
            "clahe_luma_threshold",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"PocketTrack {name} must be finite")
            if value < 0 or (name in ("translation_step", "angle_step_deg") and value == 0):
                raise ValueError(
                    f"PocketTrack {name} must be nonnegative (motion must be positive)"
                )
        if type(self.allow_weak) is not bool or type(self.allow_lost) is not bool:
            raise ValueError("PocketTrack admission settings must be boolean")


def is_pockettrack(source):
    source = Path(source)
    return source.is_dir() and all(
        (source / name).is_file() for name in ("track.json", "meta.json")
    )


VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
DISTORTION_KEYS = {"k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2", "s1", "s2", "s3", "s4"}


def _distortion(camera):
    """Reject explicit unsupported distortion; retain supplied zero coefficients unchanged."""
    fields = {
        key: value
        for key, value in camera.items()
        if key.lower() in DISTORTION_KEYS
        or "distortion" in key.lower()
        or key.lower() in ("distcoeffs", "dist_coeffs")
    }

    def is_zero(value):
        if isinstance(value, dict):
            return all(is_zero(item) for item in value.values())
        if isinstance(value, list):
            return all(is_zero(item) for item in value)
        return type(value) in (int, float) and math.isfinite(value) and value == 0

    for key, value in fields.items():
        if not is_zero(value):
            raise ValueError(f"unsupported distortion metadata in camera.{key}")
    return fields


def _video_path(source, track):
    videos = sorted(
        p for p in source.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
    )
    if len(videos) != 1:
        raise ValueError(f"PocketTrack requires exactly one video file, found {len(videos)}")
    reference = track.get("video", {}).get("file")
    if reference is not None and reference != videos[0].name:
        raise ValueError(
            f"PocketTrack video reference {reference!r} does not match {videos[0].name!r}"
        )
    return videos[0]


def _pose_delta(a, b):
    """Pose differences in supplied translation units and degrees; quaternion is xyzw."""
    p, q = np.asarray(a[1:4], dtype=float), np.asarray(a[4:8], dtype=float)
    r, s = np.asarray(b[1:4], dtype=float), np.asarray(b[4:8], dtype=float)
    norm = np.linalg.norm(q) * np.linalg.norm(s)
    if not np.isfinite(np.r_[p, q, r, s]).all() or norm < 1e-12:
        return 0.0, 0.0
    return float(np.linalg.norm(p - r)), math.degrees(
        2 * math.acos(np.clip(abs(q @ s) / norm, 0, 1))
    )


def _intrinsics(camera, source_size, output_size, rotation):
    """Transform calibration using actual resize dimensions and np.rot90 pixel mapping."""
    width, height = source_size
    out_w, out_h = output_size
    k = (rotation // 90) % 4
    resized_w, resized_h = (out_h, out_w) if k % 2 else (out_w, out_h)
    sx, sy = resized_w / width, resized_h / height
    fx, fy = camera["fx"] * sx, camera["fy"] * sy
    cx, cy = (camera["cx"] + 0.5) * sx - 0.5, (camera["cy"] + 0.5) * sy - 0.5
    if k == 1:
        fx, fy, cx, cy = fy, fx, cy, resized_w - 1 - cx
    elif k == 2:
        cx, cy = resized_w - 1 - cx, resized_h - 1 - cy
    elif k == 3:
        fx, fy, cx, cy = fy, fx, resized_h - 1 - cy, cx
    return dict(fx=fx, fy=fy, cx=cx, cy=cy)


def _select(times, sharp, flow, rows, codes, config, options):
    chosen, candidates = [], []
    start = 0
    accumulated = 0.0
    previous = None

    def flush():
        if candidates:
            values = np.array([sharp[i] for i in candidates])
            threshold = config.min_relative_sharpness * float(np.median(values))
            eligible = [i for i in candidates if sharp[i] >= threshold]
            chosen.append(max(eligible, key=lambda i: sharp[i]))
            candidates.clear()

    for i in range(len(times)):
        row = rows[i] if i < len(rows) else None
        status = str(codes.get(str(row[8]), "unknown")).lower() if row else "unknown"
        admitted = (
            status == "good"
            or (status == "weak" and options.allow_weak)
            or (status == "lost" and options.allow_lost)
        )
        # Never bridge pose increments across lost/unknown samples.
        valid_pose = row is not None and status in ("good", "weak")
        translation, angle = (
            _pose_delta(previous, row) if previous is not None and valid_pose else (0, 0)
        )
        previous = row if valid_pose else None
        accumulated += max(
            float(flow[i]) / config.motion_step,
            translation / options.translation_step,
            angle / options.angle_step_deg,
        )
        if candidates and (accumulated >= 1 or times[i] - times[start] >= config.max_gap_s):
            flush()
            start, accumulated = i, 0.0
        if admitted:
            if not candidates:
                start = i
            candidates.append(i)
    flush()
    return chosen


def ingest_pockettrack(
    source, output_dir, config, options=None, *, logger=None, max_source_frames=None
):
    """Extract selected original and feature images, with provisional raw track metadata."""
    options = options or PocketTrackOptions()
    if max_source_frames is not None and (
        type(max_source_frames) is not int or max_source_frames < 1
    ):
        raise ValueError("max_source_frames must be a positive integer")
    logger = logger or logging.getLogger(__name__)
    source, output = Path(source).resolve(), Path(output_dir).resolve()
    if not is_pockettrack(source):
        raise ValueError(f"Not a PocketTrack directory: {source}")
    track = json.loads((source / "track.json").read_text())
    meta = json.loads((source / "meta.json").read_text())
    layout = track.get("frame_layout")
    if layout != ["t", "px", "py", "pz", "qx", "qy", "qz", "qw", "tracking", "zoom"]:
        raise ValueError("Unsupported PocketTrack frame layout")
    rows, codes = track["frames"], track.get("tracking_codes", {})
    if any(len(row) != len(layout) for row in rows):
        raise ValueError("Invalid PocketTrack frame row")
    camera = track["camera"]
    distortion = _distortion(camera)
    video = _video_path(source, track)
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        source_size = (stream.codec_context.width, stream.codec_context.height)
    for label, dimensions in (("track.video", track.get("video", {})), ("meta", meta)):
        for key, actual in zip(("width", "height"), source_size, strict=True):
            if key in dimensions and dimensions[key] != actual:
                raise ValueError(
                    f"{label}.{key}={dimensions[key]} does not match decoded video {actual}"
                )
    nonunit_zoom = any(not math.isclose(row[9], 1.0, rel_tol=1e-6, abs_tol=1e-6) for row in rows)
    if nonunit_zoom:
        logger.warning(
            "Non-unit zoom present; intrinsics do not account for zoom and are unverified"
        )
    rotation = _rotation(video)
    times, sharp, flow = [], [], []
    previous = corners = None
    decoded = _decode(video, config.analysis_long_side, rotation)
    if max_source_frames is not None:
        decoded = itertools.islice(decoded, max_source_frames)
    for index, seconds, rgb in decoded:
        if index % 200 == 0:
            logger.info("Measuring PocketTrack frame %d", index)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        moved = 0.0
        if previous is not None and corners is not None and len(corners) >= 8:
            tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, corners, None)
            if tracked is not None and status is not None:
                good = status.ravel() == 1
                if good.sum() >= 8:
                    moved = float(
                        np.median(np.linalg.norm(tracked[good] - corners[good], axis=-1))
                    ) / np.hypot(*gray.shape)
        corners = cv2.goodFeaturesToTrack(gray, 400, 0.01, 8)
        previous = gray
        times.append(seconds)
        sharp.append(sharpness(gray))
        flow.append(moved)
    bounded = max_source_frames is not None and len(times) == max_source_frames
    if (not bounded and len(times) != len(rows)) or len(times) > len(rows):
        raise ValueError(
            f"PocketTrack track/video frame count mismatch: {len(rows)} vs {len(times)}"
        )
    logger.info("Measured %d frames%s", len(times), " (bounded prefix)" if bounded else "")
    chosen = _select(times, sharp, flow, rows, codes, config, options)
    logger.info("Selected %d PocketTrack frames", len(chosen))
    if len(chosen) < 3:
        raise ValueError(f"Only {len(chosen)} usable PocketTrack frames in {source}")

    for dirname in ("images", "features_images"):
        (output / dirname).mkdir(parents=True, exist_ok=True)
        for path in (output / dirname).glob("*.jpg"):
            path.unlink()
    frames = []
    wanted = set(chosen)
    # Sequential decode preserves frame indices; convert only selected frames to RGB.
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for index, frame in enumerate(container.decode(stream)):
            if index not in wanted:
                continue
            if (frame.width, frame.height) != source_size:
                raise ValueError("Video dimensions changed during decoding")
            if len(frames) % 200 == 0:
                logger.info("Writing PocketTrack frame %d/%d", len(frames) + 1, len(chosen))
            scale = min(1.0, config.max_long_side / max(frame.width, frame.height))
            width = max(2, round(frame.width * scale) // 2 * 2)
            height = max(2, round(frame.height * scale) // 2 * 2)
            rgb = frame.reformat(
                width=width,
                height=height,
                format="rgb24",
                src_color_range=int(frame.color_range) or None,
            ).to_ndarray()
            rgb = np.ascontiguousarray(np.rot90(rgb, k=(rotation // 90) % 4))
            name = f"{len(frames):05d}.jpg"
            _write(output / "images" / name, rgb, config.jpeg_quality)
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            luma = lab[:, :, 0]
            luma_median = float(np.median(luma))
            luma_contrast = float(np.percentile(luma, 95) - np.percentile(luma, 5))
            enhanced = luma_contrast < options.clahe_contrast_threshold or (
                luma_median < options.clahe_luma_threshold
            )
            if enhanced:
                lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
                    lab[:, :, 0]
                )
                feature = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            else:
                feature = rgb
            _write(output / "features_images" / name, feature, config.jpeg_quality)
            row = rows[index]
            tb = Fraction(frame.time_base) if frame.time_base is not None else None
            frames.append(
                {
                    "name": name,
                    "index": index,
                    "source_frame_id": index,
                    "position": len(frames),
                    "timestamp_s": times[index],
                    "video_pts": frame.pts,
                    "video_time_base": [tb.numerator, tb.denominator] if tb else None,
                    "track_t": row[0],
                    "translation": row[1:4],
                    "quaternion_xyzw": row[4:8],
                    "tracking": row[8],
                    "tracking_status": codes.get(str(row[8]), "unknown"),
                    "zoom": row[9],
                    "intrinsics_zoom_unverified": not math.isclose(
                        row[9], 1.0, rel_tol=1e-6, abs_tol=1e-6
                    ),
                    "pairing": "index_provisional",
                    "sharpness": sharp[index],
                    "optical_flow": flow[index],
                    "width": rgb.shape[1],
                    "height": rgb.shape[0],
                    "intrinsics": {
                        **_intrinsics(
                            camera,
                            (frame.width, frame.height),
                            (rgb.shape[1], rgb.shape[0]),
                            rotation,
                        ),
                        **distortion,
                    },
                    "clahe_applied": enhanced,
                    "clahe_luma_median": luma_median,
                    "clahe_luma_contrast": luma_contrast,
                }
            )
            if index == chosen[-1]:
                break
    listing = {
        "source": str(source),
        "kind": "pockettrack",
        "fps": None,
        "rotation_deg": rotation,
        "decoded_frames": len(times),
        "frame_count_verified": not bounded,
        "bounded_prefix": bounded,
        "track_frames": len(rows),
        "video_file": video.name,
        "source_width": source_size[0],
        "source_height": source_size[1],
        "nonunit_zoom_present": nonunit_zoom,
        "pairing": "index_provisional",
        "pose_convention": "as supplied; transform direction not assumed",
        "coordinates": track.get("coordinates"),
        "anchor_world": track.get("anchor_world"),
        "camera": camera,
        "calibration_assumptions": (
            "camera intrinsics refer to decoded raster; zoom not applied; unverified"
        ),
        "meta": meta,
        "frames": frames,
    }
    provenance = {
        "source": str(source),
        "files": {
            name: file_stamp(source / name) for name in ("track.json", "meta.json", video.name)
        },
        "config": asdict(config),
        "options": asdict(options),
        "max_source_frames": max_source_frames,
    }
    write_text_atomic(output / "frames.json", json.dumps(listing, indent=2) + "\n")
    write_text_atomic(output / "ingest_inputs.json", json.dumps(provenance, indent=2) + "\n")
    return listing
