"""Motion-adaptive sharp-frame extraction.

The frames.json records preserve source indices, selected positions, timestamps,
sharpness and exact output dimensions expected by the camera engine.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from ..camera_config import IngestConfig
from ..camera_contracts import file_stamp, write_atomic, write_text_atomic

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def sharpness(gray):
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    height, width = gray.shape
    dy, dx = max(1, height // 4), max(1, width // 4)
    tiles = [
        laplacian[y : y + dy, x : x + dx].var()
        for y in range(0, height - dy + 1, dy)
        for x in range(0, width - dx + 1, dx)
    ]
    return float(np.percentile(tiles, 75))


def _rotation(path):
    with av.open(str(path)) as container:
        first = next(container.decode(container.streams.video[0]))
        rotation = round(first.rotation)
    if rotation % 90:
        raise ValueError("Only right-angle display rotations are supported")
    return rotation


def _decode(path, long_side, rotation, wanted=None):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        start = stream.start_time or 0
        rate = float(stream.average_rate or stream.guessed_rate or 30)
        for index, frame in enumerate(container.decode(stream)):
            if wanted is not None and index not in wanted:
                continue
            scale = (
                1.0 if long_side is None else min(1.0, long_side / max(frame.width, frame.height))
            )
            rgb = frame.reformat(
                width=max(2, round(frame.width * scale) // 2 * 2),
                height=max(2, round(frame.height * scale) // 2 * 2),
                format="rgb24",
                src_color_range=int(frame.color_range) or None,
            ).to_ndarray()
            seconds = (
                index / rate
                if frame.pts is None or frame.time_base is None
                else float((frame.pts - start) * Fraction(frame.time_base))
            )
            yield index, seconds, np.ascontiguousarray(np.rot90(rgb, k=(rotation // 90) % 4))
            if wanted and index == max(wanted):
                return


def measure_video(path, config):
    rotation = _rotation(path)
    times, sharp, motion = [], [], []
    previous = corners = None
    for index, seconds, rgb in _decode(path, config.analysis_long_side, rotation):
        if index % 200 == 0:
            logging.getLogger(__name__).info(
                "Measuring video motion/sharpness: frame %d (%.1fs)", index, seconds
            )
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        moved = np.nan
        if previous is not None and corners is not None and len(corners) >= 8:
            tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, corners, None)
            good = status.ravel() == 1
            if good.sum() >= 8:
                moved = float(np.median(np.linalg.norm(tracked[good] - corners[good], axis=-1)))
                moved /= float(np.hypot(*gray.shape))
        corners = cv2.goodFeaturesToTrack(gray, 400, 0.01, 8)
        previous = gray
        times.append(seconds)
        sharp.append(sharpness(gray))
        motion.append(moved)
    motion = np.array(motion)
    known = np.isfinite(motion)
    if known.any():
        motion[~known] = np.interp(np.flatnonzero(~known), np.flatnonzero(known), motion[known])
    else:
        motion[:] = 0.0
    return {
        "times": np.array(times),
        "sharpness": np.array(sharp),
        "motion": motion,
        "rotation": np.array(rotation),
    }


def choose_frames(times, sharp, motion, config, step, max_gap_s=None):
    max_gap_s = config.max_gap_s if max_gap_s is None else max_gap_s
    chosen, start, accumulated = [], 0, 0.0
    for index in range(1, len(times) + 1):
        if index < len(times):
            accumulated += motion[index]
        if not (
            index == len(times) or accumulated >= step or times[index] - times[start] >= max_gap_s
        ):
            continue
        piece = np.arange(start, index)
        local = np.median(sharp[max(0, start - 30) : index + 30])
        sharp_enough = piece[sharp[piece] >= config.min_relative_sharpness * local]
        candidates = sharp_enough if len(sharp_enough) else piece
        chosen.append(int(candidates[np.argmax(sharp[candidates])]))
        start, accumulated = index, 0.0
    return chosen


def select_video_frames(measures, config):
    times, sharp, motion = measures["times"], measures["sharpness"], measures["motion"]
    step = config.motion_step
    duration = float(times[-1] - times[0]) if len(times) else 0.0
    max_gap = max(config.max_gap_s, duration / max(config.max_frames - 1, 1))
    while True:
        chosen = choose_frames(times, sharp, motion, config, step, max_gap)
        if len(chosen) <= config.max_frames:
            return chosen, step
        step *= len(chosen) / config.max_frames * 1.05


def _resize(rgb, long_side):
    scale = long_side / max(rgb.shape[:2])
    if scale >= 1:
        return rgb
    return cv2.resize(
        rgb,
        (round(rgb.shape[1] * scale), round(rgb.shape[0] * scale)),
        interpolation=cv2.INTER_AREA,
    )


def _write(path, rgb, quality):
    if not cv2.imwrite(str(path), rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise OSError(f"Could not write {path}")


def ingest(source, output_dir, config=None):
    config = config or IngestConfig()
    logger = logging.getLogger(__name__)
    logger.info("Ingesting %s with motion-adaptive selection", source)
    if config.max_frames < 3 or min(config.max_long_side, config.analysis_long_side) < 4:
        raise ValueError("ingest requires max_frames >= 3 and image sides >= 4")
    if config.motion_step <= 0 or config.max_gap_s <= 0:
        raise ValueError("motion_step and max_gap_s must be positive")
    source, output = Path(source).resolve(), Path(output_dir).resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    stamp = (
        file_stamp(source)
        if source.is_file()
        else {p.name: file_stamp(p) for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
    )
    provenance = {"source": str(source), "stamp": stamp, "config": asdict(config)}
    listing_path, cache_path = output / "frames.json", output / "ingest_inputs.json"
    if listing_path.exists() and cache_path.exists():
        listing = json.loads(listing_path.read_text())
        if json.loads(cache_path.read_text()) == provenance and all(
            (output / "images" / f["name"]).is_file() for f in listing["frames"]
        ):
            return listing
    (output / "images").mkdir(parents=True, exist_ok=True)
    # No stale JPEGs may leak into COLMAP when selection becomes shorter.
    for path in (output / "images").glob("*.jpg"):
        path.unlink()
    frames = []
    if source.is_dir():
        paths = sorted(
            (p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda p: [
                int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", p.name)
            ],
        )
        for position, path in enumerate(paths):
            if position % 100 == 0:
                logger.info("Preparing input image %d/%d", position + 1, len(paths))
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise OSError(f"Unreadable image {path}")
            rgb = _resize(bgr[..., ::-1], config.max_long_side)
            name = f"{position:05d}.jpg"
            _write(output / "images" / name, rgb, config.jpeg_quality)
            gray = cv2.cvtColor(_resize(rgb, config.analysis_long_side), cv2.COLOR_RGB2GRAY)
            frames.append(
                {
                    "name": name,
                    "index": position,
                    "position": position,
                    "timestamp_s": None,
                    "source_name": path.name,
                    "sharpness": sharpness(gray),
                    "width": rgb.shape[1],
                    "height": rgb.shape[0],
                }
            )
        listing = {"source": str(source), "kind": "images", "fps": None, "frames": frames}
    else:
        measures = measure_video(source, config)
        write_atomic(output / "measures.npz", lambda stream: np.savez(stream, **measures))
        chosen, step = select_video_frames(measures, config)
        logger.info(
            "Selected %d of %d decoded frames; writing upright JPEGs",
            len(chosen),
            len(measures["times"]),
        )
        if chosen:
            for index, seconds, rgb in _decode(
                source, config.max_long_side, int(measures["rotation"]), set(chosen)
            ):
                name = f"{len(frames):05d}.jpg"
                _write(output / "images" / name, rgb, config.jpeg_quality)
                frames.append(
                    {
                        "name": name,
                        "index": index,
                        "position": len(frames),
                        "timestamp_s": seconds,
                        "sharpness": float(measures["sharpness"][index]),
                        "width": rgb.shape[1],
                        "height": rgb.shape[0],
                    }
                )
        duration = float(measures["times"][-1]) if len(measures["times"]) else 0.0
        listing = {
            "source": str(source),
            "kind": "video",
            "fps": (len(measures["times"]) - 1) / duration if duration > 0 else None,
            "rotation_deg": int(measures["rotation"]),
            "decoded_frames": len(measures["times"]),
            "motion_step": step,
            "frames": frames,
        }
    if len(frames) < 3:
        raise ValueError(f"Only {len(frames)} usable frames in {source}")
    write_text_atomic(listing_path, json.dumps(listing, indent=2) + "\n")
    write_text_atomic(cache_path, json.dumps(provenance, sort_keys=True) + "\n")
    return listing
