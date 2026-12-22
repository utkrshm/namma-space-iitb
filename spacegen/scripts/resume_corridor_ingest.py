"""Repair missing selected frames in a corridor ingest without repeating analysis.

    uv run --no-sync python scripts/resume_corridor_ingest.py VIDEO FRAMES_DIR

FRAMES_DIR contains measures.npz and images/. The script only decodes from the first
missing selected frame onward; frames.json is published only after every JPEG validates.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from spacegen.config import IngestConfig
from spacegen.contracts import write_text_atomic
from spacegen.ingest import _plot_selection, _resize, _upright, enhance_frame, select_video_frames


def valid_jpeg(path: Path) -> tuple[bool, tuple[int, int] | None]:
    try:
        data = path.read_bytes()
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if (
            image is None
            or len(data) < 4
            or not data.startswith(b"\xff\xd8")
            or not data.endswith(b"\xff\xd9")
        ):
            return False, None
        return True, (int(image.shape[1]), int(image.shape[0]))
    except OSError:
        return False, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("--max-frames", type=int, default=1200)
    parser.add_argument("--max-gap", type=float, default=0.75)
    parser.add_argument("--motion-step", type=float, default=0.035)
    parser.add_argument("--max-long-side", type=int, default=1920)
    parser.add_argument("--enhancement", choices=("clahe", "clahe_dark"), default="clahe")
    args = parser.parse_args()

    started = time.monotonic()
    video = args.video.resolve()
    output = args.frames_dir.resolve()
    images = output / "images"
    if not video.is_file() or not (output / "measures.npz").is_file():
        parser.error("video and frames_dir/measures.npz must exist")
    images.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    config = IngestConfig(
        enhancement=args.enhancement,
        max_frames=args.max_frames,
        max_gap_s=args.max_gap,
        motion_step=args.motion_step,
        max_long_side=args.max_long_side,
    )

    with np.load(output / "measures.npz") as archive:
        measures = {key: archive[key].copy() for key in archive.files}
    chosen, step = select_video_frames(measures, config)
    rotation = int(measures["rotation"])
    records = []
    missing = []
    for position, index in enumerate(chosen):
        name = f"{position:05d}.jpg"
        path = images / name
        good, dimensions = valid_jpeg(path)
        if good:
            rgb_size = dimensions
        else:
            missing.append((position, index, path))
            rgb_size = None
        records.append(
            {
                "name": name,
                "index": index,
                "position": position,
                "timestamp_s": float(measures["times"][index]),
                "sharpness": float(measures["sharpness"][index]),
                "width": rgb_size[0] if rgb_size else None,
                "height": rgb_size[1] if rgb_size else None,
            }
        )

    print(f"Selected {len(chosen)} frames; {len(missing)} need decoding", flush=True)
    if missing:
        _, first_index, _ = missing[0]
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            stream.thread_count = max(1, min(4, os.cpu_count() or 1))
            start_pts = stream.start_time or 0
            time_base = Fraction(stream.time_base)
            target_pts = {
                index: start_pts + round(Fraction(str(float(measures["times"][index]))) / time_base)
                for _, index, _ in missing
            }
            container.seek(target_pts[first_index], stream=stream, backward=True, any_frame=False)
            by_pts = {
                pts: (position, index, path)
                for (position, index, path), pts in zip(missing, target_pts.values(), strict=True)
            }
            done = set()
            for frame in container.decode(stream):
                if frame.pts is None or frame.pts not in by_pts:
                    continue
                position, index, path = by_pts[frame.pts]
                expected = float(measures["times"][index])
                actual = float((frame.pts - start_pts) * time_base)
                if abs(actual - expected) > max(float(time_base) * 1.1, 1e-5):
                    raise RuntimeError(
                        f"PTS mismatch for selected index {index}: {actual} != {expected}"
                    )
                scale = min(1.0, config.max_long_side / max(frame.width, frame.height))
                rgb = frame.reformat(
                    width=round(frame.width * scale) // 2 * 2,
                    height=round(frame.height * scale) // 2 * 2,
                    format="rgb24",
                    src_color_range=int(frame.color_range) or None,
                ).to_ndarray()
                rgb = _resize(_upright(rgb, rotation), config.max_long_side)
                rgb = enhance_frame(rgb, config.enhancement)
                temporary = path.with_name(path.stem + ".tmp.jpg")
                if not cv2.imwrite(
                    str(temporary),
                    rgb[..., ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality],
                ):
                    raise OSError(f"Could not write {temporary}")
                os.replace(temporary, path)
                good, size = valid_jpeg(path)
                if not good:
                    raise OSError(f"Written JPEG failed validation: {path}")
                records[position]["width"], records[position]["height"] = size
                done.add(index)
                print(f"Recovered {len(done)}/{len(missing)} (source frame {index})", flush=True)
                if len(done) == len(missing):
                    break
            if len(done) != len(missing):
                raise RuntimeError(f"Decoded {len(done)} of {len(missing)} missing selected frames")

    invalid = [record["name"] for record in records if not valid_jpeg(images / record["name"])[0]]
    if invalid:
        raise RuntimeError(f"Missing or invalid selected JPEGs: {invalid[:10]}")
    duration = float(measures["times"][-1]) if len(measures["times"]) else 0.0
    listing = {
        "source": str(video),
        "kind": "video",
        "fps": (len(measures["times"]) - 1) / duration if duration > 0 else None,
        "rotation_deg": rotation,
        "decoded_frames": len(measures["times"]),
        "motion_step": step,
        "enhancement": config.enhancement,
        "frames": records,
    }
    _plot_selection(measures, chosen, output / "selection.png")
    write_text_atomic(output / "frames.json", json.dumps(listing, indent=1) + "\n")
    print(f"Complete: {len(records)} frames, {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
