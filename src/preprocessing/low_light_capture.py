"""Freeze one ordered set of video frames and export matched preprocessing variants."""

import json
from pathlib import Path

import av
import cv2
import numpy as np

from .low_light import LOW_LIGHT_METHODS, enhance_low_light


def prepare_capture(video: Path, output: Path, start: float, end: float, step: float) -> None:
    """Choose the sharpest of up to four samples per time bucket, before enhancement."""
    if not 0 <= start < end or step <= 0:
        raise ValueError("Expected 0 <= start < end and a positive frame interval")

    output.mkdir(parents=True, exist_ok=False)
    for method in LOW_LIGHT_METHODS:
        (output / method).mkdir()

    records, best = [], None

    def save(sample):
        sharpness, pts, seconds, rotation, image = sample
        name = f"{len(records):05d}.png"
        median = float(np.median(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)))
        for method in LOW_LIGHT_METHODS:
            target = output / method / name
            if not cv2.imwrite(str(target), enhance_low_light(image, method)):
                raise OSError(f"Could not write {target}")
        records.append(
            {
                "name": name,
                "pts": pts,
                "timestamp_s": seconds,
                "rotation_deg": rotation,
                "sharpness": sharpness,
                "median_luma": median,
            }
        )

    bucket, last_sample = -1, -1
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = 8
        origin = stream.start_time or 0
        container.seek(origin + int(start / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            seconds = float((frame.pts - origin) * stream.time_base)
            if seconds < start:
                continue
            if seconds >= end:
                break
            sample_id = int(4 * (seconds - start) / step)
            if sample_id == last_sample:
                continue
            last_sample = sample_id
            if bucket != sample_id // 4:
                if best is not None:
                    save(best)
                bucket, best = sample_id // 4, None

            scale = min(1.0, 1280 / max(frame.width, frame.height))
            image = frame.reformat(
                width=round(frame.width * scale) // 2 * 2,
                height=round(frame.height * scale) // 2 * 2,
                format="bgr24",
                src_color_range=int(frame.color_range) or None,
            ).to_ndarray()
            gray = cv2.cvtColor(cv2.resize(image, (320, 180)), cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            if best is None or sharpness > best[0]:
                rotation = round(frame.rotation)
                if rotation % 90:
                    raise ValueError("Only right-angle display rotations are supported")
                best = (
                    sharpness,
                    frame.pts,
                    seconds,
                    rotation,
                    np.ascontiguousarray(np.rot90(image, k=rotation // 90)),
                )
        if best is not None:
            save(best)

    if len(records) < 3:
        raise ValueError(f"Too few frames in {video} between {start} and {end} seconds")

    metadata = {
        "source": str(video),
        "start_s": start,
        "end_s": end,
        "interval_s": step,
        "frames": records,
    }
    (output / "frames.json").write_text(json.dumps(metadata, indent=2) + "\n")
