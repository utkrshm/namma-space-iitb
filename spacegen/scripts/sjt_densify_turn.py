"""Insert narrowly targeted source frames around a verified Part 1 dropout."""

import argparse
import json
import os
from pathlib import Path

import av
import cv2

from spacegen.ingest import _upright, _write, enhance_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    listing = json.loads((args.frames / "frames.json").read_text())
    times = {round(frame["timestamp_s"], 6) for frame in listing["frames"]}
    images = args.output / "images"
    images.mkdir(parents=True, exist_ok=False)
    for frame in listing["frames"]:
        os.link(args.frames / "images" / frame["name"], images / frame["name"])

    extra = []
    with av.open(listing["source"]) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = 6
        start = stream.start_time or 0
        container.seek(start + int(277 / stream.time_base), stream=stream)
        previous = -1
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            seconds = float((frame.pts - start) * stream.time_base)
            if seconds < 277:
                continue
            if seconds >= 283:
                break
            bucket = int((seconds - 277) * 12)
            if bucket == previous or round(seconds, 6) in times:
                continue
            previous = bucket
            rotation = listing["rotation_deg"]
            rgb = frame.reformat(
                width=1280,
                height=720,
                format="rgb24",
                src_color_range=int(frame.color_range) or None,
            ).to_ndarray()
            rgb = _upright(rgb, rotation)
            name = f"turn_{frame.pts}.jpg"
            _write(images / name, enhance_frame(rgb, listing["enhancement"]), 95)
            extra.append(
                {
                    "name": name,
                    "timestamp_s": seconds,
                    "pts": frame.pts,
                    "width": rgb.shape[1],
                    "height": rgb.shape[0],
                    "extra": True,
                }
            )

    combined = sorted([*listing["frames"], *extra], key=lambda frame: frame["timestamp_s"])
    for position, record in enumerate(combined):
        record["position"] = position
        if record.get("extra"):
            # The exact timestamp and PTS are the identity for seeked frames.
            record["index"] = round(record["timestamp_s"] * listing["fps"])
    listing["frames"] = combined
    (args.output / "frames.json").write_text(json.dumps(listing, indent=2) + "\n")
    print(f"Added {len(extra)} frames from 277–283 s; {len(combined)} total")


if __name__ == "__main__":
    cv2.setNumThreads(2)
    main()
