"""Compare representative source frames with a completed CLAHE ingest.

Usage: uv run --no-sync python scripts/corridor_ingest_review.py RUN_DIR [OUTPUT_DIR]

Only selected timestamps are sought and decoded. The contact sheet and JSON report
are written under OUTPUT_DIR (default RUN_DIR/ingest_review); nothing is transmitted.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from spacegen.ingest import _upright

SIZE = (210, 309)


def median_luma(rgb: np.ndarray) -> float:
    return float(np.median(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)))


def choose_frames(records: list[dict], count: int = 5) -> list[dict]:
    """Pick frames spaced over capture; include darkest and brightest if possible."""
    if not records:
        raise ValueError("frames manifest contains no frames")
    count = min(max(count, 4), 6, len(records))
    indices = set(np.linspace(0, len(records) - 1, count, dtype=int).tolist())
    # Preserve temporal coverage while swapping in exposure extremes.
    if len(records) > count:
        for key, extreme in (("luma", min), ("luma", max)):
            candidates = [i for i, record in enumerate(records) if key in record]
            if candidates:
                chosen = extreme(candidates, key=lambda i: records[i][key])
                if chosen not in indices:
                    replace = max(indices, key=lambda i: min(abs(i - j) for j in indices if j != i))
                    indices.remove(replace)
                    indices.add(chosen)
    return [records[i] for i in sorted(indices)]


def decode_exact(video: Path, record: dict, rotation: int) -> np.ndarray:
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        time_base = Fraction(stream.time_base)
        start_pts = stream.start_time or 0
        timestamp = record.get("timestamp_s")
        if timestamp is None:
            raise ValueError(f"Missing timestamp for {record['name']}")
        target_pts = start_pts + round(Fraction(str(float(timestamp))) / time_base)
        container.seek(target_pts, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts != target_pts:
                continue
            actual = float((frame.pts - start_pts) * time_base)
            if abs(actual - float(timestamp)) > max(float(time_base) * 1.1, 1e-5):
                raise RuntimeError(
                    f"PTS timestamp mismatch for {record['name']}: {actual} vs {timestamp}"
                )
            w, h = record["width"], record["height"]
            if rotation % 180:
                w, h = h, w
            rgb = frame.reformat(
                width=w, height=h, format="rgb24", src_color_range=int(frame.color_range) or None
            ).to_ndarray()
            return _upright(rgb, rotation)
    raise RuntimeError(f"Could not decode exact PTS {target_pts} for {record['name']}")


def tile(rgb: np.ndarray, label: str) -> np.ndarray:
    height, width = SIZE[1] - 28, SIZE[0]
    scale = min(width / rgb.shape[1], height / rgb.shape[0])
    resized = cv2.resize(rgb, (round(rgb.shape[1] * scale), round(rgb.shape[0] * scale)))
    canvas = np.full((SIZE[1], SIZE[0], 3), 248, dtype=np.uint8)
    x, y = (width - resized.shape[1]) // 2, (height - resized.shape[0]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    cv2.rectangle(canvas, (0, height), (SIZE[0], SIZE[1]), (25, 25, 25), -1)
    cv2.putText(
        canvas, label[:58], (8, SIZE[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
        0.42, (255, 255, 255), 1,
    )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_dir", type=Path, nargs="?")
    args = parser.parse_args()
    manifest_path = args.run_dir / "frames" / "frames.json"
    if not manifest_path.is_file():
        parser.error(f"missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    video = Path(manifest["source"])
    if not video.is_absolute():
        video = args.run_dir / video
    records = manifest.get("frames", [])
    selected = choose_frames(records)
    output = args.output_dir or args.run_dir / "ingest_review"
    output.mkdir(parents=True, exist_ok=True)
    report = {"source": str(video), "rotation_deg": manifest.get("rotation_deg", 0), "frames": []}
    tiles = []
    for record in selected:
        original = decode_exact(video, record, int(manifest.get("rotation_deg", 0)))
        enhanced_path = args.run_dir / "frames" / "images" / record["name"]
        enhanced_bgr = cv2.imread(str(enhanced_path), cv2.IMREAD_COLOR)
        if enhanced_bgr is None:
            raise FileNotFoundError(f"Missing enhanced JPEG: {enhanced_path}")
        enhanced = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        if original.shape != enhanced.shape:
            raise ValueError(f"Preview grid mismatch: {record['name']}")
        report["frames"].append({
            "name": record["name"], "index": record.get("index"),
            "timestamp_s": record["timestamp_s"], "source_pts_exact": True,
            "original_dimensions": [int(original.shape[1]), int(original.shape[0])],
            "enhanced_dimensions": [int(enhanced.shape[1]), int(enhanced.shape[0])],
            "original_median_luma": median_luma(original),
            "enhanced_median_luma": median_luma(enhanced),
            "enhanced_path": str(enhanced_path),
        })
        tiles.extend((tile(original, f"SOURCE {record['name']}  Y~{median_luma(original):.0f}"),
                      tile(enhanced, f"CLAHE {record['name']}  Y~{median_luma(enhanced):.0f}")))
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    sheet_path = output / "corridor_ingest_review.jpg"
    report_path = output / "corridor_ingest_review.json"
    if not cv2.imwrite(str(sheet_path), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError(f"Could not write contact sheet: {sheet_path}")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(sheet_path)
    print(report_path)


if __name__ == "__main__":
    main()
