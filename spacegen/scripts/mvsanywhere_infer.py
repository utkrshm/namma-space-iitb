"""Step 2 of 2 for MVSAnywhere depth; runs in the MVSAnywhere environment.

    /home/utkarsh/r2-tools/mvsa-venv/bin/python scripts/mvsanywhere_infer.py RUN \
        --repo /home/utkarsh/r2-tools/mvsanywhere --weights /home/utkarsh/r2-tools/weights

Reads ``RUN/depth/mvsa_job.npz`` (`scripts/mvsanywhere_export.py`) and writes, in the
contract of `spacegen.mvs` (so training and seeding can use it as stereo depth):

- ``RUN/depth/mvsa/<stem>.npy``: float16 z-depth in SfM units on the run's depth grid,
  0 where the network masks the pixel out (sky/no confidence) or the image has fewer
  than two sources;
- ``RUN/depth/mvsa/mvsa.json`` (also as ``mvs.json``, the name `spacegen.mvs` uses): per
  image ``measured`` share, and the summary.

Imports nothing from spacegen (different environment). Images are resized keeping their
aspect, to ``--long-side`` (rounded to multiples of 32).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def depth_for_storage(depth: np.ndarray, unit: float) -> tuple[np.ndarray, int, int]:
    """Convert depth to SfM units, zeroing values that float16 cannot represent."""
    converted = np.asarray(depth, dtype=np.float64) / unit
    valid = np.isfinite(converted) & (converted > 0)
    out_of_range = valid & (converted > np.finfo(np.float16).max)
    invalid = ~np.isfinite(converted) | (converted <= 0)
    stored = np.zeros(converted.shape, dtype=np.float16)
    keep = valid & ~out_of_range
    stored[keep] = converted[keep].astype(np.float16)
    return stored, int(invalid.sum()), int(out_of_range.sum())


def load_model(repo: str, weights: str):
    sys.path.insert(0, repo)
    sys.path.insert(0, repo + "/src")
    download = torch.hub.download_url_to_file

    def download_unless_local(url, dst, *args, **kwargs):
        if "niantic-lon-static/research/mvsanywhere" in url:
            return None  # the weights are already in the weights folder
        return download(url, dst, *args, **kwargs)

    torch.hub.download_url_to_file = download_unless_local
    import hubconf
    import mvsanywhere.options

    # The checkpoint stores the model's option dataclasses; allow those classes only and
    # keep torch.load's weights-only mode.
    torch.serialization.add_safe_globals(
        [
            value
            for value in vars(mvsanywhere.options).values()
            if isinstance(value, type) and value.__module__ == "mvsanywhere.options"
        ]
    )
    # Its options parser reads the command line: hide this script's arguments from it.
    here, arguments = os.getcwd(), sys.argv
    os.chdir(weights)
    sys.argv = sys.argv[:1]
    try:
        return hubconf.mvsanywhere(pretrained=True).cuda().eval()
    finally:
        os.chdir(here)
        sys.argv = arguments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--long-side", type=int, default=640)
    args = parser.parse_args()

    job = np.load(args.run / "depth" / "mvsa_job.npz")
    out = args.run / "depth" / "mvsa"
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.repo, args.weights)
    rows, columns = (int(v) for v in job["grid"])
    unit = float(job["metres_per_unit"])
    paths, stems = list(job["paths"]), list(job["stems"])
    cache: dict[int, np.ndarray] = {}

    def image(index: int) -> np.ndarray:
        if index not in cache:
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
            cache[index] = cv2.cvtColor(cv2.imread(paths[index]), cv2.COLOR_BGR2RGB)
        return cache[index]

    report, started = {}, time.perf_counter()
    for index, stem in enumerate(stems):
        sources = [int(s) for s in job["sources"][index] if s >= 0]
        if len(sources) < 2:
            saved = np.zeros((rows, columns), np.float16)
            np.save(out / f"{stem}.npy", saved)
            report[stem] = {
                "measured": float((saved > 0).mean()),
                "sources": len(sources),
                "source_missing": True,
                "invalid": 0,
                "out_of_range": 0,
            }
            print(f"{stem}: fewer than two sources; saved zero depth", flush=True)
            continue
        height, width = image(index).shape[:2]
        scale = args.long_side / max(height, width)
        size = (max(32, round(height * scale / 32) * 32), max(32, round(width * scale / 32) * 32))
        with torch.inference_mode():
            output = model.preprocess_and_run(
                cur_image=image(index),
                src_image=[image(s) for s in sources],
                cur_pose=job["world_from_camera"][index],
                src_pose=job["world_from_camera"][sources],
                cur_intrinsics=job["k"][index].copy(),
                src_intrinsics=job["k"][sources].copy(),
                target_image_size=list(size),
                device="cuda",
            )
        depth = output["depth_masked"].float().cpu().numpy()
        depth = cv2.resize(depth, (columns, rows), interpolation=cv2.INTER_NEAREST)
        saved, invalid_count, out_of_range_count = depth_for_storage(depth, unit)
        np.save(out / f"{stem}.npy", saved)
        report[stem] = {
            "measured": float((saved > 0).mean()),
            "sources": len(sources),
            "source_missing": False,
            "invalid": invalid_count,
            "out_of_range": out_of_range_count,
        }
        if invalid_count or out_of_range_count:
            print(
                f"WARNING {stem}: zeroed {invalid_count} invalid and "
                f"{out_of_range_count} float16 out-of-range depths",
                flush=True,
            )
        if index % 50 == 0:
            print(f"{index}/{len(stems)} {time.perf_counter() - started:.0f}s", flush=True)

    measured = [r["measured"] for r in report.values()]
    summary = {
        "images": len(report),
        "measured_median": float(np.median(measured)),
        "seconds": time.perf_counter() - started,
    }
    text = json.dumps({"images": report, "summary": summary}, indent=1)
    (out / "mvsa.json").write_text(text)
    # The same index under the name `spacegen.mvs` consumers look for (seeding).
    (out / "mvs.json").write_text(text)
    print(summary)


if __name__ == "__main__":
    main()
