"""Publish raw MVSAnywhere outputs from the completed component inference job."""

import argparse
import json

import numpy as np
from paths import configured, require_absent

OUT = configured("EVAL_OUT")


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["old", "exhaustive", "supplied"], default="old")
    args = parser.parse_args()
    if args.track != "old":
        OUT = OUT / "full_runs" / args.track
    source = OUT / "depth/mvsa"
    report = json.loads((source / "mvsa.json").read_text())
    job = np.load(OUT / "depth/mvsa_job.npz")
    dest = OUT / "predictions/raw_mvsanywhere"
    require_absent(dest)
    dest.mkdir(parents=True, exist_ok=False)
    for stem in job["stems"]:
        depth = np.load(source / f"{stem}.npy").astype(np.float32)
        if depth.shape != (249, 185) or not np.isfinite(depth).all() or (depth < 0).any():
            raise ValueError(f"invalid MVSAnywhere output: {stem}")
        np.save(dest / f"{stem}.npy", depth)
    assert len(job["stems"]) == report["summary"]["images"]
    (dest / "manifest.json").write_text(
        json.dumps(
            {"units": "arbitrary", "model": "Niantic MVSAnywhere hero", "depth_type": "camera-z"},
            indent=2,
        )
        + "\n"
    )
    manifest_path = OUT / "prediction_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["arms"]["raw_mvsanywhere"] = {
        "status": "partial",
        "frame_count": len(job["stems"]),
        "model": "Niantic MVSAnywhere hero pretrained checkpoint",
        "unit": "arbitrary single-component SfM units",
        "depth_type": "camera-z",
        "invalid": 0,
        "native_grid_hw": [249, 185],
        "original_grid_hw": [994, 738],
        "source": (
            "supplied dataset COLMAP camera poses; tracks triangulated from real matches; up to 7 track-selected sources, with camera-proximity fallback when fewer than two"
            if args.track == "supplied"
            else "independent CPU COLMAP SIFT component; fixed provided intrinsics; up to 7 track-selected views; no dataset poses"
        ),
        "transform": "network long-side 640 rounded to multiples of 32; masked model depth nearest resized to 249x185",
        "evaluator_resize": "nearest to 994x738 to preserve model mask",
        "metres_per_sfm_unit_for_model": float(job["metres_per_unit"]),
        "scale_method": "one median metric-model to SfM point ratio from non-test frames; poses scaled to approximate metres for model, output divided back to SfM units; no reference depth used",
        "warning": "largest SfM component only; scene scale for evaluation must be fitted on non-test reference frames",
        "report": report["summary"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("published", len(job["stems"]), "real MVSAnywhere maps")


if __name__ == "__main__":
    main()
