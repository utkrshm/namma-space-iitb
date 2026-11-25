"""Run the frozen WP2 fallback and SILICA alignment for the six missing frames.

WP2 uses camera-Z in the SfM world units (metres for these supplied poses), on
its 250x250 integer-centre grid. SILICA fits on the approximately registered
500x500 grid. No reference depth or reference segmentation is read.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from alignment import fit, resize_valid
from spacegen.depth_fusion import splat_depth_prior

ROOT = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/openings")
BASE = ROOT / "wp-baseline"
FRAME_LIST = Path(__file__).with_name("six-frames.txt")
OUT = ROOT / "silica/seq1/wp2-da2-fallback-six"
MIN_POINTS = 30  # spacegen.depth.align_depth_maps default


def main():
    ids = FRAME_LIST.read_text().splitlines()
    if len(ids) != 6 or len(set(ids)) != 6:
        raise ValueError("Expected exactly six distinct frames missing WP2")

    model = pycolmap.Reconstruction(str(BASE / "sfm/undistorted/sparse"))
    images = {Path(im.name).stem: im for im in model.images.values()}
    fits = json.loads((BASE / "depth/alignment.json").read_text())
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "wp2").mkdir()
    (OUT / "depth").mkdir()
    results = []
    for stem in ids:
        row = {"id": stem}
        try:
            image = images.get(stem)
            count = image.num_points3D if image is not None else 0
            row["observed_sfm_tracks"] = count
            row["minimum_sfm_tracks"] = MIN_POINTS
            # Never relax the frozen fitter's minimum or reuse another camera's fit.
            entry = fits.get(stem) if count >= MIN_POINTS else None
            row["accepted_sfm_fit"] = entry is not None
            raw = BASE / "depth/mvsa" / f"{stem}.npy"
            if raw.exists():
                raise ValueError("unexpected raw MVSA file for excluded frame")
            prior = splat_depth_prior(BASE / "depth", stem, fit=entry or {})
            if prior is None:
                raise ValueError("missing DA2 depth grid")
            row["fallback"] = prior.report()
            if not prior.fallback_mask.any():
                row["failure"] = (
                    "no accepted WP2 SfM fit: fewer than 30 observed tracks"
                    if count < MIN_POINTS
                    else "no usable accepted WP2 fit"
                )
                results.append(row)
                continue

            np.save(OUT / "wp2" / f"{stem}.npy", prior.depth)
            wp = resize_valid(prior.depth, (500, 500), cv2.INTER_LINEAR)
            disp = np.load(ROOT / "silica/seq1/glass/depth_np" / f"{stem}.npy")
            seg = cv2.imread(str(ROOT / "silica/seq1/glass/segmentation" / f"{stem}.png"), 0)
            if disp.shape != (1000, 1000) or seg is None or seg.shape != disp.shape:
                raise ValueError("unexpected SILICA input grid")
            disp = cv2.resize(disp, (500, 500), interpolation=cv2.INTER_NEAREST)
            glass = cv2.resize(seg, (500, 500), interpolation=cv2.INTER_NEAREST) > 0
            aligned, row["silica_fit"] = fit(disp, wp, glass)
            if aligned is None:
                row["failure"] = row["silica_fit"]["failure"]
            else:
                np.save(OUT / "depth" / f"{stem}.npy", aligned.astype(np.float32))
        except (OSError, ValueError) as exc:
            row["failure"] = str(exc)
        results.append(row)

    report = {
        "frames": results,
        "wp2_minimum_points": MIN_POINTS,
        "notes": [
            "Fallback activated means holes exist, not that any were filled.",
            "No reference depth or reference mask used.",
        ],
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
