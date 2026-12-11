"""Held-out localisation accuracy of a run's map, at phone resolution.

  PYTHONPATH=src python scripts/arnav_eval.py <run> <nav dir> <out json>
      [--count 40] [--gap 5] [--long-side 640]

For each sampled registered frame: shrink it to ``--long-side`` pixels, drop it and its
``--gap`` neighbours in capture order from retrieval (so it cannot match itself or near
copies), localise it, and compare with the frame's own SfM pose mapped to the floor frame.
Errors are in floor metres and degrees. Reads the run; writes only the output JSON.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from spacegen.arnav import Localizer, LocMap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("nav", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--gap", type=int, default=5)
    parser.add_argument("--long-side", type=int, default=640)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    locmap = LocMap.load(args.run, args.nav)
    localizer = Localizer(locmap)
    rng = np.random.default_rng(args.seed)
    registered = [i for i, n in enumerate(locmap.names) if n in locmap.image_of]
    picks = sorted(rng.choice(registered, size=min(args.count, len(registered)), replace=False))

    rows = []
    for index in picks:
        name = locmap.names[index]
        image = locmap.image_of[name]
        camera = locmap.model.cameras[image.camera_id]
        bgr = cv2.imread(str(args.run / "frames" / "images" / name))
        factor = args.long_side / max(bgr.shape[:2])
        small = cv2.resize(bgr, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        fx, fy, cx, cy = (np.array(camera.params[:4]) * factor).tolist()
        exclude = set(locmap.names[max(0, index - args.gap) : index + args.gap + 1])

        result = localizer.localize(
            cv2.cvtColor(small, cv2.COLOR_BGR2RGB), (fx, fy, cx, cy), exclude
        )
        truth = locmap.floor_from_camera(image.cam_from_world())
        row = {
            "frame": name,
            "ok": result.ok,
            "reason": result.reason,
            "inliers": result.inliers,
            "matches": result.matches,
            "seconds": result.seconds,
        }
        if result.ok:
            pose = result.floor_from_camera
            row["position_err_m"] = float(np.linalg.norm(pose[:3, 3] - truth[:3, 3]))
            relative = pose[:3, :3].T @ truth[:3, :3]
            row["rotation_err_deg"] = float(
                np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
            )
        rows.append(row)
        print(
            name,
            row.get("position_err_m"),
            row.get("rotation_err_deg"),
            result.inliers,
            result.reason,
            flush=True,
        )

    good = [r for r in rows if r["ok"]]
    pos = np.array([r["position_err_m"] for r in good]) if good else np.zeros(0)
    rot = np.array([r["rotation_err_deg"] for r in good]) if good else np.zeros(0)
    times = np.array([r["seconds"]["total"] for r in good]) if good else np.zeros(0)
    summary = {
        "run": str(args.run),
        "queries": len(rows),
        "localised": len(good),
        "within_0.25m_2deg": int(((pos < 0.25) & (rot < 2)).sum()),
        "within_0.5m_5deg": int(((pos < 0.5) & (rot < 5)).sum()),
        "position_err_m_median": float(np.median(pos)) if len(pos) else None,
        "rotation_err_deg_median": float(np.median(rot)) if len(rot) else None,
        "seconds_median": float(np.median(times[1:])) if len(times) > 1 else None,
        "long_side": args.long_side,
        "gap": args.gap,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
