"""Build a replay walk for testing the AR app without a phone at the venue.

  PYTHONPATH=src python scripts/arnav_make_replay.py <run> <nav dir> <video> <out dir>
      [--frames 80] [--long-side 640]

Picks the stretch of the capture that walks farthest in ``--frames`` keyframes, and for each
pair of neighbouring keyframes takes the video frame half-way between them. Those frames are
NOT in the map. Their true pose is interpolated from the two keyframes (position linear,
rotation slerp); pairs further apart than 0.3 m or 10° are skipped.

Each frame also gets a synthetic ARCore pose: the true pose seen from an ARCore world with a
random yaw, offset and start point, plus slow drift (0.6°/min yaw, 2 cm/s random walk), so the
app has to solve the alignment exactly as on a phone.

Writes ``<out>/replay.json`` and ``<out>/frame_XXXX.jpg``. The ``truth_*`` fields are for
evaluation only; the app never reads them.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from spacegen.arnav import LocMap
from spacegen.arnav.align import ARCORE_TO_ZUP, GL_TO_COLMAP, rot_z
from spacegen.ingest import _decode, _rotation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("nav", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--long-side", type=int, default=640)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    locmap = LocMap.load(args.run, args.nav)
    meta = json.loads((args.run / "frames" / "frames.json").read_text())
    frames = meta["frames"]
    poses = [
        locmap.floor_from_camera(locmap.image_of[f["name"]].cam_from_world())
        if f["name"] in locmap.image_of
        else None
        for f in frames
    ]

    # Usable neighbour pairs, then the window of --frames pairs that walks farthest.
    pairs = []
    for k in range(len(frames) - 1):
        a, b = poses[k], poses[k + 1]
        if a is None or b is None or frames[k + 1]["index"] - frames[k]["index"] < 2:
            continue
        turn = np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())
        if np.linalg.norm(a[:3, 3] - b[:3, 3]) < 0.3 and turn < 10:
            pairs.append(k)
    best, best_len = 0, -1.0
    for s in range(max(1, len(pairs) - args.frames)):
        window = pairs[s : s + args.frames]
        length = sum(np.linalg.norm(poses[k + 1][:3, 3] - poses[k][:3, 3]) for k in window)
        if length > best_len:
            best, best_len = s, length
    chosen = pairs[best : best + args.frames]

    # True pose of each mid frame.
    wanted, truth = {}, {}
    for k in chosen:
        fa, fb = frames[k], frames[k + 1]
        mid = (fa["index"] + fb["index"]) // 2
        t = (mid - fa["index"]) / (fb["index"] - fa["index"])
        a, b = poses[k], poses[k + 1]
        slerp = Slerp([0, 1], Rotation.from_matrix([a[:3, :3], b[:3, :3]]))
        pose = np.eye(4)
        pose[:3, :3] = slerp(t).as_matrix()
        pose[:3, 3] = (1 - t) * a[:3, 3] + t * b[:3, 3]
        wanted[mid] = fa["timestamp_s"] + t * (fb["timestamp_s"] - fa["timestamp_s"])
        truth[mid] = pose

    # Synthetic ARCore world: floor_from_zup = yaw + offset, started at the first frame.
    rng = np.random.default_rng(args.seed)
    yaw0 = rng.uniform(-math.pi, math.pi)
    first = truth[min(truth)]
    floor_from_zup = np.eye(4)
    floor_from_zup[:3, :3] = rot_z(yaw0)
    floor_from_zup[:3, 3] = (
        first[:3, 3] + np.array([0, 0, -1.4]) * 0 - rot_z(yaw0) @ np.array([0.0, 0.0, 0.0])
    )
    floor_from_zup[:3, 3] = first[:3, 3] - rot_z(yaw0) @ np.array(
        [0.0, 0.0, first[2, 3]]
    )  # ARCore origin at the first camera, floor height kept

    camera = locmap.model.cameras[next(iter(locmap.image_of.values())).camera_id]
    args.out.mkdir(parents=True, exist_ok=True)
    rotation = _rotation(args.video)
    start_time = min(wanted.values())
    drift_xy = np.zeros(2)
    records, previous = [], None
    for index, _, rgb in _decode(args.video, args.long_side, rotation, set(wanted)):
        if index not in wanted:
            continue
        seconds = wanted[index] - start_time
        step = seconds - (previous if previous is not None else seconds)
        previous = seconds
        drift_xy += rng.normal(0, 0.02 * math.sqrt(max(step, 1e-3)), 2)
        drift = np.eye(4)
        drift[:3, :3] = rot_z(math.radians(0.6 / 60 * seconds))
        drift[:2, 3] = drift_xy
        zup_from_cam = drift @ np.linalg.inv(floor_from_zup) @ truth[index]
        arcore_from_glcam = np.eye(4)
        arcore_from_glcam[:3, :3] = ARCORE_TO_ZUP.T @ zup_from_cam[:3, :3] @ GL_TO_COLMAP
        arcore_from_glcam[:3, 3] = ARCORE_TO_ZUP.T @ zup_from_cam[:3, 3]

        height, width = rgb.shape[:2]
        factor = max(height, width) / max(camera.width, camera.height)
        fx, fy, cx, cy = (np.array(camera.params[:4]) * factor).tolist()
        name = f"frame_{len(records):04d}.jpg"
        cv2.imwrite(
            str(args.out / name),
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        )
        records.append(
            {
                "file": name,
                "video_frame": index,
                "t": round(seconds, 3),
                "width": width,
                "height": height,
                "intrinsics": [fx, fy, cx, cy],
                "arcore_from_camera": arcore_from_glcam.T.reshape(-1)
                .round(6)
                .tolist(),  # column-major, like ARCore
                "truth_floor_from_camera": truth[index].round(6).tolist(),
            }
        )

    end_xy = truth[max(truth)][:2, 3]
    bundle_pois = []
    replay = {
        "schema": "spacegen.arnav_replay",
        "version": 1,
        "run": str(args.run),
        "video": str(args.video),
        "note": "video frames between map keyframes (not in the map); truth_* is for scoring only",
        "walk_length_m": round(float(best_len), 2),
        "end_xy_m": end_xy.round(3).tolist(),
        "truth_floor_from_zup": floor_from_zup.round(6).tolist(),
        "frames": records,
        "pois_near_end": bundle_pois,
    }
    (args.out / "replay.json").write_text(json.dumps(replay, indent=1))
    print(f"{len(records)} frames, walk {best_len:.1f} m, {args.out}")


if __name__ == "__main__":
    main()
