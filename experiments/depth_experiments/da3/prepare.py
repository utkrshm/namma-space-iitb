"""Prepare geometry-only Niantic jobs from the previously saved DA3 input metadata."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from da3_safety import protect, require_absent

HERE = Path(os.environ['WP2_ROOT']) / 'review_fix'
WP = HERE.parent
ROOT = Path(os.environ['SPACEGEN_RUNS'])
OLD = WP / 'da3_benchmark'

protect(HERE, ROOT)
require_absent(HERE)
HERE.mkdir(parents=True, exist_ok=False)
for scene in ('vyas_room_r2', 'room_m_block_v4', 'new_home_r2'):
    run = ROOT / scene
    old = json.loads((OLD / scene / 'results.json').read_text())
    rec = pycolmap.Reconstruction(run / 'sfm/undistorted/sparse')
    images = {Path(im.name).stem: im for im in rec.images.values()}
    out = HERE / scene
    out.mkdir(exist_ok=True)
    for row in old['metadata']:
        stem = row['stem']
        previous = np.load(OLD / scene / f'{stem}.npz')
        E = previous['input_world_to_camera']
        K = previous['input_K']
        im = images[stem]
        cam = rec.cameras[im.camera_id]
        # Only even-ID calibration tracks determine normalization; no scene frame/floor.
        points = np.stack([rec.points3D[p.point3D_id].xyz for p in im.points2D
                           if p.has_point3D() and p.point3D_id % 2 == 0])
        z = (points @ E[0, :3, :3].T + E[0, :3, 3])[:, 2]
        z = z[np.isfinite(z) & (z > 0)]
        unit = 2.0 / np.median(z)
        poses = np.linalg.inv(E)
        poses[:, :3, 3] -= poses[0, :3, 3].copy()
        poses[:, :3, 3] *= unit
        k4 = np.tile(np.eye(4), (len(K), 1, 1))
        k4[:, :3, :3] = K
        k4[:, :2, 2] += 0.5
        h, w = previous['grid_depth'].shape
        raw = previous['raw_depth'][0].astype(np.float32)
        # DA3 uses two cv2 resizes and, here, no crop. Integer pixel centres
        # compose: source coordinate (x+0.5)*W_source/W_grid-0.5.
        hp, wp = raw.shape
        depth = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
        grid = previous['grid_K']
        allpoints = np.stack([rec.points3D[p.point3D_id].xyz for p in im.points2D if p.has_point3D()])
        ids = np.array([p.point3D_id for p in im.points2D if p.has_point3D()])
        q = allpoints @ E[0, :3, :3].T + E[0, :3, 3]
        uv = q[:, :2] / q[:, 2:3] * [grid[0, 0], grid[1, 1]] + grid[:2, 2]
        xy = np.rint(uv).astype(int)
        valid = ((ids % 2 == 0) & (q[:, 2] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w)
                 & (xy[:, 1] >= 0) & (xy[:, 1] < h))
        sampled = depth[xy[valid, 1], xy[valid, 0]]
        good = np.isfinite(sampled) & (sampled > 0)
        scale = np.median(q[valid, 2][good] / sampled[good])
        np.savez_compressed(out / f'{stem}_job.npz', input_stems=previous['input_stems'],
                            poses=poses, intrinsics=k4, unit=unit, grid=np.array([h, w]),
                            input_size=np.array([cam.height, cam.width]),
                            da3_depth_grid=depth, da3_scale=scale, raw_depth=raw,
                            input_world_to_camera=E, calibration_track_ids=ids[ids % 2 == 0])
    print(scene, len(old['metadata']), 'jobs prepared')
