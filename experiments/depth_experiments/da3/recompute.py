"""Independently recompute all three-method metrics from stored raw predictions."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from da3_safety import SCENES, protect, require_absent

HERE = Path(os.environ['WP2_ROOT']) / 'review_fix'
ROOT = Path(os.environ['SPACEGEN_RUNS'])
OLD = HERE.parent / 'da3_benchmark'
BACKENDS = ('da3', 'own_mvs', 'fresh_mvsa')
protect(HERE, ROOT)
require_absent(HERE / 'recomputed_summary.json')
for scene in SCENES:
    if (HERE / scene).is_symlink():
        raise ValueError(f'Refusing symlink scene output: {HERE / scene}')
    require_absent(HERE / scene / 'recomputed.json')


def lookup(image, u, v):
    u, v = np.rint(u).astype(int), np.rint(v).astype(int)
    mask = (u >= 0) & (u < image.shape[1]) & (v >= 0) & (v < image.shape[0])
    out = np.zeros(u.shape, np.float32)
    out[mask] = image[v[mask], u[mask]]
    return out


def describe(chunks):
    x = np.concatenate(chunks) if chunks else np.array([])
    return {'n': len(x), 'median': float(np.median(x)) if len(x) else None,
            'p90': float(np.quantile(x, .9)) if len(x) else None}


summary = {}
for scene in ('vyas_room_r2', 'room_m_block_v4', 'new_home_r2'):
    directory, run = HERE / scene, ROOT / scene
    original = json.loads((OLD / scene / 'results.json').read_text())
    entries = {row['index']: row for row in original['metadata']}
    rec = pycolmap.Reconstruction(run / 'sfm/undistorted/sparse')
    images = {Path(x.name).stem: x for x in rec.images.values()}
    records = {}
    all_coverage, common_coverage = {b: [] for b in BACKENDS}, []
    held = {b: [] for b in BACKENDS}
    held_common = {b: [] for b in BACKENDS}
    cross = {b: [] for b in BACKENDS}
    cross_tl = {b: [] for b in BACKENDS}
    cross_common = {b: [] for b in BACKENDS}
    cross_common_tl = {b: [] for b in BACKENDS}
    for idx, row in entries.items():
        stem = row['stem']
        job = np.load(directory / f'{stem}_job.npz')
        old = np.load(OLD / scene / f'{stem}.npz')
        m = {'da3': job['da3_depth_grid'] * job['da3_scale'],
             'own_mvs': np.load(run / 'depth/mvs' / f'{stem}.npy').astype(np.float32),
             'fresh_mvsa': np.load(directory / f'{stem}_mvsa.npz')['grid_depth']}
        E, K = old['world_to_camera'], old['grid_K']
        records[idx] = (m, E, K)
        masks = {b: np.isfinite(m[b]) & (m[b] > 0) for b in BACKENDS}
        for b in BACKENDS:
            all_coverage[b].append(masks[b].mean())
        common_coverage.append(np.logical_and.reduce(list(masks.values())).mean())
        im = images[stem]
        obs = [p for p in im.points2D if p.has_point3D() and p.point3D_id % 2 == 1]
        xyz = np.stack([rec.points3D[p.point3D_id].xyz for p in obs])
        q = xyz @ E[:3, :3].T + E[:3, 3]
        uv = q[:, :2] / q[:, 2, None] * [K[0, 0], K[1, 1]] + K[:2, 2]
        sample = {b: lookup(m[b], uv[:, 0], uv[:, 1]) for b in BACKENDS}
        good = {b: (q[:, 2] > 0) & np.isfinite(sample[b]) & (sample[b] > 0) for b in BACKENDS}
        common = np.logical_and.reduce(list(good.values()))
        for b in BACKENDS:
            error = np.abs(sample[b] - q[:, 2]) / np.maximum(q[:, 2], 1e-9)
            held[b].append(error[good[b]])
            held_common[b].append(error[common])
    for idx in original['anchors']:
        m1, e1, k1 = records[idx]
        m2, e2, k2 = records[idx+2]
        h, w = m1['da3'].shape
        yy, xx = np.indices((h, w), dtype=np.float64)
        rays = np.stack(((xx.ravel()-k1[0, 2])/k1[0, 0], (yy.ravel()-k1[1, 2])/k1[1, 1],
                         np.ones(h*w)), axis=1)
        img = cv2.imread(str(run / 'sfm/undistorted/images' / (entries[idx]['stem']+'.jpg')), 0)
        gray = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        mean = cv2.blur(gray, (11, 11))
        textureless = (np.sqrt(np.maximum(cv2.blur(gray**2, (11, 11)) - mean**2, 0)) < .03).ravel()
        transform = e2 @ np.linalg.inv(e1)
        masks, errors = {}, {}
        for b in BACKENDS:
            d = m1[b].ravel()
            xyz = (rays * d[:, None]) @ transform[:3, :3].T + transform[:3, 3]
            uv = xyz[:, :2] / np.maximum(xyz[:, 2:3], 1e-9) * [k2[0, 0], k2[1, 1]] + k2[:2, 2]
            target = lookup(m2[b], uv[:, 0], uv[:, 1])
            valid = np.isfinite(d) & (d > 0) & (xyz[:, 2] > 0) & np.isfinite(target) & (target > 0)
            error = np.abs(xyz[:, 2] - target) / np.maximum(target, 1e-9)
            masks[b], errors[b] = valid, error
            cross[b].append(error[valid]); cross_tl[b].append(error[valid & textureless])
        common = np.logical_and.reduce(list(masks.values()))
        for b in BACKENDS:
            cross_common[b].append(errors[b][common])
            cross_common_tl[b].append(errors[b][common & textureless])
    output = {'scene': scene, 'common_coverage': float(np.mean(common_coverage)), 'backends': {}}
    for b in BACKENDS:
        output['backends'][b] = {'coverage': float(np.mean(all_coverage[b])),
            'held': describe(held[b]), 'held_common': describe(held_common[b]),
            'cross': describe(cross[b]), 'cross_textureless': describe(cross_tl[b]),
            'cross_common': describe(cross_common[b]), 'cross_common_textureless': describe(cross_common_tl[b])}
    (directory / 'recomputed.json').write_text(json.dumps(output, indent=2))
    summary[scene] = output
(HERE / 'recomputed_summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
