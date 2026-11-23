"""Independent real-data checks of preprocessing, scale, inputs and SfM aggregates."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from depth_anything_3.utils.io.input_processor import InputProcessor

HERE = Path(os.environ['WP2_ROOT']) / 'review_fix'
ROOT = Path(os.environ['SPACEGEN_RUNS'])
OLD = HERE.parent / 'da3_benchmark'
processor = InputProcessor()

for scene in ('vyas_room_r2', 'room_m_block_v4', 'new_home_r2'):
    run, folder = ROOT / scene, HERE / scene
    previous = json.loads((OLD / scene / 'results.json').read_text())
    summary = json.loads((folder / 'recomputed.json').read_text())
    manifest = {r['stem']: r for r in json.loads((folder / 'mvsa_manifest.json').read_text())['frames']}
    rec = pycolmap.Reconstruction(run / 'sfm/undistorted/sparse')
    images = {Path(im.name).stem: im for im in rec.images.values()}
    errors = {name: [] for name in ('da3', 'own_mvs', 'fresh_mvsa')}
    common_errors = {name: [] for name in errors}
    cover = {name: [] for name in errors}
    common_cover = []
    for index, row in enumerate(previous['metadata']):
        stem = row['stem']
        job = np.load(folder / f'{stem}_job.npz')
        old = np.load(OLD / scene / f'{stem}.npz')
        niantic = np.load(folder / f'{stem}_mvsa.npz')
        im = images[stem]
        camera = rec.cameras[im.camera_id]
        h, w = job['grid']
        assert list(job['input_stems'][1:]) == row['sources'] == manifest[stem]['sources']
        assert len(job['input_stems']) == len(old['input_K'])
        # Check that all original images had identical dimensions (no batch crop).
        for s in job['input_stems']:
            c = rec.cameras[images[str(s)].camera_id]
            assert (c.height, c.width) == (camera.height, camera.width)
        raw = old['raw_depth'][0]
        assert np.array_equal(job['da3_depth_grid'], cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR))
        assert np.allclose(niantic['grid_depth'], cv2.resize(niantic['depth_masked'], (w, h),
                           interpolation=cv2.INTER_NEAREST) / job['unit'])
        # On one real image per scene, independently reproduce both actual DA3 resizes.
        if index == 0:
            path = str(run / 'sfm/undistorted/images' / (stem+'.jpg'))
            tensor, hw, transformed_k, _ = processor._process_one(path, intrinsic=old['input_K'][0].copy(),
                process_res=504, process_res_method='upper_bound_resize')
            rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            H, W = rgb.shape[:2]
            a = 504 / max(H, W)
            mid = (round(W*a), round(H*a))
            first = cv2.resize(rgb, mid, interpolation=cv2.INTER_AREA)
            ph, pw = raw.shape
            up = pw > mid[0] or ph > mid[1]
            actual = cv2.resize(first, (pw, ph), interpolation=cv2.INTER_CUBIC if up else cv2.INTER_AREA)
            from_tensor = tensor.permute(1, 2, 0).numpy() * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
            assert hw == (ph, pw) and np.max(np.abs(from_tensor - actual / 255)) < 1e-6
            # DA3 scales K directly; this is NOT its image's half-pixel transform.
            assert np.allclose(transformed_k[0, :], old['input_K'][0, 0, :] * pw/W)
            assert np.allclose(transformed_k[1, :], old['input_K'][0, 1, :] * ph/H)
            ramp = np.tile(np.arange(pw, dtype=np.float32), (ph, 1))
            resized = cv2.resize(ramp, (w, h), interpolation=cv2.INTER_LINEAR)
            expected = (np.arange(w) + .5)*pw/w - .5
            good = (expected >= 0) & (expected <= pw-1)
            assert np.max(np.abs(resized[h//2, good] - expected[good])) < 1e-4
        E = old['world_to_camera']; K = old['grid_K']
        pts = [p for p in im.points2D if p.has_point3D()]
        ids = np.array([p.point3D_id for p in pts])
        xyz = np.array([rec.points3D[p.point3D_id].xyz for p in pts])
        q = xyz @ E[:3, :3].T + E[:3, 3]
        even_z = q[(ids % 2 == 0) & (q[:, 2] > 0), 2]
        assert np.isclose(job['unit'], 2 / np.median(even_z))
        xy = np.rint(q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]).astype(int)
        in_bounds = (q[:, 2] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        calibration = in_bounds & (ids % 2 == 0)
        raw_values = job['da3_depth_grid'][xy[calibration, 1], xy[calibration, 0]]
        valid = np.isfinite(raw_values) & (raw_values > 0)
        assert np.isclose(job['da3_scale'], np.median(q[calibration, 2][valid] / raw_values[valid]))
        maps = {'da3': job['da3_depth_grid'] * job['da3_scale'],
                'own_mvs': np.load(run / 'depth/mvs' / f'{stem}.npy'), 'fresh_mvsa': niantic['grid_depth']}
        mask = {b: np.isfinite(d) & (d > 0) for b, d in maps.items()}
        for b in maps: cover[b].append(mask[b].mean())
        common_cover.append(np.logical_and.reduce(list(mask.values())).mean())
        test = in_bounds & (ids % 2 == 1)
        x, y, z = xy[test, 0], xy[test, 1], q[test, 2]
        sampled = {b: d[y, x] for b, d in maps.items()}
        valid = {b: np.isfinite(d) & (d > 0) for b, d in sampled.items()}
        common = np.logical_and.reduce(list(valid.values()))
        for b in maps:
            err = np.abs(sampled[b] / z - 1)
            errors[b].extend(err[valid[b]])
            common_errors[b].extend(err[common])
    assert np.isclose(np.mean(common_cover), summary['common_coverage'])
    for b, own_errors in errors.items():
        assert np.isclose(np.mean(cover[b]), summary['backends'][b]['coverage'])
        for key, val in [('held', own_errors), ('held_common', common_errors[b])]:
            got = summary['backends'][b][key]
            assert got['n'] == len(val)
            assert np.allclose([got['median'], got['p90']], np.quantile(val, [.5, .9]))
    # Own-support cross-view uses the same maps/poses and must match the prior
    # independently written evaluator; common-support differs with fresh MVSA.
    for field in ('cross', 'cross_textureless'):
        old = previous['backends']['mvs'][field]
        now = summary['backends']['own_mvs'][field]
        assert old['n'] == now['n'] and np.allclose([old['median'], old['p90']], [now['median'], now['p90']])
    print(scene, '12 frames: raw resize, real preprocess, SfM normalization/calibration, coverage,',
          'independent held-out aggregates and own-MVS cross-view parity OK')
