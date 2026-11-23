"""Historical raw-depth inference; the scoring in this script is superseded."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap

SCENES = ['vyas_room_r2', 'room_m_block_v4', 'new_home_r2']


def stats(a):
    a = np.asarray(a)
    return {'n': len(a), 'median': float(np.median(a)) if len(a) else None,
            'p90': float(np.percentile(a, 90)) if len(a) else None}


def project(points, w2c, k):
    q = points @ w2c[:3, :3].T + w2c[:3, 3]
    uv = q[:, :2] / q[:, 2:3] * np.array([k[0, 0], k[1, 1]]) + k[:2, 2]
    return uv, q[:, 2]


def sample(depth, uv):
    xy = np.rint(uv).astype(int)
    h, w = depth.shape
    good = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    values = np.zeros(len(xy), np.float32)
    values[good] = depth[xy[good, 1], xy[good, 0]]
    return values


def load_depth_maps(run, stem, da3_depth):
    """Load the two historical scoring arms; fresh MVSAnywhere runs later."""
    return {'da3': da3_depth,
            'mvs': np.load(run / 'depth/mvs' / f'{stem}.npy').astype(np.float32)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--da3-source', type=Path, required=True)
    parser.add_argument('--da3-revision', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'coffee_room/da3_comparison'))
    from infer import sha, validate_model
    from paths import validate_output
    ROOT = Path(os.environ['SPACEGEN_RUNS'])
    OUT = Path(os.environ['WP2_ROOT']) / 'da3_benchmark'
    protected_paths = [*(ROOT / scene for scene in SCENES), args.da3_source, args.checkpoint, Path(__file__).resolve().parents[1]]
    protected_paths += [Path(os.environ[name]) for name in ('MVSANYWHERE_REPO', 'MVSANYWHERE_WEIGHTS', 'DA3_SNAPSHOT', 'DA3_CHECKPOINT') if os.environ.get(name)]
    for protected in protected_paths:
        validate_output(OUT, protected)
    if OUT.exists() or OUT.is_symlink():
        raise FileExistsError(f'Refusing existing benchmark output: {OUT}')
    config_sha = validate_model(args.da3_source, args.da3_revision, args.checkpoint, args.checkpoint_sha256)
    sys.path.insert(0, str(args.da3_source.resolve() / 'src'))
    from depth_anything_3 import api
    if not Path(api.__file__).resolve().is_relative_to(args.da3_source.resolve() / 'src'):
        raise RuntimeError('DA3 import did not resolve to validated source')
    model = api.DepthAnything3.from_pretrained(str(args.checkpoint.resolve())).cuda().eval()
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / 'model_provenance.json').write_text(json.dumps({'source_revision': args.da3_revision,
        'checkpoint_sha256': sha(args.checkpoint / 'model.safetensors'), 'config_sha256': config_sha}, indent=2))
    summary = {}
    for scene in SCENES:
        start = time.perf_counter()
        run = ROOT / scene
        out = OUT / scene
        out.mkdir(exist_ok=True)
        job = np.load(run / 'depth/mvsa_job.npz')
        stems = list(job['stems'])
        rec = pycolmap.Reconstruction(run / 'sfm/undistorted/sparse')
        images = {Path(im.name).stem: im for im in rec.images.values()}
        frames = {Path(f['name']).stem: f for f in json.loads((run / 'frames/frames.json').read_text())['frames']}
        h, w = map(int, job['grid'])
        # Six evenly spaced anchors; each gets its i+2 neighbour as a separately inferred view.
        candidates = [i for i in range(10, len(stems)-12)
                      if stems[i] in images and stems[i+2] in images]
        targets = np.linspace(10, len(stems)-13, 6, dtype=int)
        anchors = [min(candidates, key=lambda i: abs(i - target)) for target in targets]
        selected = sorted({v for i in anchors for v in (i, i+2)})
        maps, cameras, observations, metadata = {}, {}, {}, []
        for idx in selected:
            stem = stems[idx]
            im = images[stem]
            camera = rec.cameras[im.camera_id]
            k = np.array([[camera.params[0], 0, camera.params[2] - .5],
                          [0, camera.params[1], camera.params[3] - .5], [0, 0, 1.]])
            E = np.eye(4); E[:3] = im.cam_from_world().matrix()
            sx, sy = w / camera.width, h / camera.height
            kg = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]]) @ k
            cameras[idx] = (E, kg)
            ids = np.array([p.point3D_id for p in im.points2D if p.has_point3D()], dtype=np.int64)
            pts = np.stack([rec.points3D[int(pid)].xyz for pid in ids])
            uv, z = project(pts, E, kg)
            observations[idx] = (ids, uv, z)
            # Do not supply the evaluation counterpart as an explicit DA3 source.
            partner = idx + 2 if idx in anchors else idx - 2
            source = [int(s) for s in job['sources'][idx]
                      if s >= 0 and s != partner and stems[s] in images][:6]
            views = [idx] + source
            paths = [str(run / 'sfm/undistorted/images' / (str(stems[v]) + '.jpg')) for v in views]
            Es, Ks = [], []
            for v in views:
                iv = images[stems[v]]; cv = rec.cameras[iv.camera_id]
                ev = np.eye(4); ev[:3] = iv.cam_from_world().matrix(); Es.append(ev)
                Ks.append([[cv.params[0], 0, cv.params[2]-.5], [0, cv.params[1], cv.params[3]-.5], [0, 0, 1]])
            t = time.perf_counter()
            inp, extr, intr = model._preprocess_inputs(paths, np.stack(Es), np.array(Ks), 504, 'upper_bound_resize')
            images_t, ex_t, in_t = model._prepare_model_inputs(inp, extr, intr)
            norm = model._normalize_extrinsics(ex_t.clone())
            raw = model._run_model_forward(images_t, norm, in_t, [], False, False, 'saddle_balanced')
            pred = model._convert_to_prediction(raw)
            elapsed = time.perf_counter() - t
            depth = pred.depth[0].astype(np.float32)
            # Map target-grid pixel centres through source and DA3's transformed intrinsics.
            kp = intr[0].numpy(); yy, xx = np.indices((h, w), dtype=np.float32)
            mx = (xx - kg[0, 2]) / kg[0, 0] * kp[0, 0] + kp[0, 2]
            my = (yy - kg[1, 2]) / kg[1, 1] * kp[1, 1] + kp[1, 2]
            dm = cv2.remap(depth, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            ids, uv, z = observations[idx]
            d = sample(dm, uv)
            cal = (ids % 2 == 0) & (z > 0) & (d > 0) & np.isfinite(d)
            scale = float(np.median(z[cal] / d[cal])) if cal.sum() >= 10 else None
            if scale is None:
                raise RuntimeError(f'{scene}/{stem}: insufficient calibration points')
            np.savez_compressed(out / f'{stem}.npz', raw_depth=pred.depth, confidence=pred.conf,
                                grid_depth=dm, processed_K=kp, grid_K=kg, world_to_camera=E,
                                input_indices=np.array(views), input_stems=np.array([stems[v] for v in views]),
                                input_world_to_camera=np.stack(Es), input_K=np.array(Ks),
                                processed_intrinsics=intr.numpy(), predicted_extrinsics=pred.extrinsics,
                                calibration_scale=scale)
            maps[idx] = load_depth_maps(run, stem, dm * scale)
            metadata.append({'index': idx, 'stem': str(stem), 'frame': frames[stem], 'sources': [str(stems[v]) for v in source],
                             'calibration_points': int(cal.sum()), 'scale': scale, 'seconds': elapsed})
            print(scene, stem, 'seconds', round(elapsed, 2), 'cal', int(cal.sum()), flush=True)
        results = {b: {'coverage': [], 'held': [], 'common_held': [], 'cross': [], 'cross_textureless': [],
                       'cross_common': [], 'cross_common_textureless': []} for b in ('da3', 'mvs')}
        common_coverage = []
        for idx in selected:
            ds = maps[idx]; ids, uv, z = observations[idx]
            common = np.logical_and.reduce([np.isfinite(d) & (d > 0) for d in ds.values()])
            common_coverage.append(float(common.mean()))
            held = (ids % 2 == 1) & (z > 0)
            samples = {b: sample(d, uv) for b, d in ds.items()}
            common_s = held & np.logical_and.reduce([np.isfinite(d) & (d > 0) for d in samples.values()])
            for b, d in ds.items():
                good = held & np.isfinite(samples[b]) & (samples[b] > 0)
                results[b]['coverage'].append(float((np.isfinite(d) & (d > 0)).mean()))
                results[b]['held'].extend((np.abs(samples[b][good] - z[good]) / z[good]).tolist())
                results[b]['common_held'].extend((np.abs(samples[b][common_s] - z[common_s]) / z[common_s]).tolist())
        for i in anchors:
            j = i + 2; Ei, ki = cameras[i]; Ej, kj = cameras[j]
            rel = Ej @ np.linalg.inv(Ei)
            rgb = cv2.imread(str(run / 'sfm/undistorted/images' / (str(stems[i])+'.jpg')), cv2.IMREAD_GRAYSCALE)
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            mean = cv2.blur(rgb, (11,11)); var = np.maximum(cv2.blur(rgb*rgb, (11,11))-mean*mean, 0)
            textureless = np.sqrt(var) < .03
            yy, xx = np.indices((h,w)); xy = np.stack((xx.ravel(), yy.ravel()), 1)
            pair = {}
            for b in results:
                da = maps[i][b].ravel(); good = np.isfinite(da) & (da > 0)
                ray = np.stack(((xy[:,0]-ki[0,2])/ki[0,0], (xy[:,1]-ki[1,2])/ki[1,1], np.ones(len(xy))),1)
                q = (ray * da[:,None]) @ rel[:3,:3].T + rel[:3,3]
                uv = q[:,:2] / np.maximum(q[:,2:3],1e-9) * np.array([kj[0,0],kj[1,1]]) + kj[:2,2]
                found = sample(maps[j][b], uv)
                good &= (q[:,2] > 0) & np.isfinite(found) & (found > 0)
                err = np.abs(q[:,2] - found) / np.maximum(found,1e-9)
                results[b]['cross'].extend(err[good].tolist())
                results[b]['cross_textureless'].extend(err[good & textureless.ravel()].tolist())
                pair[b] = (good, err)
            common = np.logical_and.reduce([pair[b][0] for b in results])
            for b in results:
                results[b]['cross_common'].extend(pair[b][1][common].tolist())
                results[b]['cross_common_textureless'].extend(pair[b][1][common & textureless.ravel()].tolist())
        report = {'scene': scene, 'anchors': anchors, 'metadata': metadata,
                  'common_coverage_mean': float(np.mean(common_coverage)),
                  'elapsed_s': time.perf_counter()-start, 'backends': {}}
        for b, row in results.items():
            report['backends'][b] = {'coverage_mean': float(np.mean(row['coverage'])),
                                      **{k: stats(row[k]) for k in ('held','common_held','cross','cross_textureless',
                                                                      'cross_common','cross_common_textureless')}}
        (out / 'results.json').write_text(json.dumps(report, indent=2))
        summary[scene] = report
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
