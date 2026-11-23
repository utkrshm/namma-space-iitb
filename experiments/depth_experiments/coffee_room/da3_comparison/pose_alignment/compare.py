"""Apply the official DA3 input-pose alignment to saved outputs and score them."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from depth_anything_3.api import DepthAnything3
from depth_anything_3.specs import Prediction
from depth_anything_3.utils.pose_align import align_poses_umeyama

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from da3_evaluate import (
    DATA,
    TRACK,
    prediction_arms,
    protect_configured_inputs,
    reference,
    score,
    valid,
    validate_output,
)
from da3_evaluate import OUT as PARENT

OUT = PARENT / 'pose_alignment'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def resize(depth, shape):
    return cv2.resize(depth, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def main():
    protect_configured_inputs(OUT)
    validate_output(OUT, DATA)
    manifest = json.loads((PARENT / 'manifest.json').read_text())
    test_ids = set((DATA / 'test.txt').read_text().split())
    assert manifest['status'] == 'complete' and manifest['train'] and manifest['test']
    if any(Path(stem).name != stem or stem in ('.', '..') for stem in manifest['train'] + manifest['test']):
        raise ValueError('Invalid frame ID in DA3 manifest')
    assert not (set(manifest['train']) & test_ids)
    assert set(manifest['test']) <= test_ids
    if manifest.get('replay'):
        assert len(manifest['train']) == 24 and len(manifest['test']) == 27
    from depth_anything_3 import api
    source = Path(api.__file__).resolve().parents[2]
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=all', '--', 'src/depth_anything_3'], text=True)
    if revision != manifest['source_revision'] or dirty:
        raise ValueError('DA3 source does not match clean inference revision')
    OUT.mkdir(parents=True, exist_ok=False)
    aligned_dir = OUT / 'aligned'
    aligned_dir.mkdir(exist_ok=True)
    info = {}
    for stem in manifest['train'] + manifest['test']:
        source = PARENT / 'raw' / (stem + '.npz')
        with np.load(source) as data:
            depth = data['depth']
            pred_ext = data['predicted_world_to_camera']
            # InputProcessor casts supplied arrays to torch.float32 before alignment.
            input_ext = torch.from_numpy(data['input_world_to_camera'].astype(np.float32))
            intr = torch.from_numpy(data['processed_K'])
            confidence = data['confidence']
            assert depth.shape[0] == len(input_ext) == len(pred_ext) and len(input_ext) >= 3
            assert list(data['input_stems']) == manifest['frames'][stem]['views']
            rotation, translation, scale, aligned_ext = align_poses_umeyama(
                pred_ext, input_ext.numpy(), ransac=len(input_ext) >= 10, return_aligned=True, random_state=42
            )
            assert np.isfinite(scale) and scale > 0
            pred = Prediction(depth=depth.copy(), is_metric=0, conf=confidence.copy(),
                              extrinsics=pred_ext.copy())
            # Exact official API method; no model instance or inference is needed.
            result = DepthAnything3._align_to_input_extrinsics_intrinsics(
                None, input_ext, intr, pred, align_to_input_ext_scale=True
            )
            assert np.allclose(result.depth, depth / scale, rtol=1e-6, atol=0)
            assert np.array_equal(result.extrinsics, input_ext.numpy()[:, :3, :])
            np.savez_compressed(aligned_dir / (stem + '.npz'), depth=result.depth,
                                confidence=result.conf, input_stems=data['input_stems'],
                                input_world_to_camera=input_ext.numpy(),
                                predicted_world_to_camera=pred_ext, processed_K=intr.numpy(),
                                umeyama_scale=scale, rotation=rotation, translation=translation,
                                aligned_input_world_to_camera=aligned_ext)
            # Fit residual is in predicted-camera units; it is not an accuracy claim.
            estimated_centres = np.linalg.inv(aligned_ext)[:, :3, 3]
            pred_44 = np.tile(np.eye(4), (len(pred_ext), 1, 1))
            pred_44[:, :3, :4] = pred_ext
            predicted_centres = np.linalg.inv(pred_44)[:, :3, 3]
            residuals = np.linalg.norm(estimated_centres - predicted_centres, axis=1)
            info[stem] = {'scale_input_to_predicted': float(scale),
                          'depth_factor_predicted_to_sfm': float(1 / scale),
                          'camera_center_residual_median_predicted_units': float(np.median(residuals)),
                          'source_sha256': sha(source), 'aligned_sha256': sha(aligned_dir / (stem + '.npz'))}

    def prediction(stem, arm, shape):
        path = (PARENT / 'raw' if arm == 'raw' else aligned_dir) / (stem + '.npz')
        with np.load(path) as data:
            return resize(data['depth'][0], shape)

    votes = {'raw': {}, 'aligned': {}}
    for stem in manifest['train']:
        ref = reference(stem)[::4, ::4]
        for arm, arm_votes in votes.items():
            p = prediction(stem, arm, (994, 738))[::4, ::4]
            mask = valid(ref) & valid(p)
            arm_votes[stem] = float(np.median(ref[mask] / p[mask]))
    scales = {arm: float(np.median(list(v.values()))) for arm, v in votes.items()}
    sfm_scale = json.loads((TRACK / 'shared_scale.json').read_text())['scale_m_per_unit']
    calibration = {'method': 'median of per-frame median Faro/prediction ratios, stride-4 valid pixels',
                   'train_ids': manifest['train'], 'da3_scales_m_per_depth_unit': scales,
                   'train_frame_diagnostic_ratios': votes, 'sfm_scale_m_per_unit': sfm_scale,
                   'sfm_scale_source': str(TRACK / 'shared_scale.json')}
    (OUT / 'calibration.json').write_text(json.dumps(calibration, indent=2))

    # No-reference comparison of identical images inferred in different contexts.
    context = {'raw': {}, 'aligned': {}}
    for stem in manifest['train'] + manifest['test']:
        with np.load(PARENT / 'raw' / (stem + '.npz')) as archive:
            views = list(archive['input_stems'])
        for other in views[1:]:
            if other not in manifest['frames']:
                continue
            for arm, ratios in context.items():
                root = PARENT / 'raw' if arm == 'raw' else aligned_dir
                with np.load(root / (stem + '.npz')) as a, np.load(root / (other + '.npz')) as b:
                    one = a['depth'][views.index(other)]
                    two = b['depth'][0]
                    mask = valid(one) & valid(two)
                    ratios[stem + '->' + other] = float(np.median(one[mask] / two[mask]))

    arms = prediction_arms(TRACK, os.environ.get('EVAL_R1_PREDICTIONS'))
    rows = []
    chosen = {manifest['test'][0], manifest['test'][len(manifest['test'])//2], manifest['test'][-1]}
    for stem in manifest['test']:
        ref = reference(stem)
        depths = {'da3_' + arm: prediction(stem, arm, ref.shape) * scales[arm] for arm in scales}
        for arm, path in arms.items():
            native = np.load(path / (stem + '.npy')).astype(np.float32)
            depths[arm] = cv2.resize(native, (ref.shape[1], ref.shape[0]),
                                     interpolation=cv2.INTER_NEAREST_EXACT) * (1 if arm == 'metric_mono' else sfm_scale)
        refmask = valid(ref)
        own = {name: refmask & valid(depth) for name, depth in depths.items()}
        dense = np.logical_and.reduce([m for name, m in own.items() if name != 'own_mvs'])
        all_common = np.logical_and.reduce(list(own.values()))
        row = {'frame': stem, 'reference_pixels': int(refmask.sum()), 'dense_pixels': int(dense.sum()),
               'all_common_pixels': int(all_common.sum()), 'arms': {}}
        for arm, depth in depths.items():
            row['arms'][arm] = {'coverage': float(own[arm].sum() / refmask.sum()),
                                'own_valid': score(depth, ref, own[arm]),
                                'dense_common': score(depth, ref, dense) if arm != 'own_mvs' else None,
                                'all_common': score(depth, ref, all_common)}
        rows.append(row)
        if stem in chosen:
            visual(stem, ref, depths)
    summary = {}
    for arm in rows[0]['arms']:
        summary[arm] = {'median_coverage': float(np.median([r['arms'][arm]['coverage'] for r in rows]))}
        for group in ('own_valid', 'dense_common', 'all_common'):
            if group == 'dense_common' and arm == 'own_mvs':
                continue
            summary[arm][group] = {key: float(np.median([r['arms'][arm][group][key] for r in rows]))
                                   for key in ('absrel', 'rmse_m', 'delta1')}
    report = {'summary': summary, 'per_frame': rows, 'context_ratios': context,
              'context_ratio_quantiles_min_p10_p50_p90_max': {
                  a: np.quantile(list(v.values()), [0, .1, .5, .9, 1]).tolist() if v else [] for a, v in context.items()},
              'dense_common_reference_fraction': sum(r['dense_pixels'] for r in rows) / sum(r['reference_pixels'] for r in rows),
              'all_common_reference_fraction': sum(r['all_common_pixels'] for r in rows) / sum(r['reference_pixels'] for r in rows)}
    (OUT / 'comparison.json').write_text(json.dumps(report, indent=2))
    (OUT / 'pose_alignment.json').write_text(json.dumps({'frames': info,
        'algorithm': 'official API align_to_input_ext_scale=True; RANSAC enabled for >=10 views',
        'method': 'align supplied SfM camera centres to DA3-predicted centres by Umeyama Sim(3), divide raw depth by that scale',
        'original_manifest_sha256': sha(PARENT / 'manifest.json')}, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ('per_frame', 'context_ratios')}, indent=2))
    print('calibration', scales, 'context pairs', len(context['raw']))


def visual(stem, ref, depths):
    rgb = cv2.cvtColor(cv2.imread(str(DATA / 'images' / (stem + '.jpg'))), cv2.COLOR_BGR2RGB)
    labels = [('da3_raw', 'DA3 raw'), ('da3_aligned', 'DA3 pose-aligned'),
              ('r1_splat', 'R1 splat'), ('raw_mvsanywhere', 'Niantic MVSAnywhere'),
              ('mono_first', 'Mono-first'), ('stereo_first', 'Stereo-first')]
    labels = [(name, label) for name, label in labels if name in depths]
    fig, axes = plt.subplots(2, len(labels) + 2, figsize=(27, 9), constrained_layout=True)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title(stem + ' RGB')
    image = axes[0, 1].imshow(np.ma.masked_where(~valid(ref), ref), vmin=0, vmax=8, cmap='viridis')
    rv = ref[valid(ref)]
    axes[0, 1].set_title(f'Faro Z {rv.min():.3f}–{rv.max():.3f} m\ncenter: {ref[497, 369]:.3f} m')
    axes[1, 0].axis('off')
    axes[1, 1].axis('off')
    for col, (name, label) in enumerate(labels, 2):
        depth = depths[name]
        axes[0, col].imshow(np.ma.masked_where(~valid(depth), depth), vmin=0, vmax=8, cmap='viridis')
        axes[0, col].set_title(label)
        error = np.ma.masked_where(~(valid(depth) & valid(ref)), np.abs(depth-ref))
        error_image = axes[1, col].imshow(error, vmin=0, vmax=1, cmap='magma')
        axes[1, col].set_title('|error|, m')
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=list(axes[0, 1:]), fraction=.012, label='Camera Z depth (m), 0–8')
    fig.colorbar(error_image, ax=list(axes[1, 2:]), fraction=.012, label='Absolute depth error (m), 0–1')
    fig.savefig(OUT / (stem + '_comparison.png'), dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    main()
