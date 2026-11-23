"""Historical raw-DA3 train-only scale and paired held-out depth evaluation."""
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import protect_configured_inputs, validate_output

BASE = Path(os.environ.get('EVAL_OUT', 'outputs/evaluation/coffee_room_long')).expanduser()
DATA = Path(os.environ.get('EVAL_DATA', 'data/coffee_room/iphone/long_capture')).expanduser()
OUT = BASE / 'da3_comparison'
TRACK = BASE / 'full_runs/exhaustive'


def valid(d):
    return np.isfinite(d) & (d > 0)


def reference(stem):
    raw = cv2.imread(str(DATA / 'reference_depth' / (stem + '.png')), cv2.IMREAD_UNCHANGED)
    assert raw is not None and raw.dtype == np.uint16 and raw.shape == (994, 738)
    return raw.astype(np.float32) / 1000


def da3(stem, shape):
    raw = np.load(OUT / 'raw' / (stem + '.npz'))['depth'][0]
    # No crop: both DA3 image resizes are pixel-center preserving. Map directly
    # between native prediction and original image coordinates, not processed K.
    return cv2.resize(raw, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def score(pred, ref, mask):
    p, r = pred[mask].astype(np.float64), ref[mask].astype(np.float64)
    if not len(p):
        return None
    err = np.abs(p-r)
    rel = err/r
    return {'pixels': len(p), 'absrel': float(rel.mean()),
            'rmse_m': float(np.sqrt(np.mean(err**2))),
            'delta1': float(np.mean(np.maximum(p/r, r/p) < 1.25)),
            'abs_error_m_q50_q90_q95': np.quantile(err, [.5, .9, .95]).tolist(),
             'absrel_q50_q90_q95': np.quantile(rel, [.5, .9, .95]).tolist()}


def prediction_arms(track, r1=None):
    arms = {p.name: p for p in (track / 'predictions').iterdir() if p.is_dir()}
    if r1 is not None:
        r1 = Path(r1)
        if not r1.is_dir():
            raise ValueError(f'R1 predictions not found: {r1}')
        arms['r1_splat'] = r1
    return arms


def main():
    protect_configured_inputs(OUT)
    validate_output(OUT, DATA)
    for name in ('calibration.json', 'comparison.json'):
        path = OUT / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Refusing to overwrite {path}')
    manifest = json.loads((OUT / 'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    test = set((DATA / 'test.txt').read_text().split())
    assert manifest['train'] and manifest['test'] and not test.intersection(manifest['train'])
    assert set(manifest['test']) <= test and not set(manifest['test']) & set(manifest['train'])
    if manifest.get('replay'):
        assert len(manifest['train']) == 24 and len(manifest['test']) == 27
    for stem in (manifest['test'][0], manifest['test'][len(manifest['test']) // 2], manifest['test'][-1]):
        if Path(stem).name != stem:
            raise ValueError(f'Invalid frame ID: {stem}')
        path = OUT / f'{stem}_comparison.png'
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Refusing to overwrite {path}')
    fits = {}
    for stem in manifest['train']:
        ref = reference(stem)[::4, ::4]
        pred = da3(stem, (994, 738))[::4, ::4]
        mask = valid(ref) & valid(pred)
        fits[stem] = float(np.median(ref[mask] / pred[mask]))
    scale = float(np.median(list(fits.values())))
    scale_sfm = json.loads((TRACK / 'shared_scale.json').read_text())['scale_m_per_unit']
    (OUT / 'calibration.json').write_text(json.dumps({'da3_m_per_raw_unit': scale,
        'method': 'median of per-frame medians of Faro/prediction, stride-4 pixels; no test reference used',
        'per_train_frame_diagnostic_ratios': fits, 'sfm_m_per_unit': scale_sfm,
        'sfm_provenance': str(TRACK / 'shared_scale.json')}, indent=2))

    # Compare the same RGB prediction as target in one context and source in
    # another, without looking at Faro; no factors are applied in scoring.
    context = {}
    for target in manifest['train'] + manifest['test']:
        archive = np.load(OUT / 'raw' / (target + '.npz'))
        views = list(archive['input_stems'])
        for other in views[1:]:
            if other not in manifest['frames']:
                continue
            other_depth = np.load(OUT / 'raw' / (other + '.npz'))['depth'][0]
            this_depth = archive['depth'][views.index(other)]
            mask = valid(this_depth) & valid(other_depth)
            context[target + '->' + other] = float(np.median((this_depth / other_depth)[mask]))

    arms = prediction_arms(TRACK, os.environ.get('EVAL_R1_PREDICTIONS'))
    rows = []
    samples = {}
    for stem in manifest['test']:
        ref = reference(stem)
        values = {'da3': da3(stem, ref.shape) * scale}
        for name, directory in arms.items():
            native = np.load(directory / (stem + '.npy')).astype(np.float32)
            values[name] = cv2.resize(native, (ref.shape[1], ref.shape[0]),
                                      interpolation=cv2.INTER_NEAREST_EXACT) * (1 if name == 'metric_mono' else scale_sfm)
        refmask = valid(ref)
        full = {name: refmask & valid(d) for name, d in values.items()}
        common_all = np.logical_and.reduce(list(full.values()))
        dense = np.logical_and.reduce([mask for name, mask in full.items() if name != 'own_mvs'])
        row = {'frame': stem, 'reference_pixels': int(refmask.sum()),
               'reference_m_min_q50_q95_max': [float(np.min(ref[refmask])), *np.quantile(ref[refmask], [.5, .95]).tolist(), float(np.max(ref[refmask]))],
               'reference_samples_m': {f'{x},{y}': float(ref[y, x]) for x, y in [(369, 497), (185, 248), (553, 745)]},
               'dense_common_pixels': int(dense.sum()), 'all_common_pixels': int(common_all.sum()), 'arms': {}}
        for name, pred in values.items():
            row['arms'][name] = {'coverage': float(full[name].sum()/refmask.sum()),
                                 'own_valid': score(pred, ref, full[name]),
                                 'dense_common': score(pred, ref, dense) if name != 'own_mvs' else None,
                                 'all_common': score(pred, ref, common_all)}
        rows.append(row)
        if stem in {manifest['test'][0], manifest['test'][len(manifest['test'])//2], manifest['test'][-1]}:
            samples[stem] = (ref, values)

    summary = {}
    for name in list(arms) + ['da3']:
        summary[name] = {}
        for group in ('own_valid', 'dense_common', 'all_common'):
            if group == 'dense_common' and name == 'own_mvs':
                continue
            summary[name][group] = {key: float(np.median([r['arms'][name][group][key] for r in rows]))
                                    for key in ('absrel', 'rmse_m', 'delta1')}
        summary[name]['median_coverage'] = float(np.median([r['arms'][name]['coverage'] for r in rows]))
    result = {'scale': scale, 'context_ratios': context,
              'context_ratio_quantiles': np.quantile(list(context.values()), [0, .1, .5, .9, 1]).tolist() if context else [],
              'dense_common_reference_fraction': sum(r['dense_common_pixels'] for r in rows)/sum(r['reference_pixels'] for r in rows),
              'all_common_reference_fraction': sum(r['all_common_pixels'] for r in rows)/sum(r['reference_pixels'] for r in rows),
              'summary': summary, 'per_frame': rows}
    (OUT / 'comparison.json').write_text(json.dumps(result, indent=2))

    labels = [('r1_splat', 'R1 splat'), ('da3', 'DA3'), ('raw_mvsanywhere', 'Niantic MVSAnywhere'),
              ('mono_first', 'Mono-first'), ('stereo_first', 'Stereo-first')]
    labels = [(key, label) for key, label in labels if key in samples[next(iter(samples))][1]]
    for stem, (ref, values) in samples.items():
        rgb = cv2.cvtColor(cv2.imread(str(DATA / 'images' / (stem + '.jpg'))), cv2.COLOR_BGR2RGB)
        fig, axes = plt.subplots(2, len(labels) + 2, figsize=(24, 9), constrained_layout=True)
        axes[0, 0].imshow(rgb); axes[0, 0].set_title(stem + ' original RGB')
        im = axes[0, 1].imshow(np.ma.masked_where(~valid(ref), ref), vmin=0, vmax=8, cmap='viridis')
        good_ref = ref[valid(ref)]
        axes[0, 1].set_title(f'Faro Z: {good_ref.min():.3f}–{good_ref.max():.3f} m\ncenter (369,497): {ref[497,369]:.3f} m')
        axes[1, 0].axis('off'); axes[1, 1].axis('off')
        for col, (key, label) in enumerate(labels, start=2):
            d = values[key]
            axes[0, col].imshow(np.ma.masked_where(~valid(d), d), vmin=0, vmax=8, cmap='viridis')
            axes[0, col].set_title(label + ' depth Z (m)')
            error = np.ma.masked_where(~(valid(d) & valid(ref)), np.abs(d-ref))
            errim = axes[1, col].imshow(error, vmin=0, vmax=1, cmap='magma')
            axes[1, col].set_title('|error| m (0–1)')
        for ax in axes.flat:
            ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=list(axes[0, 1:]), fraction=.01, label='camera Z, metres (0–8)')
        fig.colorbar(errim, ax=list(axes[1, 2:]), fraction=.01, label='absolute error, metres')
        fig.savefig(OUT / (stem + '_comparison.png'), dpi=120)
        plt.close(fig)
    print(json.dumps({k: v for k, v in result.items() if k not in ('per_frame', 'context_ratios')}, indent=2))


if __name__ == '__main__':
    main()
