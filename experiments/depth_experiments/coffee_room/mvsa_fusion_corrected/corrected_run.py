"""Corrected CPU fusion of cached MVSAnywhere depths for each selected track."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'stereo'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import configured, protect_configured_inputs, require_absent, validate_output
from spacegen.depth import tilted_inverse_depth
from spacegen.depth_fusion import FusionSettings, fuse, textureless_map

from stereo_primary_independent import independent_depth

BASE = configured('EVAL_OUT')
DATA = configured('EVAL_DATA')
OUT = BASE / 'mvsa_fusion_corrected'
OLD = ('raw_mvsanywhere', 'own_mvs', 'mono_first', 'mono_first_metric', 'stereo_first', 'stereo_first_metric')
NEW = ('mvsa_mono_first', 'mvsa_mono_first_metric', 'mvsa_stereo_first', 'mvsa_stereo_first_metric')


def run(track):
    if track not in ('exhaustive', 'supplied'):
        raise ValueError(f'Unknown track: {track}')
    validate_output(OUT / track, DATA)
    protect_configured_inputs(OUT / track)
    src = BASE / 'full_runs' / track
    dep = src / 'intermediates/sfm_component_depth'
    dest = OUT / track
    pred = dest / 'predictions'
    require_absent(dest)
    pred.mkdir(parents=True, exist_ok=False)
    for name in OLD:
        (pred / name).symlink_to(src / 'predictions' / name, target_is_directory=True)
    for name in NEW:
        (pred / name).mkdir()
    fits = json.loads((dep / 'alignment.json').read_text())
    scales = json.loads((dep / 'metric/scale.json').read_text())
    job = np.load(src / 'depth/mvsa_job.npz')
    missing, counts = [], {name: 0 for name in NEW}
    for stem in job['stems']:
        stem = str(stem)
        if Path(stem).name != stem:
            raise ValueError(f'Invalid frame ID: {stem}')
        raw = np.load(src / 'depth/mvsa' / f'{stem}.npy').astype(np.float32)
        published = np.load(src / 'predictions/raw_mvsanywhere' / f'{stem}.npy')
        assert np.array_equal(raw, published), stem
        assert raw.ndim == 2 and np.isfinite(raw).all() and (raw >= 0).all()
        if stem not in fits:
            missing.append(stem)
            continue
        mono = np.load(dep / f'{stem}.npy')
        fitted = tilted_inverse_depth(mono, fits[stem])
        image = DATA / 'images' / f'{stem}.jpg'
        rgb = cv2.imread(str(image))
        if rgb is None:
            raise ValueError(f'missing RGB {image}')
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        blank = textureless_map(cv2.resize(rgb, raw.shape[::-1], interpolation=cv2.INTER_AREA), 0.05)
        entry = scales.get(stem)
        metric = np.load(dep / 'metric' / f'{stem}.npy') if entry else None
        for use_metric in (False, True):
            if use_metric and entry is None:
                continue
            inv = 1 / np.maximum(metric * entry['scale'], 1e-12) if use_metric else None
            result = fuse(mono, fitted, raw, textureless=blank, metric_inverse=inv,
                          near=entry['near'] if use_metric else None,
                          settings=FusionSettings(stereo='mvsanywhere'), stereo_name='mvsanywhere')
            if result is not None:
                name = 'mvsa_mono_first_metric' if use_metric else 'mvsa_mono_first'
                folder = pred / name
                np.save(folder / f'{stem}.npy', result.depth)
                for sub, arr in [('confidence', result.confidence), ('source_map', result.source_map),
                                 ('stereo_mask', result.stereo_mask), ('normals_source_depth', result.normals_source_depth)]:
                    (folder / sub).mkdir(exist_ok=True)
                    np.save(folder / sub / f'{stem}.npy', arr)
                counts[name] += 1
        depth, confidence, support, trusted = independent_depth(raw, fitted, blank)
        folder = pred / 'mvsa_stereo_first'
        np.save(folder / f'{stem}.npy', depth)
        for sub, arr in [('confidence', confidence), ('support', support), ('trusted', trusted)]:
            (folder / sub).mkdir(exist_ok=True)
            np.save(folder / sub / f'{stem}.npy', arr)
        counts['mvsa_stereo_first'] += 1
        if entry:
            inverse = np.where(depth > 0, 1 / np.maximum(depth, 1e-12), 0)
            metric_inverse = 1 / np.maximum(metric * entry['scale'], 1e-12)
            eligible = ((raw == 0) & (metric > 0) & (inverse > 0)
                        & ((inverse > entry['near']) | (metric_inverse > entry['near'])))
            weight = 0.3 * cv2.GaussianBlur(eligible.astype(np.float32), (0, 0), 3) * eligible
            adapted = (1 - weight) * inverse + weight * metric_inverse
            adapted = np.where(adapted > 0, 1 / np.maximum(adapted, 1e-12), 0).astype(np.float32)
            np.save(pred / 'mvsa_stereo_first_metric' / f'{stem}.npy', adapted)
            counts['mvsa_stereo_first_metric'] += 1
    (dest / 'fusion_counts.json').write_text(json.dumps({'component_frames': len(job['stems']),
        'missing_fit': missing, 'counts': counts, 'mvsa_input_equal_to_published': True,
        'stereo_backend': {name: 'mvsanywhere' for name in NEW},
        'legacy_own_mvs_arms': ['mono_first', 'mono_first_metric', 'stereo_first', 'stereo_first_metric']}, indent=2) + '\n')
    print(track, counts, 'missing fits', len(missing), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tracks', nargs='*', choices=('exhaustive', 'supplied'))
    args = parser.parse_args()
    cv2.setNumThreads(4)
    for track in args.tracks or ('exhaustive', 'supplied'):
        run(track)
