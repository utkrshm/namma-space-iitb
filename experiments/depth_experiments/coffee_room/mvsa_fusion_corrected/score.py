"""Score matched dense predictions on one shared reference mask, no fitting."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from corrected_run import (
    BASE,
    DATA,
    NEW,
    OUT,
    protect_configured_inputs,
    require_absent,
    validate_output,
)
from evaluate import metrics, native_normal_metrics, read_reference, resize_depth, strata, valid

ARMS = ('raw_mvsanywhere', 'mono_first', 'mono_first_metric', 'stereo_first', 'stereo_first_metric') + NEW
LABELS = {name: f'own_mvs_{name}' if name in ('mono_first', 'mono_first_metric', 'stereo_first', 'stereo_first_metric') else name for name in ARMS}


def main(track):
    if track not in ('exhaustive', 'supplied'):
        raise ValueError(f'Unknown track: {track}')
    validate_output(OUT / track, DATA)
    protect_configured_inputs(OUT / track)
    destination = OUT / track / 'scores.json'
    require_absent(destination)
    src = BASE / 'full_runs' / track
    pred = OUT / track / 'predictions'
    calibration = json.loads((src / 'shared_scale.json').read_text())
    scale = calibration['scale_m_per_unit']
    test = [Path(x).stem for x in (DATA / 'test.txt').read_text().split()]
    assert not set(test) & set(calibration['train_frame_ids'])
    camera = json.loads((DATA / 'transformations_colmap.json').read_text())
    report = {'scale': scale, 'frames': {}, 'excluded': {},
              'arm_sources': {LABELS[name]: {'directory': name, 'stereo_backend':
                  'own_mvs' if LABELS[name].startswith('own_mvs_') else 'mvsanywhere'} for name in ARMS}}
    for stem in test:
        reference = DATA / 'reference_depth' / f'{stem}.png'
        missing = [a for a in ARMS if not (pred / a / f'{stem}.npy').exists()]
        if not reference.exists() or missing:
            report['excluded'][stem] = {'reference_missing': not reference.exists(), 'missing_arms': missing}
            continue
        ref = read_reference(reference)
        native = {a: np.load(pred / a / f'{stem}.npy') for a in ARMS}
        maps = {a: resize_depth(z, ref.shape) * scale for a, z in native.items()}
        common = valid(ref)
        for z in maps.values():
            common &= valid(z)
        rgb = cv2.imread(str(DATA / 'images' / f'{stem}.jpg'))
        if rgb is None:
            raise ValueError(f'Missing RGB for {stem}')
        if rgb.shape[:2] != ref.shape:
            rgb = cv2.resize(rgb, ref.shape[::-1], interpolation=cv2.INTER_AREA)
        regions = strata(ref, rgb)
        regions['all'] = np.ones(ref.shape, bool)
        regions['rgb_interior_gradient_lt_100'] = ~regions['rgb_edge_gradient_ge_100']
        entry = {'common_pixels': int(common.sum()), 'reference_pixels': int(valid(ref).sum()), 'arms': {}}
        for name in ARMS:
            item = {region: metrics(maps[name], ref, common & mask) for region, mask in regions.items()}
            confidence_path = pred / name / 'confidence' / f'{stem}.npy'
            if confidence_path.exists():
                confidence = resize_depth(np.load(confidence_path), ref.shape)
                item['confidence_ge_0.5'] = metrics(maps[name], ref, common & (confidence >= 0.5))
            item['normal'] = native_normal_metrics(native[name], ref, common, camera)
            entry['arms'][LABELS[name]] = item
        report['frames'][stem] = entry
        print(track, stem, flush=True)
    destination.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tracks', nargs='*', choices=('exhaustive', 'supplied'))
    args = parser.parse_args()
    cv2.setNumThreads(4)
    for track in args.tracks or ('exhaustive', 'supplied'):
        main(track)
