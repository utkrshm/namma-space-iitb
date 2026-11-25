"""Audit cached New Home WP2 inputs and replay the frozen fallback read-only."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from spacegen.depth_fusion import splat_depth_prior
from spacegen.sfm.solve import load_solution

SCENE = Path('/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/new_home_r2')
OUT = Path('/home/utkarsh/namma-space-iitb-vyas/outputs/new_home/sfm-loader-diagnostics-20261125-004433')
LABELS = SCENE.parent / 'r2/wp4/labels_new_home_r2.json'


def main():
    original = json.loads((OUT / 'diagnostics.json').read_text())
    solution = load_solution(SCENE / 'sfm', SCENE / 'frames')
    loader = original['loader']
    depth_dir = SCENE / 'depth'
    rows = []
    for image in solution.image_paths:
        stem = image.stem
        mono = depth_dir / f'{stem}.npy'
        mvsa = depth_dir / 'mvsa' / f'{stem}.npy'
        entry = {'id': stem, 'mono_present': mono.is_file(), 'mvsa_present': mvsa.is_file()}
        try:
            prior = splat_depth_prior(depth_dir, stem, image=image)
            if prior is None:
                entry['status'] = 'no depth grid'
            else:
                entry.update(
                    status='replayed',
                    grid=list(prior.depth.shape),
                    raw_valid=int(prior.stereo_mask.sum()),
                    filled=int(prior.fallback_mask.sum()),
                    remaining=int((~np.isfinite(prior.depth) | (prior.depth <= 0)).sum()),
                    fallback_activated=bool(prior.fallback_activated),
                )
        except (ValueError, OSError, KeyError) as exc:
            entry.update(status='error', error=str(exc))
        rows.append(entry)

    hand = json.loads(LABELS.read_text())
    labels = []
    loaded = {Path(name).stem for name in loader['loaded_names']}
    for opening in hand['openings']:
        stems = opening.get('stems', [])
        labels.append({'id': opening['id'], 'kind': opening['kind'],
                       'sure': opening.get('sure'), 'labelled_frames': stems,
                       'retained_frames': [s for s in stems if s in loaded],
                       'not_retained_frames': [s for s in stems if s not in loaded]})

    statuses = Counter(row['status'] for row in rows)
    result = {
        'scene': str(SCENE), 'loader_count': len(rows), 'rows': rows,
        'summary': {
            'statuses': dict(statuses),
            'mvsa_files': sum(r['mvsa_present'] for r in rows),
            'mono_files': sum(r['mono_present'] for r in rows),
            'replayed_fallback_activated_frames': sum(r.get('fallback_activated', False) for r in rows),
            'replayed_fallback_filled_frames': sum(r.get('filled', 0) > 0 for r in rows),
            'replayed_fallback_filled_pixels': sum(r.get('filled', 0) for r in rows),
            'replayed_remaining_hole_frames': sum(r.get('remaining', 0) > 0 for r in rows),
            'replayed_remaining_hole_pixels': sum(r.get('remaining', 0) for r in rows),
        },
        'opening_samples': labels,
        'limitations': [
            'Replay uses currently saved arrays and frozen fallback code; it is not evidence of what a historical training run consumed.',
            'Hand-labelled stems are a small, non-exhaustive sample; absence is not proof that a surface was not visible.',
            'This checks filename coverage and depth validity, not independent correctness of poses, depth, source-view quality, or full surface coverage.',
        ],
    }
    (OUT / 'wp2-replay.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['summary'], indent=2))
    print('Saved', OUT / 'wp2-replay.json')


if __name__ == '__main__':
    main()
