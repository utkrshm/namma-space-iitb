"""Record hashes of reference inputs, raw outputs, code and model weights."""

import hashlib
import json
import os
from pathlib import Path

import torch
from da3_safety import protect, require_absent

SCRIPTS = Path(__file__).resolve().parent
REQUIRED_HUB_CHECKPOINTS = (
    'dinov2_vitb14_pretrain.pth',
    'resnet18_lpf4_finetune-8cc58f59.pth',
)


def auxiliary_checkpoints():
    """Use the same TORCH_HOME / XDG_CACHE_HOME precedence as Torch Hub."""
    directory = Path(torch.hub.get_dir()) / 'checkpoints'
    missing = [directory / name for name in REQUIRED_HUB_CHECKPOINTS
               if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing Torch Hub checkpoints: {missing}')

    return sorted(directory.glob('*.pth'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    here = Path(os.environ['WP2_ROOT']) / 'review_fix'
    root = Path(os.environ['SPACEGEN_RUNS'])
    old = here.parent / 'da3_benchmark'
    protect(here, root)
    require_absent(here / 'artifact_hashes.json')
    files = [SCRIPTS / x for x in ('prepare.py', 'infer_mvsa.py', 'recompute.py', 'verify.py', 'manifest.py')]
    files += [Path(os.environ['MVSANYWHERE_WEIGHTS']) / 'mvsanywhere_hero.ckpt',
              Path(os.environ['MVSANYWHERE_REPO']) / 'hubconf.py']
    files += auxiliary_checkpoints()
    files += [Path(os.environ['DA3_CHECKPOINT'])]

    for scene in ('vyas_room_r2', 'room_m_block_v4', 'new_home_r2'):
        run = root / scene
        meta = json.loads((old / scene / 'results.json').read_text())
        files += [run / 'frames/frames.json', run / 'depth/mvsa_job.npz', old / scene / 'results.json']
        files += sorted((run / 'sfm/undistorted/sparse').glob('*.bin'))
        for row in meta['metadata']:
            stem = row['stem']
            files += [old / scene / f'{stem}.npz', run / 'depth/mvs' / f'{stem}.npy',
                      here / scene / f'{stem}_job.npz', here / scene / f'{stem}_mvsa.npz']
        files += [here / scene / 'mvsa_manifest.json', here / scene / 'recomputed.json']

    (here / 'artifact_hashes.json').write_text(json.dumps({str(p): sha(p) for p in files}, indent=2))
    print('hashed', len(files), 'files; source image hashes are in each mvsa_manifest.json')


if __name__ == '__main__':
    main()
