"""Record hashes of reference inputs, raw outputs, code and model weights."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(os.environ['WP2_ROOT']) / 'review_fix'
ROOT = Path(os.environ['SPACEGEN_RUNS'])
OLD = HERE.parent / 'da3_benchmark'
SCRIPTS = Path(__file__).resolve().parent
files = [SCRIPTS / x for x in ('prepare.py', 'infer_mvsa.py', 'recompute.py', 'verify.py', 'manifest.py')]
files += [Path(os.environ['MVSANYWHERE_WEIGHTS']) / 'mvsanywhere_hero.ckpt',
          Path(os.environ['MVSANYWHERE_REPO']) / 'hubconf.py']
files += sorted((HERE / 'cache/torch/hub/checkpoints').glob('*.pth'))
files += [Path(os.environ['DA3_CHECKPOINT'])]
for scene in ('vyas_room_r2', 'room_m_block_v4', 'new_home_r2'):
    run = ROOT / scene
    meta = json.loads((OLD / scene / 'results.json').read_text())
    files += [run / 'frames/frames.json', run / 'depth/mvsa_job.npz', OLD / scene / 'results.json']
    files += sorted((run / 'sfm/undistorted/sparse').glob('*.bin'))
    for row in meta['metadata']:
        stem = row['stem']
        files += [OLD / scene / f'{stem}.npz', run / 'depth/mvs' / f'{stem}.npy',
                  HERE / scene / f'{stem}_job.npz', HERE / scene / f'{stem}_mvsa.npz']
    files += [HERE / scene / 'mvsa_manifest.json', HERE / scene / 'recomputed.json']

def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

(HERE / 'artifact_hashes.json').write_text(json.dumps({str(p): sha(p) for p in files}, indent=2))
print('hashed', len(files), 'files; source image hashes are in each mvsa_manifest.json')
