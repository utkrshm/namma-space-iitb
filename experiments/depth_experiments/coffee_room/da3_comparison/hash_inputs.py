"""Record checksums of evaluation inputs and generated DA3 network predictions."""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import protect_configured_inputs, validate_output

BASE = Path(os.environ.get('EVAL_OUT', 'outputs/evaluation/coffee_room_long')).expanduser()
OUT = BASE / 'da3_comparison'
DATA = Path(os.environ.get('EVAL_DATA', 'data/coffee_room/iphone/long_capture')).expanduser()
SCRIPTS = Path(__file__).resolve().parent


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def main():
    protect_configured_inputs(OUT)
    validate_output(OUT, DATA)
    destination = OUT / 'sha256.json'
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    manifest = json.loads((OUT / 'manifest.json').read_text())
    paths = [DATA / 'test.txt', DATA / 'transformations_colmap.json',
             BASE / 'full_runs/exhaustive/depth/mvsa_job.npz',
             BASE / 'full_runs/exhaustive/shared_scale.json']
    for stem in manifest['train'] + manifest['test']:
        paths += [DATA / 'reference_depth' / (stem + '.png'), OUT / 'raw' / (stem + '.npz')]
    for stem in manifest['test']:
        paths += [p / (stem + '.npy') for p in (BASE / 'full_runs/exhaustive/predictions').iterdir() if p.is_dir()]
        if os.environ.get('EVAL_R1_PREDICTIONS'):
            paths.append(Path(os.environ['EVAL_R1_PREDICTIONS']) / (stem + '.npy'))
    paths += [SCRIPTS / p for p in ('infer.py', 'da3_evaluate.py', 'test_comparison.py')]
    paths += [OUT / p for p in ('manifest.json', 'calibration.json')]
    destination.write_text(json.dumps({str(p): digest(p) for p in paths}, indent=2))


if __name__ == '__main__':
    main()
