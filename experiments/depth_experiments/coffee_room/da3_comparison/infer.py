"""Run official DA3 on the registered MVSAnywhere view sets, with explicit provenance."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import protect_configured_inputs, validate_output

BASE = Path(os.environ.get('EVAL_OUT', 'outputs/evaluation/coffee_room_long')).expanduser()
DATA = Path(os.environ.get('EVAL_DATA', 'data/coffee_room/iphone/long_capture')).expanduser()
OUT = BASE / 'da3_comparison'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def select_frames(names, test_ids, reference_dir, count, selection=None, historical=None):
    """Select registered held-out frames; fitting uses only non-test references."""
    names = [str(s) for s in names]
    test_ids = {Path(s).stem for s in test_ids}
    if len(set(names)) != len(names) or any(Path(s).name != s or s in ('.', '..') for s in names):
        raise ValueError('Invalid or duplicate registered frame IDs')
    registered = set(names)
    candidates = [s for s in names if s not in test_ids and (reference_dir / f'{s}.png').is_file()]
    if selection is not None:
        train, held = selection['train'], selection['test']
    else:
        if count < 1 or not candidates:
            raise ValueError('No usable training references')
        indices = np.linspace(0, len(candidates) - 1, min(count, len(candidates)), dtype=int)
        train = [candidates[i] for i in indices]
        held = ([r['frame'] for r in historical['per_frame']] if historical is not None else
                [s for s in names if s in test_ids and (reference_dir / f'{s}.png').is_file()])
    if (not train or not held or len(set(train)) != len(train) or len(set(held)) != len(held)
            or not set(train) <= set(candidates) or not set(held) <= registered & test_ids
            or any(not (reference_dir / f'{s}.png').is_file() for s in held)):
        raise ValueError('Invalid train/test selection or missing reference depth')
    return list(train), list(held)


def validate_model(source, revision, checkpoint, checkpoint_sha):
    source, checkpoint = source.resolve(), checkpoint.resolve()
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('DA3 revision must be a full lowercase git commit')
    actual = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=all', '--', 'src/depth_anything_3'], text=True)
    if actual != revision or dirty:
        raise ValueError('DA3 source revision differs or source files are dirty')
    if not (source / 'src/depth_anything_3/api.py').is_file():
        raise ValueError('DA3 source missing src/depth_anything_3/api.py')
    if sha(checkpoint / 'model.safetensors') != checkpoint_sha.lower():
        raise ValueError('DA3 checkpoint SHA-256 mismatch')
    return sha(checkpoint / 'config.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--da3-source', required=True, type=Path)
    parser.add_argument('--da3-revision', required=True)
    parser.add_argument('--checkpoint', required=True, type=Path, help='Local DA3 snapshot directory')
    parser.add_argument('--checkpoint-sha256', required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--selection-manifest', type=Path, help='JSON with train and test frame IDs')
    group.add_argument('--historical-r1', type=Path, help='Historical depth_comparison.json frame selection')
    parser.add_argument('--train-count', type=int, default=24)
    parser.add_argument('--images-dir', type=Path, help='Rebase recorded job image paths by basename')
    parser.add_argument('--replay', action='store_true', help='Require historical 24 train / 27 test frames')
    args = parser.parse_args()
    protect_configured_inputs(OUT)
    if args.replay and not (args.selection_manifest or args.historical_r1):
        parser.error('--replay requires --selection-manifest or --historical-r1')
    validate_output(OUT, DATA)
    validate_output(OUT, args.da3_source)
    validate_output(OUT, args.checkpoint)
    if OUT.exists() or OUT.is_symlink():
        parser.error(f'Output already exists; refusing stale resume: {OUT}')
    config_sha = validate_model(args.da3_source, args.da3_revision, args.checkpoint, args.checkpoint_sha256)
    job_path = BASE / 'full_runs/exhaustive/depth/mvsa_job.npz'
    job = np.load(job_path, allow_pickle=False)
    names = list(map(str, job['stems']))
    selection = json.loads(args.selection_manifest.read_text()) if args.selection_manifest else None
    historical = json.loads(args.historical_r1.read_text()) if args.historical_r1 else None
    train, held = select_frames(names, (DATA / 'test.txt').read_text().split(), DATA / 'reference_depth',
                                args.train_count, selection, historical)
    if args.replay and (len(train) != 24 or len(held) != 27):
        parser.error('Historical replay requires 24 train and 27 held-out frames')

    import torch
    sys.path.insert(0, str(args.da3_source.resolve() / 'src'))
    from depth_anything_3 import api
    if not Path(api.__file__).resolve().is_relative_to(args.da3_source.resolve() / 'src'):
        raise RuntimeError('DA3 import did not resolve to the validated source')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for DA3 inference')
    torch.manual_seed(42)
    model = api.DepthAnything3.from_pretrained(str(args.checkpoint.resolve())).cuda().eval()

    OUT.mkdir(parents=True, exist_ok=False)
    maps = OUT / 'raw'
    maps.mkdir()
    manifest = {'status': 'running', 'model': 'depth-anything/DA3-BASE',
                'snapshot': args.checkpoint.resolve().name, 'checkpoint_sha256': sha(args.checkpoint / 'model.safetensors'),
                'config_sha256': config_sha, 'source_revision': args.da3_revision,
                'job_path': str(job_path), 'job_sha256': sha(job_path),
                'train_selection': 'explicit manifest' if selection is not None else 'evenly spaced registered non-test frames with references',
                'test_selection': 'explicit manifest' if selection is not None else ('historical R1' if historical is not None else 'registered held-out frames with references'),
                'replay': args.replay, 'train': train, 'test': held, 'frames': {},
                'settings': {'process_res': 504, 'process_res_method': 'upper_bound_resize',
                             'ref_view_strategy': 'saddle_balanced', 'infer_gs': False,
                             'use_ray_pose': False, 'align_to_input_ext_scale': False,
                             'camera_unit': 'independent SfM units; MVSAnywhere saved translations divided by its model scale',
                             'raw_depth': 'model native camera-Z, context-dependent scale; no per-frame alignment',
                             'intrinsics': 'saved Niantic K subtract 0.5 from principal points to recover original pixel-center convention',
                             'sources': 'all nonnegative saved MVSAnywhere sources, in original order; may include held-out RGBs'},
                'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    for stem in train + held:
        i = names.index(stem)
        indices = [i] + [int(v) for v in job['sources'][i] if v >= 0]
        if len(indices) < 3 or len(set(indices)) != len(indices):
            raise ValueError(f'Invalid source views for {stem}')
        paths = [Path(str(job['paths'][v])) for v in indices]
        if args.images_dir:
            paths = [args.images_dir / p.name for p in paths]
        if not all(p.is_file() for p in paths):
            raise FileNotFoundError(f'Missing input image for {stem}; use --images-dir to rebase')
        paths = list(map(str, paths))
        k = job['k'][indices, :3, :3].copy()
        k[:, :2, 2] -= .5
        c2w = job['world_from_camera'][indices].copy()
        c2w[:, :3, 3] /= float(job['metres_per_unit'])
        extrinsics = np.linalg.inv(c2w)
        start = time.perf_counter()
        imgs, ext, intr = model._preprocess_inputs(paths, extrinsics, k, 504, 'upper_bound_resize')
        images_t, ex_t, in_t = model._prepare_model_inputs(imgs, ext, intr)
        norm = model._normalize_extrinsics(ex_t.clone())
        output = model._run_model_forward(images_t, norm, in_t, [], False, False, 'saddle_balanced')
        pred = model._convert_to_prediction(output)
        assert pred.depth.shape[0] == len(indices) and pred.depth.shape[1:] == tuple(imgs.shape[-2:])
        np.savez_compressed(maps / (stem + '.npz'), depth=pred.depth, confidence=pred.conf,
                            input_indices=indices, input_stems=np.array([names[v] for v in indices]),
                            input_K=k, input_world_to_camera=extrinsics,
                            processed_K=intr.numpy(), predicted_world_to_camera=pred.extrinsics)
        manifest['frames'][stem] = {'views': [names[v] for v in indices], 'paths': paths,
                                    'rgb_sha256': [sha(p) for p in paths],
                                    'seconds': time.perf_counter() - start, 'depth_shape': list(pred.depth.shape)}
        (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        print(stem, manifest['frames'][stem]['seconds'], flush=True)
    manifest['status'] = 'complete'
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
