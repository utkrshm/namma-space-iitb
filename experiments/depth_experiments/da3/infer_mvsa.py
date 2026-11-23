"""Fresh Niantic inference on DA3 views using verified local source and weights."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from da3_safety import SCENES, protect, require_absent

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvsa_provenance import (
    digest_source_tree,
    hub_checkpoint_records,
    install_offline_torch_hub,
    verify_checkout,
    verify_hash,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mvsa-revision', required=True, help='Full clean MVSAnywhere git commit')
    parser.add_argument('--weights-sha256', required=True, help='SHA-256 of mvsanywhere_hero.ckpt')
    parser.add_argument('--dinov2-sha256', required=True)
    parser.add_argument('--resnet-sha256', required=True)
    parser.add_argument('--dinov2-source-sha256', required=True, help='SHA-256 tree digest of local Torch Hub DINOv2 source')
    args = parser.parse_args()

    here = Path(os.environ['WP2_ROOT']) / 'review_fix'
    root = Path(os.environ['SPACEGEN_RUNS'])
    repo = Path(os.environ['MVSANYWHERE_REPO']).resolve()
    weights = Path(os.environ['MVSANYWHERE_WEIGHTS']).resolve()
    protect(here, root)
    for scene in SCENES:
        if (here / scene).is_symlink():
            raise ValueError(f'Refusing symlink scene output: {here / scene}')
        jobs = sorted((here / scene).glob('*_job.npz'))
        if not jobs:
            raise ValueError(f'No prepared jobs for {scene}')
        require_absent(here / scene / 'mvsa_manifest.json')
        for job in jobs:
            require_absent(job.with_name(job.name.removesuffix('_job.npz') + '_mvsa.npz'))

    revision = verify_checkout(repo, args.mvsa_revision)
    hero = weights / 'mvsanywhere_hero.ckpt'
    hero_sha = verify_hash(hero, args.weights_sha256)
    hub = hub_checkpoint_records(sys.executable)
    if Path(hub['hub_dir']) != Path(torch.hub.get_dir()).expanduser().resolve():
        raise ValueError('Torch Hub directory differs between validation and inference')
    for name, expected in (('dinov2_vitb14_pretrain.pth', args.dinov2_sha256),
                           ('resnet18_lpf4_finetune-8cc58f59.pth', args.resnet_sha256)):
        if len(expected) != 64 or hub['checkpoints'][name]['sha256'] != expected:
            raise ValueError(f'SHA-256 mismatch for Torch Hub checkpoint: {name}')
    dinov2 = Path(hub['hub_dir']) / 'facebookresearch_dinov2_main'
    dinov2_sha = digest_source_tree(dinov2)
    if len(args.dinov2_source_sha256) != 64 or dinov2_sha != args.dinov2_source_sha256:
        raise ValueError('DINOv2 Torch Hub source tree SHA-256 mismatch')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for MVSAnywhere inference')
    provenance = {'mvsanywhere_revision': revision, 'mvsanywhere_repo': str(repo),
                  'hero_checkpoint': str(hero), 'hero_checkpoint_sha256': hero_sha,
                  'torch_hub': hub, 'dinov2_source': str(dinov2),
                  'dinov2_source_tree_sha256': dinov2_sha}

    sys.dont_write_bytecode = True
    install_offline_torch_hub(dinov2)
    sys.path[:0] = [str(repo), str(repo / 'src')]
    import hubconf
    import mvsanywhere.options
    if not Path(hubconf.__file__).resolve().is_relative_to(repo) or not Path(mvsanywhere.options.__file__).resolve().is_relative_to(repo):
        raise RuntimeError('MVSAnywhere import did not resolve to validated checkout')
    torch.serialization.add_safe_globals([v for v in vars(mvsanywhere.options).values()
                                          if isinstance(v, type) and v.__module__ == 'mvsanywhere.options'])
    old, arguments = os.getcwd(), sys.argv
    try:
        os.chdir(weights)
        sys.argv = sys.argv[:1]
        t0 = time.perf_counter()
        model = hubconf.mvsanywhere(pretrained=True).cuda().eval()
        load_time = time.perf_counter() - t0
    finally:
        sys.argv = arguments
        os.chdir(old)

    for scene in SCENES:
        directory = here / scene
        rows = []
        for path in sorted(directory.glob('*_job.npz')):
            job = np.load(path, allow_pickle=False)
            stems = [str(s) for s in job['input_stems']]
            if any(Path(s).name != s or s in ('.', '..') for s in stems):
                raise ValueError(f'Invalid frame ID in {path}')
            paths = [root / scene / 'sfm/undistorted/images' / f'{s}.jpg' for s in stems]
            images = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths]
            h, w = images[0].shape[:2]
            assert all(im.shape[:2] == (h, w) for im in images)
            scale = 640 / max(h, w)
            size = (max(32, round(h * scale / 32) * 32), max(32, round(w * scale / 32) * 32))
            start = time.perf_counter()
            with torch.inference_mode():
                result = model.preprocess_and_run(cur_image=images[0], src_image=images[1:],
                    cur_pose=job['poses'][0], src_pose=job['poses'][1:],
                    cur_intrinsics=job['intrinsics'][0].copy(), src_intrinsics=job['intrinsics'][1:].copy(),
                    target_image_size=size, device='cuda', num_refinement_steps=1, depth_range=None)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            raw = {k: v.detach().float().cpu().numpy() for k, v in result.items()}
            target = tuple(map(int, job['grid'][::-1]))
            raw['grid_depth'] = cv2.resize(np.nan_to_num(raw['depth_masked'], nan=0, posinf=0, neginf=0), target,
                                           interpolation=cv2.INTER_NEAREST) / float(job['unit'])
            raw['target_size'] = np.array(size)
            np.savez_compressed(directory / (stems[0] + '_mvsa.npz'), **raw)
            rows.append({'stem': stems[0], 'sources': stems[1:], 'input_paths': list(map(str, paths)),
                         'input_sha256': [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
                         'sfm_unit_to_network': float(job['unit']), 'target_size_hw': list(size),
                         'seconds': elapsed, 'grid_coverage': float((raw['grid_depth'] > 0).mean())})
            print(scene, stems[0], round(elapsed, 3), flush=True)
        (directory / 'mvsa_manifest.json').write_text(json.dumps({'model_provenance': provenance,
            'model_load_seconds': load_time, 'frames': rows}, indent=2))


if __name__ == '__main__':
    main()
