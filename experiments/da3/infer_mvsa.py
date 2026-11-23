"""Fresh Niantic inference on exactly the DA3 reference and source images."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(os.environ['WP2_ROOT']) / 'review_fix'
ROOT = Path(os.environ['SPACEGEN_RUNS'])
REPO = Path(os.environ['MVSANYWHERE_REPO'])
WEIGHTS = Path(os.environ['MVSANYWHERE_WEIGHTS'])
sys.path[:0] = [str(REPO), str(REPO / 'src')]
import hubconf
import mvsanywhere.options

torch.serialization.add_safe_globals([v for v in vars(mvsanywhere.options).values()
                                      if isinstance(v, type) and v.__module__ == 'mvsanywhere.options'])
original_download = torch.hub.download_url_to_file
def local_weight_only(url, dst, *args, **kwargs):
    if 'niantic-lon-static/research/mvsanywhere' not in url:
        return original_download(url, dst, *args, **kwargs)
    assert (WEIGHTS / dst).exists()

torch.hub.download_url_to_file = local_weight_only
old = os.getcwd()
os.chdir(WEIGHTS)
args = sys.argv
sys.argv = sys.argv[:1]
t0 = time.perf_counter()
model = hubconf.mvsanywhere(pretrained=True).cuda().eval()
load_time = time.perf_counter() - t0
sys.argv = args
os.chdir(old)

for scene in ('vyas_room_r2', 'room_m_block_v4', 'new_home_r2'):
    directory = HERE / scene
    rows = []
    for path in sorted(directory.glob('*_job.npz')):
        job = np.load(path)
        stems = [str(s) for s in job['input_stems']]
        paths = [ROOT / scene / 'sfm/undistorted/images' / f'{s}.jpg' for s in stems]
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
    (directory / 'mvsa_manifest.json').write_text(json.dumps({'model_load_seconds': load_time, 'frames': rows}, indent=2))
