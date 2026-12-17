"""One depth per pixel for every keyframe: MVS + SILICA glass depth + aligned mono, then multi-view consistency.
Output depth/<stem>.npz: depth (metres, camera Z), confidence, source (1 MVS, 2 mono, 3 glass, 5 views agree, 6 hole fill)."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import distance_transform_edt
from spacegen.sfm import load_solution
sys.path.insert(0, "/home/utkarsh/utkarsh-r2-submission")
import importlib.util
spec = importlib.util.spec_from_file_location("fusion", "/home/utkarsh/utkarsh-r2-submission/src/depth/fusion.py"); fusion = importlib.util.module_from_spec(spec); spec.loader.exec_module(fusion)
run = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"); here = Path(__file__).resolve().parent
(here / "depth_mvsa").mkdir(exist_ok=True); (here / "base_mvsa").mkdir(exist_ok=True)
s = load_solution(run / "sfm", run / "frames"); stems = [p.stem for p in s.image_paths]; N = len(stems); fits = json.loads((run / "depth/alignment.json").read_text()); t = time.time()

def base(i):
    stem = stems[i]; target = here / "base_mvsa" / f"{stem}.npz"
    if target.exists(): return
    mvs = np.load(here / "mvsa" / f"{stem}.npz")["depth"].astype(np.float32); mvs = np.where(np.isfinite(mvs) & (mvs > 0), mvs, np.nan)
    mono = np.full(mvs.shape, np.nan, np.float32)
    if stem in fits:
        inverse = fits[stem]["a"] * np.load(run / "depth" / f"{stem}.npy").astype(np.float32) + fits[stem]["b"]
        if inverse.shape == mvs.shape: mono = np.where(inverse > 1e-3, 1 / np.maximum(inverse, 1e-3), np.nan).astype(np.float32)
    silica = here / "silica" / f"{stem}.npz"
    depth = np.where(np.isfinite(mvs), mvs, mono); source = np.where(np.isfinite(mvs), 1, np.where(np.isfinite(mono), 2, 0)).astype(np.uint8)
    if silica.exists():
        with np.load(silica) as d: disparity, mask = d["disparity"].astype(np.float32), d["mask"]
        if mask.any():
            try:
                selected, _ = fusion.fuse_depth(mvs, mono, disparity, mask, min_support=32, radius=16)
                glass = mask & np.isfinite(selected["depth"])
                depth = np.where(glass, selected["depth"], depth).astype(np.float32); source[glass] = 3
            except ValueError:
                pass
    np.savez(target, depth=np.nan_to_num(depth).astype(np.float32), source=source)

with ThreadPoolExecutor(12) as pool: list(pool.map(base, range(N)))
print(f"base depth {N} {time.time()-t:.0f}s", flush=True)

dev = "cuda"
with ThreadPoolExecutor(12) as pool: maps = list(pool.map(lambda st: tuple(np.load(here / "base_mvsa" / f"{st}.npz")[k] for k in ("depth", "source")), stems))
H, W = maps[0][0].shape
D = torch.from_numpy(np.stack([m[0] for m in maps])); S = torch.from_numpy(np.stack([m[1] for m in maps]))
small = [c.resized(W, H) for c in s.cameras]
K = torch.tensor(np.stack([c.intrinsics for c in small]), dtype=torch.float32, device=dev)
C2W = torch.tensor(np.stack([c.camera_to_world for c in small]), dtype=torch.float64, device=dev)
W2C = torch.linalg.inv(C2W)
v, u = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij"); u, v = u.flatten().float(), v.flatten().float()
silica_views = {i for i in range(N) if (here / "silica" / f"{stems[i]}.npz").exists()}
for i in range(N):
    target = here / "depth_mvsa" / f"{stems[i]}.npz"
    if target.exists(): continue
    neighbours = [j for j in (i - 8, i - 4, i - 2, i - 1, i + 1, i + 2, i + 4, i + 8) if 0 <= j < N]
    warped = torch.full((len(neighbours), H * W), float("inf"), device=dev); glassy = torch.zeros((len(neighbours), H * W), device=dev)
    for n, j in enumerate(neighbours):
        z = D[j].flatten().to(dev); keep = z > 0; source = S[j].flatten().to(dev)
        local = torch.stack(((u - K[j, 0, 2]) / K[j, 0, 0] * z, (v - K[j, 1, 2]) / K[j, 1, 1] * z, z), 1)[keep]
        T = (W2C[i] @ C2W[j]).float(); p = local @ T[:3, :3].T + T[:3, 3]
        front = p[:, 2] > 0.05; p = p[front]; g = (source[keep][front] == 3).float()
        x = (K[i, 0, 0] * p[:, 0] / p[:, 2] + K[i, 0, 2]).round().long(); y = (K[i, 1, 1] * p[:, 1] / p[:, 2] + K[i, 1, 2]).round().long()
        inside = (x >= 0) & (x < W) & (y >= 0) & (y < H); index = y[inside] * W + x[inside]
        warped[n].scatter_reduce_(0, index, p[inside, 2], "amin")
        glassy[n].scatter_reduce_(0, index, g[inside], "amax")
    own = D[i].flatten().to(dev); source = S[i].flatten().to(dev).clone()
    seen = torch.isfinite(warped); stack = torch.where(seen, warped, torch.nan)
    agree = seen & ((stack - own).abs() < 0.04 * own); count = agree.sum(0)
    median = torch.nanmedian(stack, 0).values; near_median = seen & ((stack - median).abs() < 0.04 * median)
    depth = own.clone(); confidence = torch.zeros_like(own)
    confidence[source == 1] = 0.6; confidence[source == 2] = 0.3; confidence[source == 3] = 0.6
    # views that agree with this pixel: average them in
    good = (count >= 2) & (own > 0)
    depth[good] = ((torch.where(agree, warped, 0).sum(0) + own) / (count + 1))[good]; confidence[good] = 1.0
    # pixel disagrees with, or is missing against, a consensus of other views: take the consensus
    consensus = (near_median.sum(0) >= 3) & (count < 2)
    depth[consensus] = median[consensus]; confidence[consensus] = 0.7; source[consensus] = 5
    # glass seen by neighbouring views, for frames SILICA did not run on
    if i not in silica_views:
        votes = (glassy * seen).sum(0); glass = (votes >= 2) & (source != 3)
        glass_depth = torch.nanmedian(torch.where((glassy > 0) & seen, warped, torch.nan), 0).values
        glass &= torch.isfinite(glass_depth); depth[glass] = glass_depth[glass]; confidence[glass] = 0.6; source[glass] = 3
    depth = depth.reshape(H, W).cpu().numpy(); confidence = confidence.reshape(H, W).cpu().numpy(); source = source.reshape(H, W).cpu().numpy()
    hole = ~(np.isfinite(depth) & (depth > 0))
    if hole.any() and (~hole).any():
        near = distance_transform_edt(hole, return_distances=False, return_indices=True)
        depth = depth[near[0], near[1]]; confidence[hole] = 0.1; source[hole] = 6
    np.savez(target, depth=depth.astype(np.float32), confidence=confidence.astype(np.float32), source=source)
    if i % 250 == 0: print(f"fused {i}/{N} {time.time()-t:.0f}s", flush=True)
print(f"FUSION_DONE {N} {time.time()-t:.0f}s", flush=True)
