"""Count / remove streaky Gaussians (needles: longest axis > RATIO x the middle one and longer than MIN_LEN, visible opacity) in the whole scene.
Usage: streaks.py <checkpoint> [out.ply ratio min_len]"""
import sys, numpy as np, torch
from matplotlib.path import Path as Poly
sys.path.insert(0, "/home/utkarsh/final_capture/mesh/edit"); from common import to_floor
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False, mmap=True); p = ck["params"]
s = p["scales"].float().numpy(); op = torch.sigmoid(p["opacities"].float()).numpy().reshape(-1); xyz = p["means"].float().numpy()
ss = np.sort(s, 1)[:, ::-1]; ratio = np.exp(ss[:, 0] - ss[:, 1]); length = np.exp(ss[:, 0])
inside = np.ones(len(xyz), bool)  # whole scene: auditorium and corridors
vis = op > 0.05
print(f"in the whole scene: {inside.sum()} Gaussians, {(inside & vis).sum()} visible")
for r in (4, 6, 10):
    for L in (0.03, 0.08, 0.2):
        print(f"  ratio > {r:2d}, longer than {L*100:3.0f} cm: {(inside & vis & (ratio > r) & (length > L)).sum():7d}")
if len(sys.argv) > 2:
    R, L = float(sys.argv[3]), float(sys.argv[4]); drop = inside & vis & (ratio > R) & (length > L)
    keep = torch.from_numpy(~drop)
    R2 = "/home/utkarsh/utkarsh-r2-submission"; sys.path.insert(0, R2)
    from src.training.model import GaussianModel, save_ply
    model = GaussianModel({k: v[keep].clone() for k, v in p.items()}, 3); save_ply(sys.argv[2], model)
    print(f"removed {drop.sum()} streaky Gaussians; wrote {keep.sum()} to {sys.argv[2]}")
