"""Stage 1 of the clean-up: correct each camera's pose (and fit its exposure) against the frozen splat.

Why: renders of *trained* frames sit 2.3 px (median) and up to 8 px off their photos, worst at 12-16 and
24-28 min. Training then stretches Gaussians across the inconsistent positions (streaks, haze). A correction
learned inside normal training would get one update per camera per epoch, too few to converge, so each
camera is aligned here with many small steps while the Gaussians stay fixed.

Method, per chunk of cameras (batched gsplat call):
  - render only Gaussians with opacity >= 0.005 (identical image, 5x fewer to draw);
  - learn a 6-DoF correction in the camera frame (c2w' = c2w @ exp(delta)) and an exposure fit per image
    (log gain + bias per colour channel) so brightness differences do not pull the pose;
  - coarse to fine: quarter resolution (blurred, wide basin), then half resolution;
  - loss: L1 on pixels the splat covers (alpha > 0.9), plus a weak prior keeping corrections small;
  - keep a correction only if it lowers the half-resolution loss by >= 0.5% and stays under 1.5 deg / 4 cm;
  - afterwards, smooth the corrections over time (median of 5 neighbours): a real pose error drifts slowly.

Inputs: poses.json, frames/, a trained checkpoint. Outputs (in --out): poses_refined.json (same format as
poses.json), refine.json (per frame: correction, exposure, loss before/after).
Usage: python pose_refine.py --checkpoint training_mvsa/checkpoint.pt --out refine [--bench]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/utkarsh/utkarsh-r2-submission")
from src.training.raster import ensure_cuda_extension  # noqa: E402

ensure_cuda_extension()
from gsplat import rasterization  # noqa: E402

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--chunk", type=int, default=16)
parser.add_argument("--radius", type=float, default=9.0, help="draw only Gaussians this close to the chunk cameras (SfM units)")
parser.add_argument("--coarse-iters", type=int, default=18)
parser.add_argument("--fine-iters", type=int, default=10)
parser.add_argument("--bench", action="store_true", help="first 64 frames only, print timing")
parser.add_argument("--only", default="", help="comma-separated frame indices (testing)")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

# ── Inputs ──────────────────────────────────────────────────────────
poses = json.loads((HERE / "poses.json").read_text())
frames = poses["frames"]
K_full = torch.tensor(poses["summary"]["intrinsics_opencv"], dtype=torch.float32, device=device)
W, H = 720, 1280
ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
p = ck["params"]
live = p["opacities"].sigmoid() >= 0.005
G = {"means": p["means"][live].float().to(device), "quats": F.normalize(p["quats"][live].float(), dim=-1).to(device),
     "scales": p["scales"][live].float().exp().to(device), "op": p["opacities"][live].float().sigmoid().to(device),
     "sh": torch.cat((p["sh0"], p["shn"]), 1)[live].float().to(device)}
del ck, p
print(f"frames {len(frames)}, Gaussians drawn {len(G['op'])}", flush=True)
todo = list(range(len(frames)))
if args.only:
    wanted = {int(x) for x in args.only.split(",")}
    todo = [i for i in todo if frames[i]["index"] in wanted]
if args.bench:
    todo = todo[:64]


def K_at(scale, n):
    K = K_full.clone()
    K[:2] *= scale
    K[0, 2] += 0.5  # gsplat pixel centres, as in train_fast.py
    K[1, 2] += 0.5
    return K[None].expand(n, 3, 3).contiguous()


def se3_exp(d):
    """d: (n, 6) = rotation vector (rad), translation; returns (n, 4, 4)."""
    w, t = d[:, :3], d[:, 3:]
    theta = w.norm(dim=1, keepdim=True).clamp_min(1e-12)
    k = w / theta
    Kx = torch.zeros(len(d), 3, 3, device=d.device)
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    Kx = Kx - Kx.transpose(1, 2)
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    R = torch.eye(3, device=d.device) + s * Kx + (1 - c) * Kx @ Kx
    T = torch.eye(4, device=d.device).repeat(len(d), 1, 1)
    T[:, :3, :3], T[:, :3, 3] = R, t
    return T


SUB = G


def render(w2c, scale):
    n = len(w2c)
    out, alpha, _ = rasterization(SUB["means"], SUB["quats"], SUB["scales"], SUB["op"], SUB["sh"], w2c, K_at(scale, n),
                                  round(W * scale), round(H * scale), sh_degree=3, packed=True, rasterize_mode="antialiased")
    return out, alpha[..., 0]


def load(i, scale, blur):
    im = cv2.imread(str(HERE / "frames" / f"{frames[i]['index']:05d}.jpg"))[..., ::-1]
    im = cv2.resize(im, (round(W * scale), round(H * scale)), interpolation=cv2.INTER_AREA)
    if blur:
        im = cv2.GaussianBlur(im, (0, 0), blur)
    return torch.from_numpy(im.copy()).float() / 255


def blur_t(x, sigma):
    if not sigma:
        return x
    r = int(3 * sigma)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device).float() ** 2 / (2 * sigma**2))
    k = k / k.sum()
    x = x.permute(0, 3, 1, 2)
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return x.permute(0, 2, 3, 1)


def loss_fn(rgb, alpha, target, expo):
    adj = rgb * expo[:, None, None, :3].exp() + expo[:, None, None, 3:]
    mask = (alpha > 0.9).float()[..., None]
    per = ((adj - target).abs() * mask).sum((1, 2, 3)) / (mask.sum((1, 2, 3)) * 3).clamp_min(1)
    return per


# ── Refinement ──────────────────────────────────────────────────────
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

pool = ThreadPoolExecutor(12)
c2w = torch.tensor(np.stack([np.asarray(f["camera_to_world"], np.float64) for f in frames]), dtype=torch.float32, device=device)
result = {}
t0 = time.time()
LEVELS = [(0.25, 1.0, args.coarse_iters), (0.5, 0.0, args.fine_iters)]
chunks = [todo[k:k + args.chunk] for k in range(0, len(todo), args.chunk)]
prefetch = pool.submit(lambda c: [[load(i, s, b) for i in c] for s, b, _ in LEVELS], chunks[0])
for n, chunk in enumerate(chunks):
    targets = [torch.stack(t).to(device) for t in prefetch.result()]
    if n + 1 < len(chunks):
        prefetch = pool.submit(lambda c: [[load(i, s, b) for i in c] for s, b, _ in LEVELS], chunks[n + 1])
    base = c2w[chunk]
    near = torch.zeros(len(G["op"]), dtype=torch.bool, device=device)  # consecutive frames: a compact neighbourhood
    for centre in base[:, :3, 3]:
        near |= (G["means"] - centre).norm(dim=1) < args.radius
    SUB = {k: v[near] for k, v in G.items()}
    delta = torch.zeros(len(chunk), 6, device=device, requires_grad=True)
    expo = torch.zeros(len(chunk), 6, device=device, requires_grad=True)
    with torch.no_grad():  # loss before, at half resolution, exposure fitted with zero correction (fair baseline)
        rgb0, a0 = render(torch.linalg.inv(base), 0.5)
    e0 = torch.zeros(len(chunk), 6, device=device, requires_grad=True)
    opt0 = torch.optim.Adam([e0], lr=2e-2)
    for _ in range(30):
        opt0.zero_grad()
        loss_fn(rgb0, a0, targets[1], e0).sum().backward()
        opt0.step()
    with torch.no_grad():
        before = loss_fn(rgb0, a0, targets[1], e0)
        expo.copy_(e0)
    del rgb0, a0
    opt = torch.optim.Adam([{"params": [delta], "lr": 1e-3}, {"params": [expo], "lr": 5e-3}])
    for (scale, sigma, iters), target in zip(LEVELS, targets):
        for _ in range(iters):
            opt.zero_grad()
            w2c = torch.linalg.inv(base @ se3_exp(delta))
            rgb, alpha = render(w2c, scale)
            per = loss_fn(blur_t(rgb, sigma), alpha, target, expo)
            prior = (delta[:, :3] / 0.01).pow(2).sum(1) + (delta[:, 3:] / 0.03).pow(2).sum(1)
            (per.sum() + 1e-4 * prior.sum()).backward()
            opt.step()
    with torch.no_grad():
        rgb, alpha = render(torch.linalg.inv(base @ se3_exp(delta)), 0.5)
        after = loss_fn(rgb, alpha, targets[1], expo)
    for j, i in enumerate(chunk):
        d = delta[j].detach().cpu().numpy()
        ok = bool(after[j] < before[j] * 0.995 and np.degrees(np.linalg.norm(d[:3])) < 1.5 and np.linalg.norm(d[3:]) < 0.04 * 1.5)
        result[i] = {"index": frames[i]["index"], "delta": d.tolist(), "expo": expo[j].detach().cpu().tolist(),
                     "loss_before": float(before[j]), "loss_after": float(after[j]), "kept": ok}
    if n % 50 == 0 or args.bench:
        done = sum(len(c) for c in chunks[:n + 1])
        rate = done / (time.time() - t0)
        kept = np.mean([r["kept"] for r in result.values()])
        gain = np.mean([1 - r["loss_after"] / r["loss_before"] for r in result.values()])
        print(f"{done}/{len(todo)} frames, {rate:.1f} frames/s, eta {(len(todo) - done) / rate / 60:.0f} min, kept {kept*100:.0f}%, "
              f"mean loss drop {gain*100:.1f}%, max mem {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)

# ── Smooth over time and write ──────────────────────────────────────
# World-frame correction of each camera (c2w' c2w^-1): rotation vector and translation, median of 5.
order = sorted(result)
from scipy.spatial.transform import Rotation as Rot  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402

C = c2w.cpu().numpy().astype(np.float64)
new = {}
for i in order:
    r = result[i]
    D = se3_exp(torch.tensor([r["delta"]], dtype=torch.float32)).numpy()[0] if r["kept"] else np.eye(4)
    new[i] = C[i] @ D
corr = np.stack([new[i] @ np.linalg.inv(C[i]) for i in order])
rv = Rot.from_matrix(corr[:, :3, :3]).as_rotvec()
tr = corr[:, :3, 3]
size = 5 if len(order) >= 5 else 1
rv_s, tr_s = median_filter(rv, size=(size, 1), mode="nearest"), median_filter(tr, size=(size, 1), mode="nearest")
out_frames = []
lookup = {i: k for k, i in enumerate(order)}
for i, f in enumerate(frames):
    g = dict(f)
    if i in lookup:
        k = lookup[i]
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = Rot.from_rotvec(rv_s[k]).as_matrix(), tr_s[k]
        g["camera_to_world"] = (M @ C[i]).tolist()
    out_frames.append(g)
(args.out / "poses_refined.json").write_text(json.dumps({"summary": poses["summary"], "frames": out_frames}))
(args.out / "refine.json").write_text(json.dumps([result[i] for i in order]))
kept = np.array([result[i]["kept"] for i in order])
ang = np.degrees(np.linalg.norm(rv_s, axis=1))
print(f"REFINE_DONE frames {len(order)}, kept {kept.mean()*100:.0f}%, correction median {np.median(ang):.2f} deg / "
      f"{np.median(np.linalg.norm(tr_s, axis=1)) / 1.5 * 100:.1f} cm(~), wall {(time.time() - t0) / 60:.1f} min", flush=True)
