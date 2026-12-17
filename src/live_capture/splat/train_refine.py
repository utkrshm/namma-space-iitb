"""Stage 2 of the clean-up: fine-tune a trained splat with corrected poses (train_fast.py plus the fixes below).

Added on top of train_fast.py (why: the epoch-12 splat scored 26.1 dB on its own training frames, i.e. it could
not fit them; renders sat 2-8 px off the photos, which stretches Gaussians into streaks and haze):
  - --init: start from a trained checkpoint (parameters, optimizer moments, strategy state);
  - --poses: corrected poses from pose_refine.py;
  - per-frame exposure (log gain + bias per channel), started from pose_refine.py's fit and learnt with sparse
    updates; applied to the render for the photo loss only, so the splat keeps one consistent colour;
  - blurred frames skipped when sharper neighbours (within ~1 s) cover the same view;
  - frames drawn in proportion to their remaining error (more passes over the weak sections);
  - needle penalty: Gaussians much longer than they are wide (largest / middle scale > 6) are pushed back
    towards discs; flat discs (surfaces) are not penalised;
  - held-out PSNR overall and for the two weak sections (8-12 and 24-28 min) after every epoch.

Original description:
Fast 3DGS training on every posed SJT video frame, by epochs, from the BA sparse points.

Inputs: poses.json (register_frames.py: camera-to-world, OpenCV axes, aligned SJT v2 world),
frames/<index>.jpg (720x1280), the aligned sparse model (outputs/sjt_v2/sfm/undistorted/sparse)
for initial Gaussians, and selected depth priors (outputs/sjt_v2/depth/selected) for keyframes.

Speed measures (versus src/training/train.py):
  - true epochs over a shuffled frame order; JPEG decoding and resizing in DataLoader workers;
  - SelectiveAdam (gsplat): Adam moments and parameters change only for Gaussians visible in
    the step's views, so a step costs what the view sees, not the whole 9M-Gaussian model;
  - several cameras per step in one batched gsplat call (--batch);
  - optional lower resolution for the early epochs (--schedule "0.5,0.5,1,1,1": scale per epoch);
  - opacity/scale regularisers on visible Gaussians only;
  - resumable checkpoints (all tensors, optimizer moments, strategy state, epoch position).
Held out: every 100th posed frame, never trained on; PSNR on them is logged per epoch.

Usage: python train_fast.py OUT [--epochs 5] [--batch 2] [--cap 9000000] [--schedule ...]
       [--bench N]   (N steps only, prints step timing, saves nothing)
"""

import argparse
import json
import os
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/home/utkarsh/utkarsh-r2-submission")
sys.path.insert(0, str(ROOT))
from src.training.model import GaussianModel, save_ply  # noqa: E402
from src.training.train import _initial_model, depth_prior_loss, ssim  # noqa: E402

HERE = Path(__file__).resolve().parent
MODEL = ROOT / "outputs/sjt_v2/sfm/undistorted/sparse"
DEPTH = HERE / os.environ.get("DEPTH_DIR", "depth")
FULL_W, FULL_H = 720, 1280

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--batch", type=int, default=2)
parser.add_argument("--cap", type=int, default=9_000_000)
parser.add_argument("--schedule", default="")
parser.add_argument("--poses", type=Path, default=HERE / "poses.json")
parser.add_argument("--bench", type=int, default=0)
parser.add_argument("--keyframes-only", action="store_true")
parser.add_argument("--init-ply", type=Path, default=None, help="benchmark only: start from a trained splat")
parser.add_argument("--packed", action="store_true")
parser.add_argument("--checkpoint-minutes", type=float, default=20)
parser.add_argument("--workers", type=int, default=12)
# Extra epochs after a finished run: keep the learning-rate decay and densification stop of the
# original run's step count, so the position lr stays at its final value instead of jumping up.
parser.add_argument("--decay-steps", type=int, default=0, help="steps the lr decay spans (0: all)")
# Optimiser recipe. Defaults reproduce src/training/train.py (the SJT v2 run that trained well):
# no batch learning-rate scaling, standard Adam betas, MCMC relocation off, max scale 10% of extent.
parser.add_argument("--batch-lr-scaling", action="store_true", help="lr x sqrt(B), betas^B (gsplat style)")
parser.add_argument("--relocate", action="store_true", help="MCMC relocation of low-opacity Gaussians")
parser.add_argument("--relocate-from", type=int, default=0, help="first epoch (0-based) with relocation")
parser.add_argument("--poses-swap", type=Path, default=None, help="poses file reloaded at an epoch start when it changes (same frames, new camera_to_world)")
parser.add_argument("--relocate-epochs", type=int, default=0, help="MCMC relocation on for the first N epochs only")
parser.add_argument("--max-scale-m", type=float, default=0.0, help="cap on Gaussian size in metres (0: none)")
parser.add_argument("--init", type=Path, default=None, help="trained checkpoint to fine-tune")
parser.add_argument("--refine", type=Path, default=None, help="pose_refine.py refine.json (exposure start, per-frame error)")
parser.add_argument("--sharpness", type=Path, default=None, help="per-frame sharpness (inspect/diagnose.json)")
parser.add_argument("--needle", type=float, default=0.02, help="weight of the needle penalty")
# Warm restart of the position learning rate. The original run ended at 1% of the base rate (its last two epochs
# gained 0.09 dB: Gaussians could barely move). Ramp from that floor to the peak, then cosine-decay to the end
# value. The ramp avoids a sudden jump (an lr bump was part of an earlier 24.6 -> 20.6 dB drop on this scene).
parser.add_argument("--means-lr", default="0.15,0.015", help="position lr as a fraction of the base rate: peak,end")
parser.add_argument("--warmup-steps", type=int, default=400, help="steps to ramp the position lr from 0.01 to the peak")
parser.add_argument("--depth-weight", type=float, default=0.06, help="weight of the fused-depth prior (0: off)")
# Gradual recycling of near-invisible Gaussians (81% of the budget) into under-fitted spots. MCMC relocation moved
# all dead Gaussians at once and collapsed this scene twice; here only --recycle per event, every --recycle-every steps.
parser.add_argument("--edge-weight", type=float, default=0.0,
                    help="extra L1 weight toward the image edges: 1 + w * r^2 (r = distance from the centre / half-diagonal), normalised to mean 1")
parser.add_argument("--recycle", type=int, default=0, help="dead Gaussians moved per event (0: off)")
parser.add_argument("--recycle-every", type=int, default=200)
parser.add_argument("--recycle-until", type=float, default=0.7, help="last event at this fraction of the steps")
args = parser.parse_args()


# ── Frames and cameras ──────────────────────────────────────────────

poses = json.loads(args.poses.read_text())
K_full = np.asarray(poses["summary"]["intrinsics_opencv"], np.float32)
frames = [f for f in poses["frames"] if f["posed"] and (not args.keyframes_only or f["source"] == "keyframe")]
held = [f for i, f in enumerate(frames) if i % 100 == 50]
train = [f for i, f in enumerate(frames) if i % 100 != 50]
if args.sharpness:
    from scipy.ndimage import median_filter
    sharp = np.asarray(json.loads(args.sharpness.read_text())["sharpness"], np.float64)
    assert len(sharp) <= len(frames), "sharpness lists more frames than the poses file"
    sharp = np.concatenate([sharp, np.full(len(frames) - len(sharp), np.inf)])  # frames added later (second video) are pre-selected sharp
    local = median_filter(sharp, size=15, mode="nearest")  # about +-1.2 s of video
    blurred = {f["index"] for i, f in enumerate(frames) if sharp[i] < 0.5 * local[i]}
    before = len(train)
    train = [f for f in train if f["index"] not in blurred]
    print(f"skipped {before - len(train)} blurred frames (sharpness < half of the local median)", flush=True)
c2w_all = np.stack([np.asarray(f["camera_to_world"], np.float64) for f in train])
w2c_all = torch.tensor(np.linalg.inv(c2w_all), dtype=torch.float32)
print(f"posed frames {len(frames)}: train {len(train)}, held out {len(held)}", flush=True)
schedule = [float(s) for s in args.schedule.split(",")] if args.schedule else [1.0] * args.epochs
if len(schedule) != args.epochs:
    raise SystemExit("--schedule needs one scale per epoch")


class Frames(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.scale = 1.0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image = cv2.imread(str(HERE / "frames" / f"{row['index']:05d}.jpg"), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(row["index"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.scale != 1.0:
            size = (round(FULL_W * self.scale), round(FULL_H * self.scale))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        depth = confidence = np.zeros((0, 0), np.float32)
        if row.get("source") == "keyframe":
            path = DEPTH / f"{Path(row['name']).stem}.npz"
            if path.is_file():
                with np.load(path) as data:
                    depth = np.asarray(data["depth"], np.float32)
                    confidence = (np.asarray(data["confidence"], np.float32) if "confidence" in data
                                  else np.isfinite(depth).astype(np.float32))
                valid = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence) & (confidence > 0)
                depth = np.where(valid, depth, 0).astype(np.float32)
                confidence = np.where(valid, confidence.clip(0, 1), 0).astype(np.float32)
        return i, torch.from_numpy(image), torch.from_numpy(depth), torch.from_numpy(confidence)


def collate(items):
    return items


# ── Model, optimizers, strategy ─────────────────────────────────────

device = torch.device("cuda")
torch.manual_seed(0)
args.out.mkdir(parents=True, exist_ok=True)
checkpoint_path = args.out / "checkpoint.pt"

import pycolmap  # noqa: E402

_init = np.load(HERE / "init_points.npz")  # SfM points plus points back-projected from MVS depth
points, colours = _init["points"], _init["colours"]
centres = c2w_all[:, :3, 3]
scene_scale = float(np.percentile(np.linalg.norm(centres - np.median(centres, 0), axis=1), 95))
scene_extent = max(scene_scale, float(np.percentile(np.linalg.norm(points - np.median(centres, 0), axis=1), 90)))
# Largest Gaussian standard deviation: 10% of the scene extent (the trainer's rule) but at most 1 m;
# metre-scale Gaussians near the camera cover the whole image and flood the tile buffers.
MAX_SCALE_LOG = float(np.log(min(scene_extent * 0.1, args.max_scale_m) if args.max_scale_m > 0 else scene_extent * 0.1))
steps_per_epoch = math.ceil(len(train) / args.batch)
total_steps = steps_per_epoch * args.epochs
decay_steps = args.decay_steps or total_steps
print(f"sparse points {len(points)}, scene scale {scene_scale:.2f}, extent {scene_extent:.1f}, max scale {np.exp(MAX_SCALE_LOG):.2f}, steps {total_steps} "
      f"({steps_per_epoch}/epoch x {args.epochs}, batch {args.batch})", flush=True)

model = _initial_model(points, colours, len(points), 3, device)
if args.init_ply:
    sys.path.insert(0, str(ROOT / "outputs/pockettrack_sjt/fidelity"))
    from evaluate import load_ply

    model = load_ply(args.init_ply, 3, device)
with torch.no_grad():
    model.params["scales"].clamp_(max=MAX_SCALE_LOG)
batch_lr = math.sqrt(args.batch) if args.batch_lr_scaling else 1.0
betas = (0.9**args.batch, 0.999**args.batch) if args.batch_lr_scaling else (0.9, 0.999)
learning_rates = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
                  "sh0": 2.5e-3, "shn": 2.5e-3 / 20}

from src.training.raster import ensure_cuda_extension  # noqa: E402

ensure_cuda_extension()
from gsplat import rasterization  # noqa: E402
from gsplat.optimizers import SelectiveAdam  # noqa: E402
from gsplat.strategy import MCMCStrategy  # noqa: E402



def make_optimizers():
    # Batch scaling as in gsplat's simple_trainer: lr x sqrt(B), betas raised to the power B.
    return {name: SelectiveAdam([{"params": [p], "lr": learning_rates[name] * batch_lr, "name": name}],
                                eps=1e-15 / batch_lr, betas=betas)
            for name, p in model.params.items()}


optimizers = make_optimizers()
class RecipeMCMCStrategy(MCMCStrategy):
    def _relocate_gs(self, params, optimizers, binoms):
        return super()._relocate_gs(params, optimizers, binoms) if args.relocate or args.relocate_from <= epoch < args.relocate_epochs else 0


strategy = RecipeMCMCStrategy(cap_max=args.cap, noise_lr=5e5 / scene_scale**2, refine_start_iter=500,
                        refine_stop_iter=int(decay_steps * 0.8), refine_every=100, min_opacity=0.005)
strategy.check_sanity(model.params, optimizers)
strategy_state = strategy.initialize_state()

step = epoch = position = 0
order = None
if args.init and not checkpoint_path.is_file():
    saved = torch.load(args.init, map_location=device, weights_only=False)
    model = GaussianModel({k: v for k, v in saved["params"].items()}, 3)
    optimizers = make_optimizers()
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(saved["optimizers"][name])
        optimizer.param_groups[0]["lr"] = learning_rates[name] * batch_lr * (0.01 if name == "means" else 1.0)
    strategy_state = saved["strategy_state"]
    del saved
    print(f"fine-tuning from {args.init}: {model.count} Gaussians", flush=True)
# per-frame exposure: log gain (3) + bias (3), sparse updates (a frame's row changes only when it is drawn)
exposure = torch.nn.Embedding(len(train), 6, sparse=True).to(device)
torch.nn.init.zeros_(exposure.weight)
frame_error = np.ones(len(train))
if args.refine:
    by_index = {r["index"]: r for r in json.loads(args.refine.read_text())}
    with torch.no_grad():
        for k, f in enumerate(train):
            r = by_index.get(f["index"])
            if r:
                exposure.weight[k] = torch.tensor(r["expo"], device=device)
                frame_error[k] = r["loss_after"]
    found = np.array([f["index"] in by_index for f in train])
    frame_error[~found] = 1.5 * np.median(frame_error[found])  # second-video frames: drawn a bit more often than average
if args.init:  # exposures learnt by the run we start from (same frame order; frames added later come after them)
    learnt = torch.load(args.init, map_location="cpu", weights_only=False).get("exposure")
    if learnt is not None:
        w = learnt["weight"]
        with torch.no_grad():
            exposure.weight[: len(w)] = w.to(device)
        print(f"exposure of {len(w)} frames taken from {args.init}", flush=True)
draw_p = np.clip(frame_error / np.median(frame_error), 0.5, 3.0)
draw_p = draw_p / draw_p.sum()
exposure_opt = torch.optim.SparseAdam(list(exposure.parameters()), lr=1e-3)
if checkpoint_path.is_file() and not args.bench:
    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = GaussianModel({k: v for k, v in saved["params"].items()}, 3)
    optimizers = make_optimizers()
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(saved["optimizers"][name])
    strategy_state = saved["strategy_state"]
    step, epoch, position, order = saved["step"], saved["epoch"], saved["position"], saved["order"]
    if "exposure" in saved:
        exposure.load_state_dict(saved["exposure"])
    print(f"resumed at step {step}, epoch {epoch}, position {position}", flush=True)


def save_checkpoint():
    temporary = checkpoint_path.with_suffix(".tmp")
    torch.save({"params": {k: v.detach() for k, v in model.params.items()},
                "optimizers": {k: o.state_dict() for k, o in optimizers.items()},
                "strategy_state": strategy_state, "step": step, "epoch": epoch, "position": position,
                "order": order, "exposure": exposure.state_dict()}, temporary)
    temporary.replace(checkpoint_path)


def render(w2c, K, width, height, sh_degree):
    p = model.params
    output, alpha, info = rasterization(
        means=p["means"], quats=F.normalize(p["quats"], dim=-1), scales=p["scales"].exp(),
        opacities=p["opacities"].sigmoid(), colors=torch.cat((p["sh0"], p["shn"]), 1),
        viewmats=w2c, Ks=K, width=width, height=height, sh_degree=sh_degree, packed=args.packed,
        render_mode="RGB+ED", rasterize_mode="antialiased", near_plane=scene_scale * 0.001,
    )
    return output[..., :3], output[..., 3], alpha[..., 0], info


@torch.no_grad()
def recycle(n):
    """Split the live Gaussians the optimizer pushes hardest (largest position-gradient second moment) into two
    smaller ones; the second copy reuses a near-invisible slot. Opacity split as in MCMC: 1 - sqrt(1 - o) each."""
    p = model.params
    op = p["opacities"].sigmoid()
    dead = torch.nonzero(op < 0.005).squeeze(1)
    n = min(n, len(dead))
    if n == 0:
        return 0
    dead = dead[torch.randperm(len(dead), device=device)[:n]]
    pressure = optimizers["means"].state[p["means"]]["exp_avg_sq"].norm(dim=1)
    pressure = torch.where(op > 0.05, pressure, torch.zeros_like(pressure))
    src = torch.topk(pressure, n).indices
    q = F.normalize(p["quats"][src], dim=-1)
    w, x, y, z = q.unbind(1)
    R = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), 1).view(-1, 3, 3)
    offset = (R @ (torch.randn(n, 3, device=device) * p["scales"][src].exp())[..., None])[..., 0]
    new_scale = p["scales"][src] - math.log(1.6)
    new_op = torch.logit((1 - torch.sqrt((1 - op[src]).clamp_min(1e-6))).clamp(1e-4, 1 - 1e-4))
    p["means"][dead] = p["means"][src] + offset
    for name in ("quats", "sh0", "shn"):
        p[name][dead] = p[name][src]
    p["scales"][dead] = new_scale
    p["scales"][src] = new_scale
    p["opacities"][dead] = new_op
    p["opacities"][src] = new_op
    for name, optimizer in optimizers.items():
        state = optimizer.state[p[name]]
        for key in ("exp_avg", "exp_avg_sq"):
            state[key][dead] = 0
            state[key][src] = 0
    return n


_edge_maps = {}


def pixel_l1(rgb, target):
    """L1 with optional extra weight toward the image edges (the renders are softer there than the photos)."""
    if args.edge_weight <= 0:
        return F.l1_loss(rgb, target)
    h, w = target.shape[-3], target.shape[-2]
    if (h, w) not in _edge_maps:
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=device), torch.linspace(-1, 1, w, device=device), indexing="ij")
        m = 1 + args.edge_weight * (x ** 2 + y ** 2) / 2
        _edge_maps[(h, w)] = (m / m.mean())[..., None]
    return ((rgb - target).abs() * _edge_maps[(h, w)]).mean()


def means_lr_fraction(s):
    """Position lr / base rate: linear ramp 0.01 -> peak over warmup, then cosine to the end value."""
    peak, end = (float(x) for x in args.means_lr.split(","))
    if s < args.warmup_steps:
        return 0.01 + (peak - 0.01) * s / args.warmup_steps
    t = min(1.0, (s - args.warmup_steps) / max(1, decay_steps - args.warmup_steps))
    return end + (peak - end) * 0.5 * (1 + math.cos(math.pi * t))


def needle(mask):
    s = model.params["scales"][mask].sort(dim=1, descending=True).values  # log scales: largest, middle, smallest
    return F.relu(s[:, 0] - s[:, 1] - math.log(6.0)).mean()


def intrinsics(scale, rows):
    """Per-frame pinhole matrices (a row's own "K", e.g. second-video frames, else the main camera's) at this scale."""
    K = torch.tensor(np.stack([np.asarray(r.get("K", K_full), np.float32) for r in rows]), device=device)
    K[:, :2] *= scale
    K[:, 0, 2] += 0.5
    K[:, 1, 2] += 0.5
    return K.contiguous()


def evaluate():
    values, indices = [], []
    with torch.no_grad():
        for row in held:
            image = cv2.cvtColor(cv2.imread(str(HERE / "frames" / f"{row['index']:05d}.jpg")), cv2.COLOR_BGR2RGB)
            target = torch.from_numpy(image).to(device).float() / 255
            w2c = torch.tensor(np.linalg.inv(np.asarray(row["camera_to_world"])), dtype=torch.float32, device=device)
            rgb = render(w2c[None], intrinsics(1.0, [row]), FULL_W, FULL_H, 3)[0][0].clamp(0, 1)
            values.append(float(-10 * torch.log10(F.mse_loss(rgb, target))))
            indices.append(row["index"])
    v, t = np.array(values), np.array(indices) / 1800.0
    new = np.array(indices) >= 100000  # second-video frames: reported apart, so the main numbers stay comparable
    if new.any():
        print(f"  second video held-out PSNR {v[new].mean():.2f} dB ({new.sum()} frames)", flush=True)
        v, t = v[~new], t[~new]
    weak = lambda lo, hi: float(v[(t >= lo) & (t < hi)].mean())
    print(f"  held-out PSNR {v.mean():.2f} dB; 8-12 min {weak(8, 12):.2f}; 24-28 min {weak(24, 28):.2f}; rest {float(v[~(((t >= 8) & (t < 12)) | (t >= 24))].mean()):.2f}", flush=True)
    return float(v.mean())


# ── Training loop ───────────────────────────────────────────────────

dataset = Frames(train)
if epoch == 0 and position == 0 and not args.bench:
    print("before fine-tuning (corrected poses):", flush=True)
    evaluate()
log = open(args.out / "train_log.jsonl", "a")
t_start = time.time()
last_checkpoint = time.time()
bench_times = []
skipped_views = 0
micro_steps = 0
rng = np.random.default_rng(1234)
swap_mtime = 0.0
while epoch < args.epochs:
    if order is None and args.poses_swap is not None and args.poses_swap.is_file() and args.poses_swap.stat().st_mtime > swap_mtime:
        swap_mtime = args.poses_swap.stat().st_mtime
        new = {f["index"]: f["camera_to_world"] for f in json.loads(args.poses_swap.read_text())["frames"]}
        if all(f["index"] in new for f in frames):
            for f in frames:
                f["camera_to_world"] = new[f["index"]]
            w2c_all = torch.tensor(np.linalg.inv(np.stack([np.asarray(f["camera_to_world"], np.float64) for f in train])), dtype=torch.float32)
            print(f"epoch {epoch + 1}: camera poses reloaded from {args.poses_swap}", flush=True)
        else:
            print(f"pose swap ignored: {args.poses_swap} lacks some frames", flush=True)
    if order is None:
        order = rng.choice(len(train), size=len(train), replace=True, p=draw_p).tolist()
        position = 0
    dataset.scale = schedule[epoch]
    width, height = round(FULL_W * dataset.scale), round(FULL_H * dataset.scale)
    sampler = order[position:]
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                                         collate_fn=collate, pin_memory=True, prefetch_factor=6,
                                         persistent_workers=False, drop_last=False)
    epoch_t0 = time.time()
    for items in loader:
        t0 = time.time()
        indices = [it[0] for it in items]
        target = torch.stack([it[1] for it in items]).to(device, non_blocking=True).float() / 255
        w2c = w2c_all[indices].to(device, non_blocking=True)
        sh_degree = 3 if args.init else min(3, step // 1000)  # a fine-tune keeps full view-dependent colour
        K_batch = intrinsics(dataset.scale, [train[i] for i in indices])
        total, used = 0.0, 0
        visible = None
        # Fast path: all views in one batched (packed) gsplat call.
        try:
            rgb, depth, alpha, info = render(w2c, K_batch, width, height, sh_degree)
            visible = torch.zeros(model.count, dtype=torch.bool, device=device)
            visible[info["gaussian_ids"]] = True
            e = exposure(torch.tensor(indices, device=device))
            rgb = rgb * e[:, None, None, :3].exp() + e[:, None, None, 3:]
            batch_loss = 0.8 * pixel_l1(rgb, target) + 0.2 * (
                1 - torch.stack([ssim(rgb[b], target[b]) for b in range(len(items))]).mean())
            batch_loss = batch_loss + 1e-3 * e.pow(2).mean() + args.needle * needle(visible)
            batch_loss = batch_loss + 0.01 * model.params["opacities"][visible].sigmoid().mean()
            batch_loss = batch_loss + 0.01 * model.params["scales"][visible].exp().mean() / scene_scale
            for b, it in enumerate(items):
                if it[2].numel() and (it[3] > 0).any():
                    batch_loss = batch_loss + args.depth_weight / len(items) * depth_prior_loss(
                        depth[b], alpha[b], it[2].to(device), it[3].to(device))
            if not torch.isfinite(batch_loss):
                raise FloatingPointError(f"nonfinite loss at step {step}")
            batch_loss.backward()
            total, used = float(batch_loss.detach()), 1
        except torch.OutOfMemoryError:
            rgb = depth = alpha = info = batch_loss = visible = None
            for optimizer in optimizers.values():
                optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            micro_steps += 1
        # Fallback after an out-of-memory batch: one view at a time (gradients add up), so peak
        # memory is one view's tile intersections; a view that still does not fit is skipped.
        if visible is None:
            visible = torch.zeros(model.count, dtype=torch.bool, device=device)
            for b, it in enumerate(items):
                rgb = depth = alpha = info = seen = view_loss = None
                try:
                    rgb, depth, alpha, info = render(w2c[b : b + 1], K_batch[b : b + 1], width, height, sh_degree)
                    e = exposure(torch.tensor([indices[b]], device=device))
                    rgb = rgb * e[:, None, None, :3].exp() + e[:, None, None, 3:]
                    view_loss = 0.8 * pixel_l1(rgb[0], target[b]) + 0.2 * (1 - ssim(rgb[0], target[b]))
                    seen = torch.zeros(model.count, dtype=torch.bool, device=device)
                    seen[info["gaussian_ids"]] = True
                    view_loss = view_loss + 0.01 * model.params["opacities"][seen].sigmoid().mean()
                    view_loss = view_loss + 0.01 * model.params["scales"][seen].exp().mean() / scene_scale + args.needle * needle(seen)
                    if it[2].numel() and (it[3] > 0).any():
                        view_loss = view_loss + args.depth_weight * depth_prior_loss(depth[0], alpha[0], it[2].to(device), it[3].to(device))
                    if not torch.isfinite(view_loss):
                        raise FloatingPointError(f"nonfinite loss at step {step}")
                    (view_loss / len(items)).backward()
                except torch.OutOfMemoryError:
                    rgb = depth = alpha = info = seen = view_loss = None
                    torch.cuda.empty_cache()
                    skipped_views += 1
                    continue
                visible |= seen
                total += float(view_loss.detach())
                used += 1
        loss = torch.tensor(total / max(used, 1))
        if used == 0:
            for optimizer in optimizers.values():
                optimizer.zero_grad(set_to_none=True)
            exposure_opt.zero_grad(set_to_none=True)
            step += 1
            position += len(items)
            continue
        for optimizer in optimizers.values():
            optimizer.step(visible)
            optimizer.zero_grad(set_to_none=True)
        exposure_opt.step()
        exposure_opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            model.params["quats"].copy_(F.normalize(model.params["quats"], dim=-1))
            model.params["scales"].clamp_(max=MAX_SCALE_LOG)
        strategy.step_post_backward(model.params, optimizers, strategy_state, step, info,
                                    lr=optimizers["means"].param_groups[0]["lr"])
        if args.recycle and step > 0 and step % args.recycle_every == 0 and step < args.recycle_until * total_steps:
            moved = recycle(args.recycle)
            if step % 1000 == 0:
                print(f"step {step}: recycled {moved} near-invisible Gaussians into under-fitted spots", flush=True)
        for name, optimizer in optimizers.items():
            if optimizer.param_groups[0]["params"][0] is not model.params[name]:
                raise RuntimeError("MCMC optimizer parameter handoff is inconsistent")
        optimizers["means"].param_groups[0]["lr"] = learning_rates["means"] * batch_lr * means_lr_fraction(step + 1)
        step += 1
        position += len(items)

        if args.bench:
            torch.cuda.synchronize()
            bench_times.append(time.time() - t0)
            if step == args.bench:
                steady = np.array(bench_times[20:])
                images_per_s = args.batch / steady.mean()
                print(json.dumps({"bench_steps": step, "batch": args.batch, "scale": dataset.scale, "packed": args.packed,
                                  "ms_per_step": round(1000 * steady.mean(), 1), "images_per_s": round(images_per_s, 2),
                                  "wall_images_per_s": round(step * args.batch / (time.time() - t_start), 2),
                                  "gaussians": model.count, "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                                  "hours_for_5_epochs_of_40k": round(5 * 40000 / images_per_s / 3600, 2)}), flush=True)
                raise SystemExit(0)
            continue
        if step % 50 == 0:
            elapsed = time.time() - t_start
            log.write(json.dumps({"step": step, "epoch": epoch, "loss": round(float(loss), 5), "means_lr_fraction": round(means_lr_fraction(step), 4), "gaussians": model.count, "skipped_views": skipped_views, "micro_steps": micro_steps,
                                  "elapsed_h": round(elapsed / 3600, 3)}) + "\n")
            log.flush()
        if step % 500 == 0:
            rate = position / max(time.time() - epoch_t0, 1e-6)
            print(f"step {step}/{total_steps} epoch {epoch + 1}/{args.epochs} {position}/{len(train)} "
                  f"loss {float(loss):.4f} gaussians {model.count} {rate:.1f} img/s micro {micro_steps} skipped {skipped_views} "
                  f"elapsed {(time.time() - t_start) / 3600:.2f} h", flush=True)
        if time.time() - last_checkpoint > args.checkpoint_minutes * 60:
            save_checkpoint()
            last_checkpoint = time.time()
    psnr = evaluate()
    print(f"epoch {epoch + 1} done in {(time.time() - epoch_t0) / 3600:.2f} h; held-out PSNR {psnr:.2f} dB "
          f"({len(held)} frames, full resolution)", flush=True)
    log.write(json.dumps({"epoch_done": epoch + 1, "psnr_held_out": psnr, "step": step}) + "\n")
    log.flush()
    epoch += 1
    order = None
    save_checkpoint()
    last_checkpoint = time.time()

save_ply(args.out / "scene.ply", model)
cameras = [{"name": f"{f['index']:05d}.jpg", "width": FULL_W, "height": FULL_H, "intrinsics": K_full.tolist(),
            "camera_to_world": f["camera_to_world"]} for f in train]
(args.out / "cameras.json").write_text(json.dumps(cameras) + "\n")
(args.out / "manifest.json").write_text(json.dumps({
    "gaussians": model.count, "steps": step, "epochs": args.epochs, "batch": args.batch, "schedule": schedule,
    "train_frames": len(train), "held_out_frames": len(held), "hours": round((time.time() - t_start) / 3600, 2),
    "initial_points": len(points)}, indent=2) + "\n")
print("saved", args.out / "scene.ply", flush=True)
