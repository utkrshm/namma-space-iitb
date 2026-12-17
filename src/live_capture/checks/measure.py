"""Measure a splat with a pose set: held-out PSNR (overall, weak sections), trained-view PSNR, render-vs-photo shift.

Usage: measure.py <checkpoint.pt> <poses.json> <label> [--sheet other_checkpoint other_poses]
Writes inspect/measure_<label>.json; with --sheet also before/after image rows (photo | A | B) of fixed views.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, torch
import torch.nn.functional as F
from gsplat import rasterization

S = Path("/home/utkarsh/final_capture/splat"); O = Path("/home/utkarsh/final_capture/inspect")
SHEET_VIEWS = (46314, 45255, 15084, 16878)  # worst held-out frames of the epoch-12 splat


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True); p = ck["params"]
    m = {"means": p["means"].float().cuda(), "quats": F.normalize(p["quats"].float(), dim=-1).cuda(), "scales": p["scales"].float().exp().cuda(),
         "op": p["opacities"].float().sigmoid().cuda(), "sh": torch.cat((p["sh0"], p["shn"]), 1).float().cuda()}
    del ck
    return m


def draw(M, w2c, K):
    o, _, _ = rasterization(M["means"], M["quats"], M["scales"], M["op"], M["sh"], w2c[None], K[None], 720, 1280, sh_degree=3, packed=True, rasterize_mode="antialiased")
    return o[0].clamp(0, 1)


def setup(poses_path):
    poses = json.loads(Path(poses_path).read_text()); K = torch.tensor(poses["summary"]["intrinsics_opencv"], dtype=torch.float32, device="cuda"); K[0, 2] += .5; K[1, 2] += .5
    return poses["frames"], K


def w2c_of(f): return torch.linalg.inv(torch.tensor(np.asarray(f["camera_to_world"]), dtype=torch.float32, device="cuda"))
def photo(f): return torch.from_numpy(cv2.imread(str(S / f"frames/{f['index']:05d}.jpg"))[..., ::-1].copy()).cuda().float() / 255
def psnr(a, t): return float(-10 * torch.log10(F.mse_loss(a, t)))


def psnr_colour_fit(a, t):
    """PSNR after a per-image affine colour fit (3x3 + offset), as SpaceGen's audit: exposure is not geometry."""
    X = torch.cat((a.reshape(-1, 3), torch.ones(a.numel() // 3, 1, device=a.device)), 1)
    M = torch.linalg.lstsq(X, t.reshape(-1, 3)).solution
    return psnr((X @ M).reshape(t.shape).clamp(0, 1), t)
def u8(t): return (t.cpu().numpy()[..., ::-1] * 255).astype(np.uint8)


def measure(ckpt, poses_path, label):
    M = load_model(ckpt); frames, K = setup(poses_path)
    held = [f for i, f in enumerate(frames) if i % 100 == 50]; trainv = [f for i, f in enumerate(frames) if i % 100 == 49]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, t, shift, hc = [], [], [], []
    with torch.no_grad():
        for f in held:
            a = draw(M, w2c_of(f), K); g = photo(f)
            h.append((f["index"], psnr(a, g))); hc.append((f["index"], psnr_colour_fit(a, g)))
        for f in trainv:
            a = draw(M, w2c_of(f), K); g = photo(f); t.append((f["index"], psnr(a, g)))
            ga = cv2.cvtColor(u8(a), cv2.COLOR_BGR2GRAY); gt = cv2.cvtColor(u8(g), cv2.COLOR_BGR2GRAY)
            fl = dis.calc(gt, ga, None); tex = cv2.Laplacian(cv2.GaussianBlur(gt, (5, 5), 0), cv2.CV_32F) ** 2 > 50
            if tex.sum() > 500: shift.append((f["index"], float(np.median(np.linalg.norm(fl, axis=2)[tex]))))
    hv = np.array(h); tv = np.array(t); sv = np.array(shift); hcv = np.array(hc)
    sec = lambda a, lo, hi: float(a[(a[:, 0] >= lo * 1800) & (a[:, 0] < hi * 1800), 1].mean())
    out = {"label": label, "held_out": float(hv[:, 1].mean()), "held_out_colour_fit": float(hcv[:, 1].mean()),
           "held_8_12_colour_fit": sec(hcv, 8, 12), "held_24_28_colour_fit": sec(hcv, 24, 28), "held_8_12": sec(hv, 8, 12), "held_24_28": sec(hv, 24, 28),
           "trained_views": float(tv[:, 1].mean()), "shift_px_median": float(np.median(sv[:, 1])), "shift_px_90": float(np.percentile(sv[:, 1], 90)),
           "shift_12_16": float(np.median(sv[(sv[:, 0] >= 12 * 1800) & (sv[:, 0] < 16 * 1800), 1])), "shift_24_28": float(np.median(sv[sv[:, 0] >= 24 * 1800, 1]))}
    (O / f"measure_{label}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    return M, frames, K


if __name__ == "__main__":
    M, frames, K = measure(sys.argv[1], sys.argv[2], sys.argv[3])
    if "--sheet" in sys.argv:
        k = sys.argv.index("--sheet"); B = load_model(sys.argv[k + 1]); fb, KB = setup(sys.argv[k + 2])
        ia = {f["index"]: f for f in frames}; ib = {f["index"]: f for f in fb}; rows = []
        with torch.no_grad():
            for idx in SHEET_VIEWS:
                rows.append(np.hstack([cv2.resize(x, (360, 640)) for x in (u8(photo(ia[idx])), u8(draw(B, w2c_of(ib[idx]), KB)), u8(draw(M, w2c_of(ia[idx]), K)))]))
        cv2.imwrite(str(O / f"before_after_{sys.argv[3]}.jpg"), np.vstack([np.hstack(rows[:2]), np.hstack(rows[2:])]))
        print("sheet written", flush=True)
