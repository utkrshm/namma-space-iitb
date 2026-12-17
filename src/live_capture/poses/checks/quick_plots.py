"""Fast trajectory plots for a model and send to Telegram. quick_plots.py <model_dir> <tag> <note>"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, pycolmap, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"); M = Path("/home/utkarsh/final_capture/monitor")
mdir, tag, note = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
fr = json.loads((R / "frames/frames.json").read_text())["frames"]; ts = {f["name"]: f["timestamp_s"] for f in fr}
rec = pycolmap.Reconstruction(mdir)
L = sorted([(ts[i.name], np.asarray(i.projection_center())) for i in rec.images.values() if i.has_pose], key=lambda x: x[0])
t = np.array([x[0] for x in L]); C = np.stack([x[1] for x in L])
F = np.array(json.loads(Path("/home/utkarsh/final_capture/raw/PT_20261216_103001/track.json").read_text())["frames"], float)
k = np.array([n for n in range(len(t)) if t[n] < 115.7 and F[min(np.searchsorted(F[:, 0], t[n]), len(F) - 1), 8] == 1])
info = "up axis = flattest path direction (PCA)"; up = None
if len(k) >= 20:
    X = C[k]; Y = np.stack([F[min(np.searchsorted(F[:, 0], t[n]), len(F) - 1), 1:4] for n in k])
    Xc, Yc = X - X.mean(0), Y - Y.mean(0); U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); Rm = U @ D @ Vt
    s = (S * np.diag(D)).sum() / Xc.var(0).sum(); res = np.linalg.norm(s * Xc @ Rm.T - Yc, axis=1)
    up = Rm.T @ np.array([0, 1.0, 0]); C = (C - X.mean(0)) * s
    info = f"metres and up axis from ARCore fit on {len(k)} frames: RMSE {np.sqrt((res**2).mean()):.2f} m, p90 {np.percentile(res, 90):.2f} m"
else:
    C = C - C.mean(0); up = np.linalg.svd(C)[2][2]
up = up / np.linalg.norm(up); h = (C - C.mean(0)) @ up
b = np.linalg.svd((C - C.mean(0)) - np.outer(h, up))[2][:2]; xy = (C - C.mean(0)) @ b.T
step = np.linalg.norm(np.diff(C, axis=0), axis=1); jumps = int((step > 12 * np.median(step)).sum())
head = f"[{tag}] {len(t)}/{len(fr)} cameras, {jumps} jumps > 12x median step. {note}\n{info}"
fig, a = plt.subplots(figsize=(10, 9)); sc = a.scatter(xy[:, 0], xy[:, 1], c=t / 60, s=4, cmap="turbo"); a.plot(xy[:, 0], xy[:, 1], lw=.25, c="gray")
a.scatter(*xy[0], c="k", s=90, label="first"); a.scatter(*xy[-1], c="k", marker="X", s=90, label="last"); a.legend(); a.set_aspect("equal"); a.set_title("Top-down  " + head, fontsize=9)
plt.colorbar(sc, label="capture time (min)"); fig.savefig(M / f"q_top_{tag}.png", dpi=120); plt.close(fig)
fig, a = plt.subplots(figsize=(12, 4)); a.plot(t / 60, h, lw=.8); a.grid(alpha=.3); a.set_xlabel("capture time (min)"); a.set_ylabel("height (up axis)"); a.set_title("Height over time  " + head, fontsize=9)
fig.savefig(M / f"q_height_{tag}.png", dpi=120, bbox_inches="tight"); plt.close(fig)
print(head)
r = subprocess.run(["/home/utkarsh/.local/bin/herdr-tg", "send-image", str(M / f"q_top_{tag}.png"), str(M / f"q_height_{tag}.png")], capture_output=True, text=True); print(r.stdout, r.stderr[-200:])
