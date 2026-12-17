"""Use per-frame phone gravity to test tilt/bend and rebuild height. gravity.py name=model_dir ..."""
import json, sys, numpy as np, pycolmap, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
R = "/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"
fr = json.load(open(R + "/frames/frames.json"))["frames"]; t = np.array([f["timestamp_s"] for f in fr]); m = t / 60
F = np.array(json.load(open("/home/utkarsh/final_capture/raw/PT_20261216_103001/track.json"))["frames"], float); a = F[[f["index"] for f in fr]]
Q = Rot.from_quat(a[:, 4:8]).as_matrix() @ np.diag([1, -1, -1]); up_cam = Q[:, 1, :]
good = (a[:, 8] == 1) & (t < 115.7)
out = {}
for arg in sys.argv[1:]:
    name, d = arg.split("=", 1); rec = pycolmap.Reconstruction(R + "/" + d); im = {i.name: i for i in rec.images.values()}
    C = np.array([im[f["name"]].projection_center() for f in fr]); W = np.array([im[f["name"]].cam_from_world().rotation.matrix().T for f in fr])
    g = (W @ up_cam[:, :, None])[:, :, 0]
    u = np.median(g, 0); u /= np.linalg.norm(u); ug = np.median(g[good], 0); ug /= np.linalg.norm(ug)
    ang = np.degrees(np.arccos(np.clip(g @ u, -1, 1)))
    # scale from ARCore positions while tracking was good
    X = C[good]; Y = a[good, 1:4]; scale = np.linalg.norm(Y - Y.mean(0)) / np.linalg.norm(X - X.mean(0))
    # local up: gravity smoothed over about 10 s, so a bent model is followed
    local = np.array([np.median(g[max(0, k - 15):k + 16], 0) for k in range(len(fr))]); local /= np.linalg.norm(local, axis=1)[:, None]
    step = np.diff(C, axis=0) * scale; jump = np.linalg.norm(step, axis=1) > 0.6
    dh = (step * local[:-1]).sum(1); dh[jump] = 0
    h_old = scale * (C - C[good].mean(0)) @ ug
    h_one = scale * (C - C[good].mean(0)) @ u
    h_loc = np.r_[0, np.cumsum(dh)]
    print(f"{name}: gravity spread median {np.median(ang):.1f} deg p95 {np.percentile(ang,95):.1f} | first-2-min up vs whole-video up {np.degrees(np.arccos(np.clip(u@ug,-1,1))):.1f} deg | jump steps ignored {int(jump.sum())}")
    print("   per 2 min  [local tilt deg, height old, height gravity-following]:", " ".join(f"{k}:[{np.degrees(np.arccos(np.clip(local[(m>=k)&(m<k+2)].mean(0)@u/np.linalg.norm(local[(m>=k)&(m<k+2)].mean(0)),-1,1))):.0f},{np.median(h_old[(m>=k)&(m<k+2)]):+.1f},{np.median(h_loc[(m>=k)&(m<k+2)]):+.1f}]" for k in range(0, 27, 2)))
    out[name] = (h_old, h_loc)
fig, ax = plt.subplots(len(out), 1, figsize=(15, 3.6 * len(out)), squeeze=False)
for axx, (name, (h0, h1)) in zip(ax[:, 0], out.items()):
    axx.plot(m, h0, lw=.8, c="gray", label="before (up from first 2 min)"); axx.plot(m, h1, lw=1.2, c="C0", label="after (phone gravity, frame by frame)")
    axx.set_title(name); axx.set_ylabel("height m"); axx.grid(alpha=.3); axx.set_xticks(range(0, 28)); axx.legend(loc="lower left")
ax[-1, 0].set_xlabel("minutes"); fig.tight_layout(); fig.savefig("/home/utkarsh/final_capture/monitor/z_gravity.png", dpi=100)
