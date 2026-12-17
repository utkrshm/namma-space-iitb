"""Phase 4: geometric validation of a solved model. Run with the spacegen venv: validate.py <model_dir> <tag>"""
import json, sys, time
from pathlib import Path
import numpy as np, pycolmap, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from spacegen.sfm.solve import continuity
R = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"); M = Path("/home/utkarsh/final_capture/monitor")
mdir, tag = Path(sys.argv[1]), sys.argv[2]
frames = json.loads((R / "frames/frames.json").read_text())["frames"]
ts = {f["name"]: f["timestamp_s"] for f in frames}; N = len(frames)
rec = pycolmap.Reconstruction(mdir)
reg = [i for i in rec.images.values() if i.has_pose]
rep = {"model": str(mdir), "registered": len(reg), "of": N, "points": len(rec.points3D)}
npts = np.array([i.num_points3D for i in reg]); rep["obs_per_camera"] = {"min": int(npts.min()), "p10": float(np.percentile(npts, 10)), "median": float(np.median(npts))}
rep["usable_cameras_ge30_points"] = int((npts >= 30).sum())
err = np.array([p.error for p in rec.points3D.values()]); rep["point_reproj_px"] = {"mean": float(err.mean()), "median": float(np.median(err)), "p90": float(np.percentile(err, 90))}
rep["cameras"] = {c.camera_id: (c.model.name, [round(x, 3) for x in c.params]) for c in rec.cameras.values()}
c = continuity(rec, frames); rep["continuity"] = {"jumps": len(c["jumps"]), "isolated": len(c["isolated"])}
# coverage over time (per 2-minute bin)
names = {i.name for i in reg}; cov = []
for a in range(0, 1600, 120):
    idx = [f["name"] for f in frames if a <= f["timestamp_s"] < a + 120]
    cov.append((a // 60, round(sum(n in names for n in idx) / max(len(idx), 1), 3)))
rep["coverage_by_2min"] = cov
order = sorted(reg, key=lambda i: ts[i.name]); t = np.array([ts[i.name] for i in order]); C = np.stack([np.asarray(i.projection_center()) for i in order])
# ARCore alignment on good-tracking keyframes
tr = json.loads(Path("/home/utkarsh/final_capture/raw/PT_20261216_103001/track.json").read_text()); F = np.array(tr["frames"], float)
sel = [k for k, i in enumerate(order) if ts[i.name] < 115.7 and F[min(np.searchsorted(F[:, 0], ts[i.name]), len(F) - 1), 8] == 1]
def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); d = np.sign(np.linalg.det(U @ Vt)); D = np.diag([1, 1, d])
    Rm = U @ D @ Vt; s = (S * np.diag(D)).sum() / Xc.var(0).sum(); return s, Rm, my - s * Rm @ mx
arcore_ok = False
if len(sel) >= 20:
    P = np.stack([F[min(np.searchsorted(F[:, 0], ts[order[k].name]), len(F) - 1), 1:4] for k in sel])
    s, Rm, tt = umeyama(C[sel], P); res = np.linalg.norm((s * (C[sel] @ Rm.T) + tt) - P, axis=1)
    span = np.percentile(np.linalg.norm(P[:, None] - P[None], axis=2), 75)
    rep["arcore"] = {"n": len(sel), "scale_m_per_unit": float(s), "rmse_m": float(np.sqrt((res ** 2).mean())), "p90_m": float(np.percentile(res, 90)), "p90_pct_of_span": float(100 * np.percentile(res, 90) / span)}
    arcore_ok = True; up = Rm.T @ np.array([0, 1.0, 0])  # ARCore +Y expressed in SfM coordinates
else:
    rep["arcore"] = {"n": len(sel), "note": "too few overlapping keyframes registered"}
    u, _, vt = np.linalg.svd(C - C.mean(0)); up = vt[2]
up = up / np.linalg.norm(up); h = (C - C.mean(0)) @ up
b = np.linalg.svd((C - C.mean(0)) - np.outer(h, up))[2][:2]; xy = (C - C.mean(0)) @ b.T
# cross-loop check: median Sampson error of retained retrieval matches under final poses
db_rep = json.loads((R / "sfm_gpu/db_report.json").read_text()) if (R / "sfm_gpu/db_report.json").exists() else {}
lst = json.loads((R / "sfm/features/pairs.json").read_text()); drop = {tuple(x[:2]) for x in json.loads((R / "sfm_gpu/dropped_retrieval.json").read_text())["dropped"]}
ret = [p for p in lst if p["kind"] == "retrieval" and p["accepted"] and (p["i"], p["j"]) not in drop]
byname = {i.name: i for i in reg}; cam = next(iter(rec.cameras.values())); bad = []
with np.load(R / "sfm/features/matches.npz") as Z:
    for p in ret:
        a, b2 = byname.get(frames[p["i"]]["name"]), byname.get(frames[p["j"]]["name"])
        if a is None or b2 is None: continue
        mt = Z[f"{p['i']}-{p['j']}"]
        fa = np.load(R / f"sfm/features/{Path(a.name).stem}.npz")["keypoints"][mt[:, 0]]; fb = np.load(R / f"sfm/features/{Path(b2.name).stem}.npz")["keypoints"][mt[:, 1]]
        ra, rb = a.cam_from_world(), b2.cam_from_world(); rel = rb * ra.inverse()
        E = np.cross(np.eye(3), rel.translation).T if False else None
        t_ = rel.translation; Tx = np.array([[0, -t_[2], t_[1]], [t_[2], 0, -t_[0]], [-t_[1], t_[0], 0]]); E = Tx @ rel.rotation.matrix()
        xa = np.stack([cam.cam_from_img(q) for q in fa]); xb = np.stack([cam.cam_from_img(q) for q in fb])
        xa1 = np.c_[xa, np.ones(len(xa))]; xb1 = np.c_[xb, np.ones(len(xb))]; Ex = xa1 @ E.T; Etx = xb1 @ E
        num = (xb1 * Ex).sum(1) ** 2; den = Ex[:, 0] ** 2 + Ex[:, 1] ** 2 + Etx[:, 0] ** 2 + Etx[:, 1] ** 2
        samp = np.sqrt(num / np.maximum(den, 1e-12)) * cam.params[0]
        bad.append((p["i"], p["j"], float(np.median(samp)), float(np.mean(samp < 4))))
    if bad:
        med = np.array([x[2] for x in bad]); inl = np.array([x[3] for x in bad])
        rep["cross_loop"] = {"pairs_checked": len(bad), "median_sampson_px_p50": float(np.median(med)), "p90": float(np.percentile(med, 90)), "pairs_median_gt_4px": int((med > 4).sum()), "pairs_inlier_frac_lt_0.5": int((inl < 0.5).sum())}
        json.dump(sorted(bad, key=lambda x: -x[2])[:200], open(R / f"sfm_gpu/worst_loops_{tag}.json", "w"))
json.dump(rep, open(R / f"sfm_gpu/validation_{tag}.json", "w"), indent=1, default=str)
print(json.dumps(rep, indent=1, default=str)[:4000])
# plots coloured by capture time
fig, a = plt.subplots(figsize=(9, 9)); sc = a.scatter(xy[:, 0], xy[:, 1], c=t / 60, s=3, cmap="turbo"); a.plot(xy[:, 0], xy[:, 1], lw=.2, c="gray")
a.set_aspect("equal"); plt.colorbar(sc, label="capture time (min)"); a.set_title(f"[{tag}] top-down, {len(t)}/{N} cameras" + (" (up from ARCore fit)" if arcore_ok else " (up = PCA)")); fig.savefig(M / f"gpu_topdown_{tag}.png", dpi=110); plt.close(fig)
fig, a = plt.subplots(figsize=(11, 4)); a.plot(t / 60, h, lw=.7); a.set_xlabel("capture time (min)"); a.set_ylabel("height along up axis (SfM units)"); a.grid(alpha=.3); a.set_title(f"[{tag}] height over time"); fig.savefig(M / f"gpu_height_{tag}.png", dpi=110, bbox_inches="tight"); plt.close(fig)
pts = list(rec.points3D.values()); rng = np.random.default_rng(0); pick = rng.choice(len(pts), min(150000, len(pts)), replace=False)
PX = np.stack([pts[k].xyz for k in pick]); first = np.array([min(ts[rec.images[e.image_id].name] for e in pts[k].track.elements) for k in pick]) / 60
PXc = (PX - C.mean(0)); pxy = PXc @ b.T
lim = np.percentile(np.abs(xy), 99) * 1.2; keep = (np.abs(pxy) < lim).all(1)
fig, a = plt.subplots(figsize=(9, 9)); sc = a.scatter(pxy[keep, 0], pxy[keep, 1], c=first[keep], s=.3, cmap="turbo"); a.set_aspect("equal"); plt.colorbar(sc, label="first-seen time (min)"); a.set_title(f"[{tag}] sparse points, top-down, coloured by first observation"); fig.savefig(M / f"gpu_points_{tag}.png", dpi=110); plt.close(fig)
print("VALIDATE_DONE")
