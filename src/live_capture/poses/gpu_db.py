"""Phase 1: filter retrieval pairs by neighbourhood support, then build ONE verified COLMAP database in sfm_gpu/."""
import json, time, resource
from pathlib import Path
import numpy as np, pycolmap
from spacegen.config import SfmConfig
from spacegen.contracts import write_text_atomic
from spacegen.sfm.features import load_features
import spacegen.sfm.mapping as mp

R = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture")
out = R / "sfm_gpu"; out.mkdir(exist_ok=True)
cache = R / "sfm/features"
cfg = SfmConfig()
frames = json.loads((R / "frames/frames.json").read_text())["frames"]
names = [f["name"] for f in frames]
T = {}
def timed(label, fn):
    def w(*a, **k):
        t = time.time(); r = fn(*a, **k); T[label] = T.get(label, 0) + time.time() - t; print(f"[{label}] {time.time()-t:.0f}s", flush=True); return r
    return w
pycolmap.import_images = timed("import_images", pycolmap.import_images)
pycolmap.verify_matches = timed("geometric_verification", pycolmap.verify_matches)
mp._calibrate_focal = timed("focal_calibration", mp._calibrate_focal)

t0 = time.time()
listing = json.loads((cache / "pairs.json").read_text())
with np.load(cache / "matches.npz") as z: matches = {tuple(map(int, k.split("-"))): z[k] for k in z.files}
feats = load_features(cache, names); T["load"] = time.time() - t0
acc = [p for p in listing if p["accepted"]]
seq = [p for p in acc if p["kind"] == "sequential"]; ret = [p for p in acc if p["kind"] == "retrieval"]
print("frontend accepted", len(acc), "sequential", len(seq), "retrieval", len(ret), flush=True)
R_ = {(p["i"], p["j"]) for p in ret}; byi = {}
for (i, j) in R_: byi.setdefault(i, []).append(j)
def support(i, j, w=5):
    return sum(1 for di in range(-w, w + 1) for j2 in byi.get(i + di, []) if abs(j2 - j) <= w and (i + di, j2) != (i, j))
keep, drop = [], []
for p in ret:
    s = support(p["i"], p["j"]); p["support"] = s
    (keep if (s >= 1 or p.get("fundamental_inliers", 0) >= 150) else drop).append(p)
print("retrieval kept", len(keep), "dropped (isolated, <150 inliers)", len(drop), flush=True)
json.dump({"dropped": [(p["i"], p["j"], p.get("fundamental_inliers"), p.get("planar_fraction")) for p in drop]}, open(out / "dropped_retrieval.json", "w"))
final = {(p["i"], p["j"]): matches[(p["i"], p["j"])] for p in seq + keep}
t = time.time()
db = mp.build_database(out, R / "frames/images", frames, feats, final, cfg)
T["build_database_total"] = time.time() - t
info = json.loads((out / "database.json").read_text())
with pycolmap.Database.open(db) as d:
    n_two = sum(1 for _ in range(0))  # placeholder
    tvg = d.read_two_view_geometries() if hasattr(d, "read_two_view_geometries") else None
    cams = {c.camera_id: (c.model.name, list(c.params)) for c in d.read_all_cameras()}
rep = {"timings_s": T, "frontend_accepted": len(acc), "sequential": len(seq), "retrieval_in": len(ret), "retrieval_kept": len(keep), "retrieval_dropped": len(drop),
       "pairs_written": len(final), "focal": info.get("focal"), "cameras": cams, "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
write_text_atomic(out / "db_report.json", json.dumps(rep, indent=1, default=str) + "\n")
print("DB_DONE", json.dumps(rep, default=str)[:1500], flush=True)
