"""Copy the verified database, set calibrated intrinsics, drop weak retrieval pairs, re-verify."""
import json, shutil, sqlite3, time
from pathlib import Path
import numpy as np, pycolmap
R = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"); W = R / "sfm_gpu"
t0 = time.time()
dst = W / "database_cal.db"; dst.unlink(missing_ok=True)
a = sqlite3.connect(f"file:{W/'database.db'}?mode=ro", uri=True); b = sqlite3.connect(dst); a.backup(b); a.close(); b.close()
cal = next(iter(pycolmap.Reconstruction(W / "calib/0").cameras.values())).params
names = [f["name"] for f in json.loads((R / "frames/frames.json").read_text())["frames"]]
listing = json.loads((R / "sfm/features/pairs.json").read_text())
dropped = {tuple(x[:2]) for x in json.loads((W / "dropped_retrieval.json").read_text())["dropped"]}
ret = [p for p in listing if p["kind"] == "retrieval" and p["accepted"] and (p["i"], p["j"]) not in dropped]
byi = {}
for p in ret: byi.setdefault(p["i"], []).append(p["j"])
def support(i, j, w=5): return sum(1 for d in range(-w, w + 1) for j2 in byi.get(i + d, []) if abs(j2 - j) <= w and (i + d, j2) != (i, j))
weak = [p for p in ret if not ((p["fundamental_inliers"] >= 100 and support(p["i"], p["j"]) >= 3) or p["fundamental_inliers"] >= 300)]
print("retrieval", len(ret), "dropping weak", len(weak), "keeping", len(ret) - len(weak), flush=True)
json.dump([(p["i"], p["j"]) for p in weak], open(W / "dropped_weak_loops.json", "w"))
with pycolmap.Database.open(dst) as db:
    ids = {im.name: im.image_id for im in db.read_all_images()}
    for c in db.read_all_cameras():
        c.params = cal; c.has_prior_focal_length = True; db.update_camera(c)
    for p in weak: db.delete_matches(ids[names[p["i"]]], ids[names[p["j"]]])
    db.clear_two_view_geometries()
weakset = {(p["i"], p["j"]) for p in weak}
lines = [f"{names[p['i']]} {names[p['j']]}" for p in listing if p["accepted"] and (p["i"], p["j"]) not in dropped | weakset]
(W / "pairs_cal.txt").write_text("\n".join(lines) + "\n")
o = pycolmap.TwoViewGeometryOptions(); o.min_num_inliers = 25; o.ransac.max_error = 4.0
pycolmap.verify_matches(dst, W / "pairs_cal.txt", o)
print("RECAL_DONE", len(lines), "pairs", [round(float(x), 4) for x in cal], f"{time.time()-t0:.0f}s", flush=True)
