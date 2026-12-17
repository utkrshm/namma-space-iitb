"""Relative rotation of every verified pair in database_cal.db -> sfm_gpu/relrot.npz (rows i, j, inliers)."""
import json, multiprocessing as mp, time
from pathlib import Path
import numpy as np, pycolmap
R = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"); W = R / "sfm_gpu"
fr = json.loads((R / "frames/frames.json").read_text())["frames"]
with pycolmap.Database.open(W / "database_cal.db") as db:
    ids = {i.name: i.image_id for i in db.read_all_images()}; cam = db.read_all_cameras()[0]
    kps = [db.read_keypoints(ids[f["name"]])[:, :2].astype(float) for f in fr]
    order = {ids[f["name"]]: k for k, f in enumerate(fr)}
    pair_ids, geoms = db.read_two_view_geometries()
    pairs = []
    for pid, g in zip(pair_ids, geoms):
        a, b = pycolmap.pair_id_to_image_pair(pid)
        if len(g.inlier_matches) >= 25: pairs.append((order[a], order[b], g))
def one(n):
    i, j, g = pairs[n]
    if not pycolmap.estimate_two_view_geometry_pose(cam, kps[i], cam, kps[j], g): return None
    return i, j, len(g.inlier_matches), g.cam2_from_cam1.rotation.matrix()
if __name__ == "__main__":
    t = time.time()
    with mp.get_context("fork").Pool(24) as pool: out = [o for o in pool.map(one, range(len(pairs)), chunksize=50) if o]
    np.savez(W / "relrot.npz", i=[o[0] for o in out], j=[o[1] for o in out], n=[o[2] for o in out], R=np.stack([o[3] for o in out]))
    print("RELROT_DONE", len(out), "of", len(pairs), f"{time.time()-t:.0f}s")
