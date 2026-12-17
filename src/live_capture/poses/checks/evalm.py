"""Same image-based tests for any model: Sampson error of verified pairs under model poses, plus jumps/weak/stairs. evalm.py name=dir ..."""
import json, sys, numpy as np, pycolmap
R = "/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"
fr = json.loads(open(R + "/frames/frames.json").read())["frames"]; t = np.array([f["timestamp_s"] for f in fr]) / 60
rng = np.random.default_rng(0)
with pycolmap.Database.open(R + "/sfm_gpu/database_cal.db") as db:
    ids = {i.name: i.image_id for i in db.read_all_images()}; order = {ids[f["name"]]: k for k, f in enumerate(fr)}
    kps = [db.read_keypoints(ids[f["name"]])[:, :2].astype(float) for f in fr]
    pair_ids, geoms = db.read_two_view_geometries(); pairs = []
    for pid, g in zip(pair_ids, geoms):
        a, b = pycolmap.pair_id_to_image_pair(pid); m = np.asarray(g.inlier_matches)
        if len(m) >= 25:
            if len(m) > 100: m = m[rng.choice(len(m), 100, replace=False)]
            pairs.append((order[a], order[b], m))
rot_bad = {tuple(x[:2]) for x in json.load(open(R + "/sfm_gpu/dropped_rotation.json"))}
for arg in sys.argv[1:]:
    name, d = arg.split("=", 1); rec = pycolmap.Reconstruction(d); im = {i.name: i for i in rec.images.values()}
    cam = next(iter(rec.cameras.values()))
    rays = [None] * len(fr); Rm = []; C = []
    for k, f in enumerate(fr):
        T = im[f["name"]].cam_from_world(); Rm.append(T.rotation.matrix()); C.append(im[f["name"]].projection_center())
        rays[k] = np.c_[cam.cam_from_img(kps[k]), np.ones(len(kps[k]))]
    C = np.array(C); f = cam.params[0]
    res = {}
    for i, j, m in pairs:
        Rr = Rm[j] @ Rm[i].T; tr = Rm[j] @ (C[i] - C[j]); n = np.linalg.norm(tr)
        kind = "far" if j - i > 8 else "near"
        if n < 1e-9: res.setdefault(kind, []).append((i, j, 1e3)); continue
        x = tr / n; E = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]]) @ Rr
        a, b = rays[i][m[:, 0]], rays[j][m[:, 1]]; l2 = a @ E.T; l1 = b @ E
        s = np.abs((b * l2).sum(1)) / np.sqrt((l2[:, :2] ** 2).sum(1) + (l1[:, :2] ** 2).sum(1)) * f
        res.setdefault(kind, []).append((i, j, float(np.median(s))))
    out = [name]
    for kind in ("near", "far"):
        keep = np.array([v for i, j, v in res[kind] if (i, j) not in rot_bad])
        out.append(f"{kind} pairs ok(<4px) {100*(keep<4).mean():.1f}% badly off(>20px) {100*(keep>20).mean():.1f}% (n={len(keep)})")
    step = np.linalg.norm(np.diff(C, axis=0), axis=1)
    obs = np.array([im[g["name"]].num_points3D for g in fr])
    out.append(f"jumps {int((step>12*np.median(step)).sum())} weak(<30 pts) {int((obs<30).sum())} points {len(rec.points3D)}")
    print(" | ".join(out), flush=True)
