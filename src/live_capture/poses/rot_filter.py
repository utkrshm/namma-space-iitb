"""Rotations from sequential pairs only (robust), then drop retrieval pairs that disagree. Writes database_rot.db."""
import json, sqlite3, time
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation as Rot
R = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"); W = R / "sfm_gpu"
fr = json.loads((R / "frames/frames.json").read_text())["frames"]; N = len(fr); t = np.array([f["timestamp_s"] for f in fr]) / 60
z = np.load(W / "relrot.npz"); i, j, M = z["i"], z["j"], z["R"]
swap = i > j
i2, j2 = np.where(swap, j, i), np.where(swap, i, j); M = np.where(swap[:, None, None], M.transpose(0, 2, 1), M); i, j = i2, j2
seq = (j - i) <= 8
next_ = {(a, b): m for a, b, m in zip(i[seq], j[seq], M[seq]) if b - a == 1}
G = np.tile(np.eye(3), (N, 1, 1)); missing = 0
for k in range(N - 1):
    m = next_.get((k, k + 1)); missing += m is None; G[k + 1] = (m if m is not None else np.eye(3)) @ G[k]
ei, ej, Me = i[seq], j[seq], M[seq]; E = len(ei)
def residual(a, b, m): return Rot.from_matrix(m @ G[a] @ G[b].transpose(0, 2, 1)).as_rotvec()
for it in range(30):
    e = residual(ei, ej, Me); w = 1 / (1 + (np.linalg.norm(e, axis=1) / np.radians(2)) ** 2)
    Rij = G[ej] @ G[ei].transpose(0, 2, 1)
    rows = np.arange(3 * E).reshape(E, 3)
    A = sp.csr_matrix((np.r_[(-Rij).reshape(-1), np.tile(np.eye(3), (E, 1, 1)).reshape(-1)],
                       (np.r_[np.repeat(rows, 3, 1).reshape(-1), np.repeat(rows, 3, 1).reshape(-1)],
                        np.r_[np.tile(3 * ei[:, None] + np.arange(3), (1, 3)).reshape(-1), np.tile(3 * ej[:, None] + np.arange(3), (1, 3)).reshape(-1)])), shape=(3 * E, 3 * N))[:, 3:]
    Wm = sp.diags(np.repeat(w, 3))
    d = spsolve((A.T @ Wm @ A + 1e-9 * sp.eye(3 * N - 3)).tocsc(), A.T @ Wm @ e.reshape(-1))
    d = np.r_[np.zeros(3), d].reshape(N, 3)
    G = Rot.from_rotvec(d).as_matrix() @ G
    if np.abs(d).max() < 1e-3: break
e = np.degrees(np.linalg.norm(residual(ei, ej, Me), axis=1))
print(f"sequential fit: {it+1} iterations, missing next-frame pairs {missing}, residual median {np.median(e):.2f} p99 {np.percentile(e,99):.1f} deg")
ri, rj = i[~seq], j[~seq]
err = np.degrees(np.linalg.norm(residual(ri, rj, M[~seq]), axis=1))
for th in (10, 20, 30, 45, 90): print(f"retrieval pairs disagreeing > {th} deg: {(err>th).sum()} of {len(err)}")
bad = err > 25
blk = ((t[ri] >= 15.91) & (t[ri] < 16.73)) ^ ((t[rj] >= 15.91) & (t[rj] < 16.73))
print("pairs linking the rotated stretch to outside:", blk.sum(), "of which dropped:", (blk & bad).sum())
dst = W / "database_rot.db"; dst.unlink(missing_ok=True)
a = sqlite3.connect(f"file:{W/'database_cal.db'}?mode=ro", uri=True); b = sqlite3.connect(dst); a.backup(b); a.close()
ids = dict(b.execute("select name, image_id from images").fetchall())
for x, y in zip(ri[bad], rj[bad]):
    p, q = sorted((ids[fr[x]["name"]], ids[fr[y]["name"]])); pid = 2147483647 * p + q
    n1 = b.execute("delete from two_view_geometries where pair_id=?", (pid,)).rowcount; assert n1 == 1, (x, y)
    b.execute("delete from matches where pair_id=?", (pid,))
b.commit(); b.close()
json.dump([(int(x), int(y), float(v)) for x, y, v in zip(ri[bad], rj[bad], err[bad])], open(W / "dropped_rotation.json", "w"))
print("ROTFILTER_DONE dropped", int(bad.sum()))
