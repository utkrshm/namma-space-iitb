"""Double floor only where you walked (within 0.35 m of the camera path), stairs and aisle climb excluded."""
import json, sys, numpy as np, open3d as o3d
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from spacegen.sfm import load_solution
run = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"); s = load_solution(run / "sfm", run / "frames")
import sys as _s; _s.path.insert(0, "/home/utkarsh/final_capture/floorfix"); import override; s = override.apply(s)
F = np.array(json.load(open("/home/utkarsh/final_capture/raw/PT_20261216_103001/track.json"))["frames"], float)
upcam = (Rot.from_quat(F[[f["index"] for f in s.frames], 4:8]).as_matrix() @ np.diag([1, -1, -1]))[:, 1, :]
up = np.median(np.array([c.camera_to_world[:3, :3] @ u for c, u in zip(s.cameras, upcam)]), 0); up /= np.linalg.norm(up)
e1 = np.cross(up, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); B = np.stack([e1, np.cross(up, e1), up])
C = np.array([c.camera_to_world[:3, 3] for c in s.cameras]) @ B.T; t = np.array([f["timestamp_s"] for f in s.frames]) / 60
flat = ~(((t > 5.9) & (t < 7.1)) | ((t > 17.6) & (t < 18.7)) | ((t > 20.0) & (t < 21.5)))
for path in sys.argv[1:]:
    m = o3d.io.read_triangle_mesh(path); V = np.asarray(m.vertices) @ B.T; tri = V[np.asarray(m.triangles)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); a = np.linalg.norm(n, axis=1) / 2
    keep = n[:, 2] / np.maximum(2 * a, 1e-12) > 0.9; c = tri.mean(1)[keep]; a = a[keep]
    d, k = cKDTree(C[flat, :2]).query(c[:, :2]); drop = C[flat][k, 2] - c[:, 2]
    sel = (d < 0.35) & (drop > 0.7) & (drop < 1.8); c, a, k = c[sel], a[sel], k[sel]
    cell = 0.25; key = np.floor(c[:, :2] / cell).astype(int); o = np.lexsort((c[:, 2], key[:, 1], key[:, 0])); key, z, a, k = key[o], c[o, 2], a[o], k[o]
    st = np.r_[0, np.flatnonzero(np.any(np.diff(key, axis=0) != 0, axis=1)) + 1, len(key)]; sep, tm = [], []
    for i, j in zip(st, st[1:]):
        cut = np.r_[0, np.flatnonzero(np.diff(z[i:j]) > 0.06) + 1, j - i]
        L = [z[i + p:i + q].mean() for p, q in zip(cut, cut[1:]) if a[i + p:i + q].sum() > 0.25 * cell * cell]
        if L: sep.append(max(L) - min(L) if len(L) > 1 else 0); tm.append(t[flat][k[i]])
    sep, tm = np.array(sep), np.array(tm); dbl = (sep > 0.08) & (sep < 0.8)
    h = np.histogram(tm[dbl], bins=np.arange(0, 28, 4))[0]
    print(f"{Path(path).parent.name}/{Path(path).name}: walked floor cells {len(sep)}, double {dbl.sum()} ({100*dbl.mean():.1f}%), median gap {np.median(sep[dbl]):.2f} m; by 4-min window {h.tolist()}")
