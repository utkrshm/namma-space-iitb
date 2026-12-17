"""Ray-pick 3D points (floor frame) from pixels of frames at 360x640. Usage: pick.py frame:u:v ..."""
import sys, numpy as np, open3d as o3d
from common import *
C, Rf, t, names = cameras(); idx = {n: i for i, n in enumerate(names)}
m, V, Tri = load_mesh(); tm = o3d.t.geometry.TriangleMesh(); tm.vertex.positions = o3d.core.Tensor(V.astype(np.float32)); tm.triangle.indices = o3d.core.Tensor(Tri.astype(np.int32))
scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(tm)
K = np.array([[884.5 / 2, 0, 359.5 / 2], [0, 872.0 / 2, 639.5 / 2], [0, 0, 1]])
for a in sys.argv[1:]:
    f, u, v = a.split(":"); i = idx[f]; u, v = float(u), float(v)
    d = Rf[i] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1]); d /= np.linalg.norm(d)
    r = scene.cast_rays(o3d.core.Tensor(np.concatenate([C[i], d])[None].astype(np.float32))); th = float(r["t_hit"].numpy()[0])
    print(a, "cam", C[i].round(2), "dir", d.round(2), "hit", th, (C[i] + th * d).round(2) if np.isfinite(th) else None)
