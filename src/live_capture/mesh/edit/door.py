"""Fit the plane of a door seen in one frame and build a solid panel across its opening (floor frame).
Usage: door.py frame x0 x1 y_bottom [height_m]: door edges at pixel columns x0, x1 and its foot at row y_bottom (360x640 image)."""
import sys, json, numpy as np, open3d as o3d
from common import *
f, x0, x1, yb = sys.argv[1], *map(float, sys.argv[2:5]); height = float(sys.argv[5]) if len(sys.argv) > 5 else 2.3
C, Rf, t, names = cameras(); i = names.index(f)
m, V, Tri = load_mesh(); tm = o3d.t.geometry.TriangleMesh(); tm.vertex.positions = o3d.core.Tensor(V.astype(np.float32)); tm.triangle.indices = o3d.core.Tensor(Tri.astype(np.int32))
scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(tm)
K = np.array([[884.5 / 2, 0, 359.5 / 2], [0, 872.0 / 2, 639.5 / 2], [0, 0, 1]])
def ray(u, v): d = Rf[i] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1]); return d / np.linalg.norm(d)
uu, vv = np.meshgrid(np.linspace(x0 + 12, x1 - 12, 25), np.linspace(20, yb - 20, 25)); D = np.array([ray(u, v) for u, v in zip(uu.ravel(), vv.ravel())])
r = scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(C[i], D.shape), D], 1).astype(np.float32))); th = r["t_hit"].numpy()
P = C[i] + th[np.isfinite(th), None] * D[np.isfinite(th)]
rng = np.random.default_rng(0); best = None
for _ in range(500):   # RANSAC for a vertical plane (doors are vertical): line in xy
    a, b = P[rng.choice(len(P), 2, replace=False)]; d = b[:2] - a[:2]
    if np.linalg.norm(d) < 0.2: continue
    nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d); inl = np.abs((P[:, :2] - a[:2]) @ nrm) < 0.04
    if best is None or inl.sum() > best[0]: best = (inl.sum(), nrm, a[:2] @ nrm, inl)
_, nrm, off, inl = best; Pin = P[inl]; nrm3 = np.array([*nrm, 0.0]); off = np.median(Pin[:, :2] @ nrm)
print(f"{len(P)} hits, {inl.sum()} on a vertical plane; normal {nrm.round(3)}, spread {np.std(Pin[:, :2] @ nrm):.3f} m")
def on_plane(u, v): d = ray(u, v); s = (off - C[i] @ nrm3) / (d @ nrm3); return C[i] + s * d
bl, br = on_plane(x0, yb), on_plane(x1, yb); foot = min(bl[2], br[2])
print("door width", round(float(np.linalg.norm(bl[:2] - br[:2])), 2), "m; foot z", round(float(foot), 2), "; corners", bl.round(2), br.round(2))
# path crossings: does the capture walk through this doorway?
seg = br[:2] - bl[:2]; L = np.linalg.norm(seg); s = ((C[:, :2] - bl[:2]) @ seg) / L ** 2; side = np.sign((C[:, :2] - bl[:2]) @ nrm)
inside = (s > -0.05) & (s < 1.05); cross = np.nonzero(inside[1:] & inside[:-1] & (side[1:] != side[:-1]) & (np.abs((C[:-1, :2] - bl[:2]) @ nrm) < 1.0))[0]
print("capture path crosses the doorway at minutes:", [round(t[k] / 60, 2) for k in cross])
quad = np.array([[*bl[:2], foot - 0.05], [*br[:2], foot - 0.05], [*br[:2], foot + height], [*bl[:2], foot + height]])
json.dump({"frame": f, "pixels": [x0, x1, yb], "height_m": height, "quad_floor_frame": quad.tolist(), "normal_xy": nrm.tolist(), "crossings_min": [float(t[k] / 60) for k in cross]},
          open(f"door_{f[:-4]}.json", "w"), indent=1); print("wrote", f"door_{f[:-4]}.json")
