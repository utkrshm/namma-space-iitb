"""Photo next to the mesh seen from the same camera (shaded by normal; magenta = no surface within 12 m).
Usage: render.py <mesh.ply> out.jpg frame_name [frame_name ...]"""
import sys, cv2, numpy as np, open3d as o3d
from common import *
mesh_path, out, frames = sys.argv[1], sys.argv[2], sys.argv[3:]
C, Rf, t, names = cameras(); idx = {n: i for i, n in enumerate(names)}
m, V, Tri = load_mesh(mesh_path)
tm = o3d.t.geometry.TriangleMesh(); tm.vertex.positions = o3d.core.Tensor(V.astype(np.float32)); tm.triangle.indices = o3d.core.Tensor(Tri.astype(np.int32))
scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(tm)
w, h = 360, 640; K = np.array([[884.5 / 2, 0, 359.5 / 2], [0, 872.0 / 2, 639.5 / 2], [0, 0, 1]])
fr = "/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture/frames/images/"
rows = []
for f in frames:
    i = idx[f]; u, v = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ Rf[i].T
    rays = np.concatenate([np.broadcast_to(C[i], d.shape), d], -1).reshape(-1, 6).astype(np.float32)
    r = scene.cast_rays(o3d.core.Tensor(rays)); th = r["t_hit"].numpy().reshape(h, w); n = r["primitive_normals"].numpy().reshape(h, w, 3)
    shade = (np.abs(n @ np.array([.3, .5, .8])) * 200 + 40).clip(0, 255).astype(np.uint8)
    img = cv2.applyColorMap(shade, cv2.COLORMAP_BONE); img[~np.isfinite(th) | (th > 12)] = (255, 0, 255)
    img[th < 0.4] = (0, 0, 255)  # surface closer than 40 cm: red
    ph = cv2.resize(cv2.imread(fr + f), (w, h)); both = np.hstack([ph, img, cv2.addWeighted(ph, .5, img, .5, 0)])
    cv2.putText(both, f"{f} t={t[i]/60:.2f} min pos={C[i,0]:.1f},{C[i,1]:.1f}", (5, 20), 0, .55, (0, 255, 255), 2); rows.append(both)
cv2.imwrite(out, np.vstack(rows)); print(out)
