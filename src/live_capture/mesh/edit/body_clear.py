"""Remove every triangle (any orientation) within BODY_M of a camera centre: the phone was there. Usage: body_clear.py in.ply out.ply"""
import sys, pickle, numpy as np, open3d as o3d
from pathlib import Path
from scipy.spatial import cKDTree
BODY_M = 0.30
data = pickle.load(open("/home/utkarsh/final_capture/fusion/solution.pkl", "rb")); C = np.array([c[1][:3, 3] for c in data["cameras"]])
m = o3d.io.read_triangle_mesh(sys.argv[1]); V = np.asarray(m.vertices); T = np.asarray(m.triangles)
d, _ = cKDTree(C).query(V[T].mean(1), distance_upper_bound=BODY_M); near = np.isfinite(d)
m.remove_triangles_by_mask(near); m.remove_unreferenced_vertices(); o3d.io.write_triangle_mesh(sys.argv[2], m)
print("removed", int(near.sum()), "triangles at camera positions; kept", len(m.triangles))
