"""Append a two-sided door panel (quad from door_*.json, floor frame) to a world-frame mesh. Usage: add_door.py in.ply door.json out.ply"""
import sys, json, numpy as np, open3d as o3d
from common import ROT, ORIGIN
m = o3d.io.read_triangle_mesh(sys.argv[1]); q = np.array(json.load(open(sys.argv[2]))["quad_floor_frame"]) @ ROT + ORIGIN
# 5 x 10 grid of small triangles, so the panel matches the mesh's triangle size for the viewer's collider
V0 = len(m.vertices); a, b, c, d = q; pts = [a + (b - a) * i / 5 + (d - a) * j / 10 for j in range(11) for i in range(6)]
tri = [];  idx = lambda i, j: V0 + j * 6 + i
for j in range(10):
    for i in range(5):
        t1, t2 = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1))
        tri += [t1, t2, t1[::-1], t2[::-1]]
m.vertices.extend(o3d.utility.Vector3dVector(np.array(pts)))
if m.has_vertex_colors(): m.vertex_colors.extend(o3d.utility.Vector3dVector(np.tile([0.6, 0.45, 0.3], (len(pts), 1))))
m.triangles.extend(o3d.utility.Vector3iVector(np.array(tri))); o3d.io.write_triangle_mesh(sys.argv[3], m); print("added", len(tri), "triangles; total", len(m.triangles))
