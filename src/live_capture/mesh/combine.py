"""near (depth <= 3 m) mesh everywhere + far (<= 6 m) mesh triangles more than GAP from any near surface; <= 2M triangles."""
import sys, numpy as np, open3d as o3d
from scipy.spatial import cKDTree
near = o3d.io.read_triangle_mesh(sys.argv[1]); far = o3d.io.read_triangle_mesh(sys.argv[2]); gap = float(sys.argv[4])
tree = cKDTree(np.asarray(near.sample_points_uniformly(6_000_000).points))
V = np.asarray(far.vertices); T = np.asarray(far.triangles); d, _ = tree.query(V[T].mean(1), workers=16)
far.remove_triangles_by_mask(d < gap); far.remove_unreferenced_vertices()
labels, counts, _ = far.cluster_connected_triangles(); labels, counts = np.asarray(labels), np.asarray(counts)
far.remove_triangles_by_mask(counts[labels] < 200); far.remove_unreferenced_vertices()
print(f"near {len(near.triangles)}, far kept {len(far.triangles)} of {len(T)}", flush=True)
mesh = near + far
if len(mesh.triangles) > 2_000_000: mesh = mesh.simplify_quadric_decimation(2_000_000)
mesh.compute_vertex_normals(); o3d.io.write_triangle_mesh(sys.argv[3], mesh); print("COMBINED", len(mesh.triangles))
