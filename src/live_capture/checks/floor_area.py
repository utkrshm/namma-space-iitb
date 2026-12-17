"""Floor footprint of a viewer scene: 10 cm cells under upward-facing mesh triangles (floors, steps, seat rows),
within 5 m of the capture path, small holes closed. Usage: floor_area.py <scene dir> [polygon json for a sub-area]"""
import sys, json, numpy as np, open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree
d = sys.argv[1]; nav = json.load(open(f"{d}/nav_bundle.json")); path = np.array(nav["camera_path_xy_m"])
m = o3d.io.read_triangle_mesh(f"{d}/mesh_web.glb"); V = np.asarray(m.vertices); T = np.asarray(m.triangles)
n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; P = V[T].mean(1)
up = n[:, 2] > 0.85; cell = 0.1
lo = P[:, :2].min(0); ij = ((P[up, :2] - lo) / cell).astype(int); grid = np.zeros(ij.max(0) + 1, bool); grid[ij[:, 0], ij[:, 1]] = True
xs, ys = np.meshgrid(np.arange(grid.shape[0]), np.arange(grid.shape[1]), indexing="ij"); centres = np.stack([xs, ys], -1).reshape(-1, 2) * cell + lo + cell / 2
near = (cKDTree(path).query(centres)[0] < 5.0).reshape(grid.shape)
fp = ndimage.binary_fill_holes(ndimage.binary_closing(grid & near, iterations=3)) & near
area = fp.sum() * cell ** 2; walk = np.frombuffer(__import__("base64").b64decode(nav["grid"]["clear_b64"]), np.uint8); walk_area = (walk > 0).sum() * nav["grid"]["cell"] ** 2
L = np.linalg.norm(np.diff(path, axis=0), axis=1).sum() * 2  # path is every second camera; length is not affected
print(f"{d.split('/')[-1]}: floor footprint {area:.0f} m2 (bounding box {np.ptp(centres[fp.ravel()], 0).round(1)} m); walkable band along the path {walk_area:.0f} m2; path length about {L/2:.0f} m")
if len(sys.argv) > 2:
    from matplotlib.path import Path as Poly
    poly = Poly(json.loads(sys.argv[2])); inside = poly.contains_points(centres).reshape(grid.shape)
    print(f"  inside the given polygon: {(fp & inside).sum() * cell**2:.0f} m2; outside: {(fp & ~inside).sum() * cell**2:.0f} m2")
