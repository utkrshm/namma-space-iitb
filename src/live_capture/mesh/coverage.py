import sys, numpy as np, open3d as o3d, cv2
from pathlib import Path
up = np.load("/home/utkarsh/final_capture/refine/audit.npz")["up"]; up /= np.linalg.norm(up)
e1 = np.cross(up, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); B = np.stack([e1, np.cross(up, e1), up])
occ = {}; imgs = []
for p in sys.argv[1:]:
    m = o3d.io.read_triangle_mesh(p); s = m.sample_points_uniformly(3_000_000); V = np.asarray(s.points) @ B.T
    n = np.asarray(m.vertex_normals) if m.has_vertex_normals() else None
    occ[p] = set(map(tuple, np.floor(V / 0.25).astype(int)))
    lo = np.array([-9, -16]); px = 12; W, H = 23 * px * 2, 27 * px * 2
    ij = ((V[:, :2] - lo) * px * 2).astype(int); ok = (ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)
    img = np.zeros((H, W), np.float32); np.maximum.at(img, (H - 1 - ij[ok, 1], ij[ok, 0]), V[ok, 2] - V[:, 2].min())
    img = cv2.applyColorMap((np.clip(img / np.percentile(img[img > 0], 99), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO); img[(img == cv2.applyColorMap(np.zeros((1, 1), np.uint8), cv2.COLORMAP_TURBO)[0, 0]).all(-1)] = 0
    cv2.putText(img, Path(p).parent.name, (10, 30), 0, 1, (255, 255, 255), 2); imgs.append(img)
a, b = [occ[p] for p in sys.argv[1:3]]
print(f"25 cm voxels with surface: 6 m {len(a)}, 3 m {len(b)}; in 6 m but not 3 m: {len(a - b)} ({100 * len(a - b) / len(a):.1f}%)")
cv2.imwrite("/home/utkarsh/final_capture/mesh/coverage.jpg", np.hstack(imgs))
