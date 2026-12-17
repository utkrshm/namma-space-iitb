"""Top-down: kept wall triangles grey, removed ones red, camera path blue. Usage: removed_map.py removed.npy x0 x1 y0 y1 ppm out.png"""
import sys, cv2, numpy as np
from scipy.spatial import cKDTree
from common import *
rem = np.load(sys.argv[1]); x0, x1, y0, y1, ppm = map(float, sys.argv[2:7]); out = sys.argv[7]
m, V, Tri = load_mesh(); C, Rf, t, names = cameras()
P = V[Tri].mean(1); n = np.cross(V[Tri[:, 1]] - V[Tri[:, 0]], V[Tri[:, 2]] - V[Tri[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
h = P[:, 2] - (C[cKDTree(C[:, :2]).query(P[:, :2])[1], 2] - 1.2)
wall = (np.abs(n[:, 2]) < 0.6) & (h > 0.3) & (h < 2.3); gone = np.zeros(len(Tri), bool); gone[rem] = True
W, H = int((x1 - x0) * ppm), int((y1 - y0) * ppm); img = np.full((H, W, 3), 255, np.uint8)
def uv(Q): return np.clip(((y1 - Q[:, 1]) * ppm).astype(int), 0, H - 1), np.clip(((Q[:, 0] - x0) * ppm).astype(int), 0, W - 1)
img[uv(P[wall & ~gone])] = (90, 90, 90)
for i in range(0, len(C), 3): img[uv(C[i:i + 1])] = (255, 150, 0)
img[uv(P[wall & gone])] = (0, 0, 255)
for g in np.arange(np.ceil(x0), x1): cv2.putText(img, f"{g:.0f}", (int((g - x0) * ppm), 12), 0, .4, (0, 120, 0), 1)
for g in np.arange(np.ceil(y0), y1): cv2.putText(img, f"{g:.0f}", (2, int((y1 - g) * ppm)), 0, .4, (0, 120, 0), 1)
cv2.imwrite(out, img); print(out, int((wall & gone).sum()), "wall triangles removed in view of", int(wall.sum()))
