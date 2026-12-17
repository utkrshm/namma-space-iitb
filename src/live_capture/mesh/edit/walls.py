"""Top-down map of wall triangles only (near-vertical normals), coloured by height above the local floor. Usage: walls.py x0 x1 y0 y1 out.png"""
import sys, cv2, numpy as np
from scipy.spatial import cKDTree
from common import *
x0, x1, y0, y1 = map(float, sys.argv[1:5]); out = sys.argv[5]; ppm = int(__import__("os").environ.get("PPM", 70))
m, V, Tri = load_mesh(); C, Rf, t, names = cameras()
P = V[Tri].mean(1); n = np.cross(V[Tri[:, 1]] - V[Tri[:, 0]], V[Tri[:, 2]] - V[Tri[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
floor = C[cKDTree(C[:, :2]).query(P[:, :2])[1], 2] - 1.2   # local floor = nearest camera - eye height
h = P[:, 2] - floor
sel = (np.abs(n[:, 2]) < 0.35) & (h > float(__import__("os").environ.get("HLO", 0.4))) & (h < float(__import__("os").environ.get("HHI", 2.2))) & (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)
W, H = int((x1 - x0) * ppm), int((y1 - y0) * ppm); img = np.full((H, W, 3), 255, np.uint8)
def px(p): return int((p[0] - x0) * ppm), int((y1 - p[1]) * ppm)
Q = P[sel]; u = ((Q[:, 0] - x0) * ppm).astype(int); v = ((y1 - Q[:, 1]) * ppm).astype(int)
cnt = np.zeros((H, W)); np.add.at(cnt, (np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)), 1)
img[cnt > 0] = (120, 120, 120); img[cnt > 3] = (40, 40, 40)
for i in range(0, len(C), 3):
    if x0 < C[i, 0] < x1 and y0 < C[i, 1] < y1: cv2.circle(img, px(C[i]), 2, (255, 140, 0), -1)
for i in range(0, len(C), int(__import__("os").environ.get("LBL", 120))):
    if x0 < C[i, 0] < x1 and y0 < C[i, 1] < y1: cv2.putText(img, f"{t[i]/60:.1f}", px(C[i]), 0, 0.4, (160, 0, 160), 1)
for p in pois:
    c = p["centre_m"]
    if x0 < c[0] < x1 and y0 < c[1] < y1: cv2.drawMarker(img, px(c), (0, 0, 255), cv2.MARKER_STAR, 14, 2); cv2.putText(img, f"{p['id'][-2:]} {p['category']}", px(c), 0, 0.45, (0, 0, 220), 1)
for g in np.arange(np.ceil(x0), x1): cv2.line(img, px((g, y0)), px((g, y1)), (200, 230, 200), 1); cv2.putText(img, f"{g:.0f}", px((g, y1 - .3)), 0, .4, (0, 120, 0), 1)
for g in np.arange(np.ceil(y0), y1): cv2.line(img, px((x0, g)), px((x1, g)), (200, 230, 200), 1); cv2.putText(img, f"{g:.0f}", px((x0 + .05, g)), 0, .4, (0, 120, 0), 1)
cv2.imwrite(out, img); print(out, img.shape, sel.sum())
