"""Top-down map of a region: mesh points coloured by height, camera path coloured by time, POIs. Usage: topdown.py x0 x1 y0 y1 zlo zhi out.png"""
import sys, cv2, numpy as np
from common import *
x0, x1, y0, y1, zlo, zhi = map(float, sys.argv[1:7]); out = sys.argv[7]; ppm = 60
m, V, Tri = load_mesh(); C, Rf, t, names = cameras()
W, H = int((x1 - x0) * ppm), int((y1 - y0) * ppm); img = np.full((H, W, 3), 255, np.uint8)
def px(p): return int((p[0] - x0) * ppm), int((y1 - p[1]) * ppm)
sel = (V[:, 0] > x0) & (V[:, 0] < x1) & (V[:, 1] > y0) & (V[:, 1] < y1) & (V[:, 2] > zlo) & (V[:, 2] < zhi)
P = V[sel]; order = np.argsort(P[:, 2]); P = P[order]
col = cv2.applyColorMap(np.clip((P[:, 2] - zlo) / (zhi - zlo) * 255, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]
u = ((P[:, 0] - x0) * ppm).astype(int); v = ((y1 - P[:, 1]) * ppm).astype(int); img[np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)] = col
for i in range(0, len(C), 3):
    if x0 < C[i, 0] < x1 and y0 < C[i, 1] < y1: cv2.circle(img, px(C[i]), 2, (0, 0, 0), -1)
for i in range(0, len(C), 150):
    if x0 < C[i, 0] < x1 and y0 < C[i, 1] < y1: cv2.putText(img, f"{t[i]/60:.1f}", px(C[i]), 0, 0.4, (80, 0, 80), 1)
for p in pois:
    c = p["centre_m"]
    if x0 < c[0] < x1 and y0 < c[1] < y1:
        cv2.drawMarker(img, px(c), (0, 0, 255), cv2.MARKER_STAR, 14, 2); cv2.putText(img, f"{p['id'][-2:]} {p['category']}", px(c), 0, 0.45, (0, 0, 200), 1)
for g in np.arange(np.ceil(x0), x1): cv2.line(img, px((g, y0)), px((g, y1)), (220, 220, 220), 1); cv2.putText(img, f"{g:.0f}", px((g, y1 - .3)), 0, .35, (100, 100, 100), 1)
for g in np.arange(np.ceil(y0), y1): cv2.line(img, px((x0, g)), px((x1, g)), (220, 220, 220), 1); cv2.putText(img, f"{g:.0f}", px((x0 + .05, g)), 0, .35, (100, 100, 100), 1)
cv2.imwrite(out, img); print(out, img.shape, sel.sum())
