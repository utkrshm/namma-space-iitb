"""Height terms for the refinement -> height.bin: level rows (camera, weight) and vertical rows (i, k, dy, weight)."""
import json, numpy as np
R = "/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"
fr = json.load(open(R + "/frames/frames.json"))["frames"]; t = np.array([f["timestamp_s"] for f in fr]); n = len(t)
F = np.array(json.load(open("/home/utkarsh/final_capture/raw/PT_20261216_103001/track.json"))["frames"], float); y = F[[f["index"] for f in fr], 2]
mm = lambda s: int(s.split(":")[0]) * 60 + int(s.split(":")[1])
between = lambda a, b: (t >= mm(a)) & (t < mm(b))
stairs = between("17:35", "18:40") | between("20:05", "21:25")
flat = between("11:10", "24:15") & ~stairs
up = np.load("audit.npz")["up"]; cams = np.fromfile("start.bin", count=6 * n).reshape(n, 6)
h = cams[:, :3] @ up; h0 = np.median(h[flat])
level = np.array([[i, h0, 40.0] for i in np.where(flat)[0]])
vert = []
for stride, w in ((1, 100.0), (4, 40.0)):
    for i in range(n - stride):
        k = i + stride; dy = y[k] - y[i]
        if flat[i] and flat[k]: continue
        if abs(dy) < .12 * stride ** .5 and t[k] - t[i] < 1.5 * stride and t[i] > 115.7: vert.append((i, k, dy, w))
with open("height.bin", "wb") as f:
    np.array([len(level), len(vert)], np.int64).tofile(f); level.astype(float).tofile(f); np.array(vert, float).tofile(f)
print("level frames", len(level), "floor height", round(float(h0), 3), "vertical rows", len(vert), "up", np.round(up, 3))
