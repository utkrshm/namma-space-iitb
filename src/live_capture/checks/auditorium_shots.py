"""Before / after streak removal in the corridors: views (outside the auditorium) where most removed streaks are in frame,
rendered from the camera and from 0.6 m to the side looking 20 degrees across (where streaks show most)."""
import sys, numpy as np, torch, cv2
sys.path.insert(0, "/home/utkarsh/final_capture/inspect"); from measure import *
sys.path.insert(0, "/home/utkarsh/final_capture/mesh/edit"); from common import to_floor, ROT
from matplotlib.path import Path as Poly
poly = Poly([(-1.3, 9.4), (6.4, 0.9), (0.6, -5.1), (-7.1, 4.9)])
frames, K = setup(S / "refine/poses_refined.json"); M = load_model(S / "training_refine/checkpoint.pt")
sc = M["scales"].log().sort(1, descending=True).values; drop = (M["op"].reshape(-1) > 0.02) & ((sc[:, 0] - sc[:, 1]).exp() > 6) & (sc[:, 0].exp() > 0.2)
M2 = {k: v[~drop] for k, v in M.items()}; X = M["means"][drop]
C = np.array([np.array(f["camera_to_world"])[:3, 3] for f in frames]); out_aud = poly.contains_points(to_floor(C)[:, :2])
scores = []
for k in np.nonzero(out_aud)[0][::10]:
    w2c = w2c_of(frames[k]); p = (w2c[:3, :3] @ X.T + w2c[:3, 3:]).T; z = p[:, 2]; u = K[0, 0] * p[:, 0] / z + K[0, 2]; v = K[1, 1] * p[:, 1] / z + K[1, 2]
    scores.append((int(((z > 0.3) & (z < 6) & (u > 0) & (u < 720) & (v > 0) & (v < 1280)).sum()), k))
scores.sort(reverse=True); picked = []
for s, k in scores:
    if all(abs(k - j) > 150 for j in picked): picked.append(k)
    if len(picked) == 6: break
up = torch.tensor(ROT[2], dtype=torch.float32, device="cuda")
def side(w2c, metres, deg):
    c2w = torch.linalg.inv(w2c); right = c2w[:3, 0]; c2w[:3, 3] += right * metres
    a = np.radians(deg); Rz = torch.tensor(cv2.Rodrigues((up.cpu().numpy() * a).astype(np.float64))[0], dtype=torch.float32, device="cuda"); c2w[:3, :3] = Rz @ c2w[:3, :3]
    return torch.linalg.inv(c2w)
rows = []
with torch.no_grad():
    for k in picked:
        w = w2c_of(frames[k]); w_side = side(w, 0.6, -20)
        tiles = [cv2.resize(u8(photo(frames[k])), (360, 640))]
        for ww in (w, w_side):
            tiles += [cv2.resize(u8(draw(M, ww, K)), (360, 640)), cv2.resize(u8(draw(M2, ww, K)), (360, 640))]
        for t, lab in zip(tiles, ["photo", "before", "after", "before, 0.6 m aside", "after, 0.6 m aside"]): cv2.putText(t, lab, (8, 28), 0, 0.8, (0, 255, 255), 2)
        rows.append(np.hstack(tiles)); print("frame", frames[k]["index"], "minute", round(frames[k]["index"] / 1800, 1))
for i, r in enumerate(rows): cv2.imwrite(f"/home/utkarsh/final_capture/deploy/auditorium_streaks_{i + 1}.jpg", r, [cv2.IMWRITE_JPEG_QUALITY, 88])
