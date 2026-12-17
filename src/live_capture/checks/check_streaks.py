import sys, numpy as np, torch, cv2
sys.path.insert(0, "/home/utkarsh/final_capture/inspect"); from measure import *
sys.path.insert(0, "/home/utkarsh/final_capture/mesh/edit"); from common import to_floor
from matplotlib.path import Path as Poly
R, L, OP = map(float, sys.argv[1:4])
frames, K = setup(S / "refine/poses_refined.json"); held = [f for i, f in enumerate(frames) if i % 100 == 50]
M = load_model(S / "training_refine/checkpoint.pt"); sc = M["scales"].log().sort(1, descending=True).values
ratio = (sc[:, 0] - sc[:, 1]).exp(); length = sc[:, 0].exp()
inside = torch.from_numpy(Poly([(-1.3, 9.4), (6.4, 0.9), (0.6, -5.1), (-7.1, 4.9)]).contains_points(to_floor(M["means"].cpu().numpy())[:, :2])).cuda()
drop = inside & (M["op"].reshape(-1) > OP) & (ratio > R) & (length > L); print("drop", int(drop.sum()))
M2 = {k: v[~drop] for k, v in M.items()}
C = np.array([np.array(f["camera_to_world"])[:3, 3] for f in held]); ins = Poly([(-1.3, 9.4), (6.4, 0.9), (0.6, -5.1), (-7.1, 4.9)]).contains_points(to_floor(C)[:, :2])
a, b, rows = [], [], []
with torch.no_grad():
    for f, i in zip(held, ins):
        if not i: continue
        p = photo(f); r1 = draw(M, w2c_of(f), K); r2 = draw(M2, w2c_of(f), K); a.append(psnr_colour_fit(r1, p)); b.append(psnr_colour_fit(r2, p))
        if len(rows) < 4 and len(a) % 6 == 1: rows.append(np.hstack([cv2.resize(u8(x), (270, 480)) for x in (p, r1, r2)]))
print(f"{len(a)} auditorium held-out frames, colour-fit PSNR: before {np.mean(a):.2f}, after {np.mean(b):.2f}")
cv2.imwrite("/home/utkarsh/final_capture/deploy/streaks_before_after.jpg", np.vstack(rows))
