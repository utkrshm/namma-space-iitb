"""Centre vs edge: per-radius render error, render sharpness vs photo sharpness, and radial misalignment (DIS flow) on held-out frames."""
import sys, json, numpy as np, torch, cv2
sys.path.insert(0, "/home/utkarsh/final_capture/inspect"); from measure import *
frames, K = setup(S / "refine/poses_refined.json"); held = [f for i, f in enumerate(frames) if i % 100 == 50][::3]
M = load_model(sys.argv[1] if len(sys.argv) > 1 else S / "training_refine/checkpoint.pt")
H, W = 1280, 720; yy, xx = np.mgrid[0:H, 0:W]; cx, cy = 359.5, 639.5
r = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2) / np.sqrt(2); bins = np.digitize(r, [0.2, 0.4, 0.6, 0.8])
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
err = np.zeros(5); sr = np.zeros(5); sp = np.zeros(5); rad = np.zeros(5); mag = np.zeros(5); n = 0
def lap(g): return np.abs(cv2.Laplacian(g.astype(np.float32), cv2.CV_32F))
with torch.no_grad():
    for f in held:
        rend = u8(draw(M, w2c_of(f), K)); ph = u8(photo(f)); n += 1
        gr, gp = cv2.cvtColor(rend, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ph, cv2.COLOR_BGR2GRAY)
        e = np.abs(rend.astype(np.float32) - ph.astype(np.float32)).mean(2); lr, lp = lap(gr), lap(gp)
        fl = dis.calc(gr, gp, None); radial = (fl[..., 0] * (xx - cx) / cx + fl[..., 1] * (yy - cy) / cy) / (np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2) + 1e-6)
        for b in range(5):
            m = bins == b; err[b] += e[m].mean(); sr[b] += lr[m].mean(); sp[b] += lp[m].mean(); rad[b] += radial[m].mean(); mag[b] += np.linalg.norm(fl[m], axis=1).mean()
for b, name in enumerate(["centre 0-20%", "20-40%", "40-60%", "60-80%", "edge 80-100%"]):
    print(f"{name:14s} abs error {err[b]/n:5.1f} | sharpness render {sr[b]/n:5.1f} photo {sp[b]/n:5.1f} (render/photo {sr[b]/sp[b]:.2f}) | shift {mag[b]/n:4.1f} px, radial {rad[b]/n:+.2f} px")
print(n, "held-out frames")
