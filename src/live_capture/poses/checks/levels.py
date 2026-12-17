"""Heights with up = phone gravity, scale from ARCore first 2 min. levels.py name=model_dir ..."""
import json, sys, numpy as np, pycolmap
from scipy.spatial.transform import Rotation as Rot
R = "/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"
fr = json.load(open(R + "/frames/frames.json"))["frames"]; t = np.array([f["timestamp_s"] for f in fr]); m = t / 60
F = np.array(json.load(open("/home/utkarsh/final_capture/raw/PT_20261216_103001/track.json"))["frames"], float); a = F[[f["index"] for f in fr]]
upcam = (Rot.from_quat(a[:, 4:8]).as_matrix() @ np.diag([1, -1, -1]))[:, 1, :]; good = (a[:, 8] == 1) & (t < 115.7)
for arg in sys.argv[1:]:
    name, d = arg.split("=", 1); rec = pycolmap.Reconstruction(d if d.startswith("/") else R + "/" + d); im = {i.name: i for i in rec.images.values()}
    C = np.array([im[f["name"]].projection_center() for f in fr]); W = np.array([im[f["name"]].cam_from_world().rotation.matrix().T for f in fr])
    u = np.median((W @ upcam[:, :, None])[:, :, 0], 0); u /= np.linalg.norm(u)
    s = np.linalg.norm(a[good, 1:4] - a[good, 1:4].mean(0)) / np.linalg.norm(C[good] - C[good].mean(0)); h = s * (C - C[good].mean(0)) @ u
    md = lambda x, y: float(np.median(h[(m >= x) & (m < y)]))
    floor = float(np.median(h[((m >= 11.2) & (m < 17.5)) | ((m >= 18.7) & (m < 20.0)) | ((m >= 21.5) & (m < 24.2))]))
    top = md(6.7, 7.3); landing = md(20.45, 21.1); l1 = md(17.9, 18.45)
    print(f"{name}: floor {floor:+.2f} | aisle top {top-floor:+.2f} | landing@18 {l1-floor:+.2f} | landing@21 {landing-floor:+.2f} | top vs landing@21 differ {abs(top-landing):.2f} m")
