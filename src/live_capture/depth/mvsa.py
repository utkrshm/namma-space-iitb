"""MVSAnywhere posed multi-view depth for every keyframe, resumable. Usage: mvsa.py [limit] [device]"""
import pickle, sys, time
from pathlib import Path
from types import SimpleNamespace
import cv2, numpy as np
R = Path("/home/utkarsh/utkarsh-r2-submission"); sys.path.insert(0, str(R))
from src.depth.geometry import choose_sources, model_camera
from src.depth.inference import MultiView, configure_torch, read_rgb
here = Path(__file__).resolve().parent; out = here / "mvsa"; out.mkdir(exist_ok=True)
limit = int(sys.argv[1]) if len(sys.argv) > 1 else None; device = sys.argv[2] if len(sys.argv) > 2 else "cuda"
data = pickle.load(open(here / "solution.pkl", "rb"))
cams = [SimpleNamespace(intrinsics=K, camera_to_world=T, width=w, height=h, centre=T[:3, 3]) for K, T, w, h in data["cameras"]]
paths = [Path(p) for p in data["paths"]]
plan = choose_sources(SimpleNamespace(cameras=cams, points=data["points"], point_views=data["point_views"]), 7, 1.0, 45.0)
configure_torch(device)
model = MultiView(R / "model-code/mvsanywhere", R / "weights/mvsanywhere", device); t = time.time()
done = 0
for i, path in enumerate(paths[:limit]):
    target = out / f"{path.stem}.npz"
    if target.exists(): continue
    c = cams[i]; shape = tuple(max(32, round(n * min(1.0, 640 / max(c.height, c.width)) / 32) * 32) for n in (c.height, c.width))
    depth = np.full(shape, np.nan, np.float32)
    if len(plan[i]) >= 2:
        idx = [i, *plan[i]]; mc = [model_camera(cams[j]) for j in idx]
        depth = model([read_rgb(paths[j]) for j in idx], [m[0] for m in mc], [m[1] for m in mc], shape, 1.0)
    tmp = target.with_suffix(".tmp.npz"); np.savez_compressed(tmp, depth=cv2.resize(depth, (267, 477), interpolation=cv2.INTER_NEAREST)); tmp.replace(target); done += 1
    if done % 100 == 1: print(f"mvsa {i}/{len(paths)} {time.time()-t:.0f}s valid {np.isfinite(depth).mean():.2f} median {np.nanmedian(depth):.2f}", flush=True)
print("MVSA_DONE", len(paths[:limit]), f"{time.time()-t:.0f}s", flush=True)
