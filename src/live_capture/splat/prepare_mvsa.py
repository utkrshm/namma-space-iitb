"""depth_mvsa/: keyframe depth priors from the MVSA fusion; in-between frames keep their DA2 depth."""
import os, shutil
from pathlib import Path
import cv2, numpy as np
here = Path(__file__).resolve().parent; fused = here.parent / "fusion/depth_mvsa"
out = here / "depth_mvsa"; shutil.copytree(here / "depth", out, copy_function=os.link, dirs_exist_ok=True)
index = {p.name: f["index"] for p in [Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture/frames/frames.json")] for f in __import__("json").loads(p.read_text())["frames"] for p in [Path(f["name"])]}
n = 0
for path in fused.glob("*.npz"):
    i = index[path.stem + ".jpg"]
    with np.load(path) as d: depth, confidence = d["depth"], np.where(d["confidence"] >= 0.3, d["confidence"], 0)
    size = (depth.shape[1] // 2, depth.shape[0] // 2)
    tmp = out / f"{i:05d}.tmp.npz"
    np.savez_compressed(tmp, depth=cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST).astype(np.float16), confidence=cv2.resize(confidence, size, interpolation=cv2.INTER_NEAREST).astype(np.float16))
    tmp.replace(out / f"{i:05d}.npz"); n += 1
print("PREPARE_MVSA_DONE", n)
