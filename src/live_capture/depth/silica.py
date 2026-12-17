"""SILICA glass masks and disparity for every 4th keyframe (the rest receive glass depth by reprojection)."""
import sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/home/utkarsh/utkarsh-r2-submission")
from src.depth.inference import Reflective, configure_torch
images = sorted(Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture/sfm/undistorted/images").glob("*.jpg"))[::4]
out = Path(__file__).resolve().parent / "silica"; out.mkdir(exist_ok=True)
configure_torch("cuda"); model = Reflective("/home/utkarsh/final_capture/weights_silica", "cuda"); t = time.time()
for n, path in enumerate(images):
    target = out / f"{path.stem}.npz"
    if target.exists(): continue
    rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(path)), (432, 768), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    disparity, mask = model(rgb)
    np.savez(target, disparity=cv2.resize(disparity, (267, 477)).astype(np.float16), mask=cv2.resize(mask.astype(np.uint8), (267, 477), interpolation=cv2.INTER_NEAREST).astype(bool))
    if n % 50 == 0: print(f"silica {n}/{len(images)} {time.time()-t:.0f}s", flush=True)
print("SILICA_DONE", len(images), f"{time.time()-t:.0f}s", flush=True)
