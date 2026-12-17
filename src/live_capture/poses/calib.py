"""Focal check: incremental SfM on the first 250 auditorium keyframes of the existing database."""
import json, sys, time
from pathlib import Path
import pycolmap
R = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture")
out = R / "sfm_gpu/calib"; out.mkdir(exist_ok=True)
names = [f["name"] for f in json.loads((R / "frames/frames.json").read_text())["frames"]][:250]
o = pycolmap.IncrementalPipelineOptions(image_names=names, num_threads=24, random_seed=0, max_num_models=1, multiple_models=False)
o.ba_global_function_tolerance = 1e-6; o.ba_global_frames_ratio = 1.3; o.ba_global_points_ratio = 1.3; o.ba_use_gpu = True; o.ba_gpu_index = "0"
t = time.time()
models = pycolmap.incremental_mapping(R / "sfm_gpu/database.db", R / "frames/images", out, o)
for k, m in models.items():
    c = next(iter(m.cameras.values()))
    print("CALIB_DONE", m.num_reg_images(), "images", [round(float(x), 5) for x in c.params], "reproj", round(m.compute_mean_reprojection_error(), 3), f"{time.time()-t:.0f}s", flush=True)
