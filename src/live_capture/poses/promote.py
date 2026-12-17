"""Install the refined model as this run's finished SfM stage."""
import json, shutil, time
from dataclasses import asdict
from pathlib import Path
import numpy as np, pycolmap
from spacegen.config import PipelineConfig
from spacegen.sfm.mapping import undistort
from spacegen.sfm import load_solution
run = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"); sfm = run / "sfm"
src = Path("/home/utkarsh/final_capture/refine/sparse_smooth"); target = sfm / "sparse" / "0"
assert not target.exists(); shutil.copytree(src, target)
t = time.time(); undistort(sfm, target, run / "frames/images")
m = pycolmap.Reconstruction(target); n = len(json.loads((run / "frames/frames.json").read_text())["frames"])
cam = next(iter(m.cameras.values()))
report = {"config": asdict(PipelineConfig().sfm), "frames": n,
          "pairs": {"note": "see sfm/features/pairs.json; 2180 weak retrieval pairs removed (sfm_gpu/dropped_weak_loops.json)"},
          "loop_check": None, "mappers_tried": ["global positioning, then motion/height-constrained refinement"], "models": [m.num_reg_images()],
          "largest_model": {"registered": m.num_reg_images(), "frames": n, "points": len(m.points3D), "mean_reprojection_px": round(m.compute_mean_reprojection_error(), 3),
                            "camera_model": cam.model.name, "params": [float(x) for x in cam.params]},
          "provenance": "poses from /home/utkarsh/final_capture/refine (ARCore relative motion and a level-floor prior used; positions are not image-only)",
          "timings": {"undistortion_s": time.time() - t}}
(sfm / "report.json").write_text(json.dumps(report, indent=1) + "\n")
s = load_solution(sfm, run / "frames")
C = np.array([c.center if hasattr(c, "center") else -c.world_to_camera[:3, :3].T @ c.world_to_camera[:3, 3] for c in s.cameras])
print("usable cameras", len(s.cameras), "of", n, "| points", len(s.points), "| extent", np.round(np.ptp(C, axis=0), 1), "| reproj", report["largest_model"]["mean_reprojection_px"])
