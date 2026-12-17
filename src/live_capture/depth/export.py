import pickle, numpy as np
from pathlib import Path
from spacegen.sfm import load_solution
run = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture")
s = load_solution(run / "sfm", run / "frames")
pickle.dump({"paths": [str(p) for p in s.image_paths], "cameras": [(np.asarray(c.intrinsics), np.asarray(c.camera_to_world), c.width, c.height) for c in s.cameras],
             "points": np.asarray(s.points), "point_views": [np.asarray(v) for v in s.point_views]}, open("/home/utkarsh/final_capture/fusion/solution.pkl", "wb"))
print("EXPORTED", len(s.cameras))
