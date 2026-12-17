"""splat/poses_corrected.json: keyframes take the corrected poses; each in-between frame moves with its nearest keyframe."""
import json, sys, numpy as np, pycolmap
from pathlib import Path
run = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"); S = Path("/home/utkarsh/final_capture/splat")
idx = {f["name"]: f["index"] for f in json.loads((run / "frames/frames.json").read_text())["frames"]}
new = {}
for im in pycolmap.Reconstruction(sys.argv[1]).images.values():
    T = np.eye(4); T[:3, :4] = im.cam_from_world().matrix(); new[idx[im.name]] = np.linalg.inv(T)
poses = json.loads((S / "poses.json").read_text()); keyed = {f["index"]: np.asarray(f["camera_to_world"]) for f in poses["frames"] if f["index"] in new}
keys = np.array(sorted(keyed)); shift = []
for f in poses["frames"]:
    k = f["index"] if f["index"] in keyed else int(keys[np.abs(keys - f["index"]).argmin()])
    correction = new[k] @ np.linalg.inv(keyed[k]); c2w = correction @ np.asarray(f["camera_to_world"])
    shift.append(np.linalg.norm(c2w[:3, 3] - np.asarray(f["camera_to_world"])[:3, 3])); f["camera_to_world"] = c2w.tolist()
tmp = S / "poses_corrected.tmp"; tmp.write_text(json.dumps(poses)); 
print(f"frames {len(poses['frames'])}, camera moved median {np.median(shift)*100:.1f} cm, 95% {np.percentile(shift,95)*100:.1f} cm, max {max(shift)*100:.1f} cm")
if len(sys.argv) > 2 and sys.argv[2] == "install": tmp.replace(S / "poses_corrected.json"); print("installed for the next epoch start")
