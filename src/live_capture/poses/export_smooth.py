import json, numpy as np, pycolmap
from scipy.spatial.transform import Rotation as Rot
R = "/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"
fr = json.load(open(R + "/frames/frames.json"))["frames"]; n = len(fr)
d = np.load("audit.npz"); x = np.fromfile("smooth_fit.bin"); cams = x[:6 * n].reshape(n, 6); xyz = x[6 * n:].reshape(-1, 3); ids = d["ids"]; assert len(ids) == len(xyz)
r = pycolmap.Reconstruction(R + "/sfm_gpu/sparse_gp3/0"); ims = sorted(r.images.values(), key=lambda i: i.name); assert [i.name for i in ims] == [f["name"] for f in fr]
for im, c in zip(ims, cams):
    W = Rot.from_rotvec(c[3:]).as_matrix(); im.frame.rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(W), -W @ c[:3])
for k in set(r.points3D.keys()) - set(ids): r.delete_point3D(k)
for k, p in zip(ids, xyz): r.point3D(k).xyz = p
om = pycolmap.ObservationManager(r); om.filter_observations_with_negative_depth(); om.filter_all_points3D(5, 1); om.filter_points3D_with_short_tracks(3); r.update_point_3d_errors()
import os; os.makedirs("sparse_smooth", exist_ok=True); r.write("sparse_smooth")
print("points", len(r.points3D), "reproj", round(r.compute_mean_reprojection_error(), 2))
