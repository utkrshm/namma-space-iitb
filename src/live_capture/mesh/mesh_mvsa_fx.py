"""TSDF mesh from fused depth (refined poses), decimated to 2M triangles, plus a double-floor map."""
import json, time, sys
from pathlib import Path
import cv2, numpy as np, open3d as o3d, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import cKDTree
from spacegen.sfm import load_solution
run = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"); import os; here = Path(os.environ["MESH_OUT"]); here.mkdir(parents=True, exist_ok=True)
s = load_solution(run / "sfm", run / "frames")
import sys as _s; _s.path.insert(0, "/home/utkarsh/final_capture/floorfix"); import override; s = override.apply(s); t0 = time.time()
volume = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=0.04, sdf_trunc=0.16, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
for n, (cam, path) in enumerate(zip(s.cameras, s.image_paths)):
    f = np.load(f"/home/utkarsh/final_capture/fusion/depth_mvsa/{path.stem}.npz"); d = np.where(f["confidence"] >= 0.3, f["depth"], 0).astype(np.float32); d[~np.isfinite(d)] = 0
    h, w = d.shape; small = cam.resized(w, h); K = small.intrinsics
    color = cv2.cvtColor(cv2.resize(cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(color)), o3d.geometry.Image(np.ascontiguousarray(d)), depth_scale=1.0, depth_trunc=float(os.environ.get("TRUNC", "6.0")), convert_rgb_to_intensity=False)
    volume.integrate(rgbd, o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2]), small.world_to_camera)
    if n % 500 == 0: print(f"integrated {n}/{len(s.cameras)} {time.time()-t0:.0f}s", flush=True)
mesh = volume.extract_triangle_mesh(); print("raw triangles", len(mesh.triangles), flush=True)
labels, counts, _ = mesh.cluster_connected_triangles(); labels, counts = np.asarray(labels), np.asarray(counts)
mesh.remove_triangles_by_mask(counts[labels] < 500); mesh.remove_unreferenced_vertices()
if len(mesh.triangles) > 2_000_000: mesh = mesh.simplify_quadric_decimation(2_000_000)
mesh.compute_vertex_normals(); o3d.io.write_triangle_mesh(str(here / "mesh_2m.ply"), mesh)
print("MESH_SAVED triangles", len(mesh.triangles), f"{time.time()-t0:.0f}s", flush=True)

# double floors: two upward-facing surfaces at different heights in the same 25 cm cell, below the camera
F = np.array(json.load(open("/home/utkarsh/final_capture/raw/PT_20261216_103001/track.json"))["frames"], float)
upcam = (Rot.from_quat(F[[f["index"] for f in s.frames], 4:8]).as_matrix() @ np.diag([1, -1, -1]))[:, 1, :]
up = np.median(np.array([c.camera_to_world[:3, :3] @ u for c, u in zip(s.cameras, upcam)]), 0); up /= np.linalg.norm(up)
e1 = np.cross(up, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); B = np.stack([e1, np.cross(up, e1), up])
C = np.array([c.camera_to_world[:3, 3] for c in s.cameras]) @ B.T; times = np.array([f["timestamp_s"] for f in s.frames]) / 60
V = np.asarray(mesh.vertices) @ B.T; T = np.asarray(mesh.triangles); tri = V[T]
normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); area = np.linalg.norm(normal, axis=1) / 2
flat = normal[:, 2] / np.maximum(2 * area, 1e-12) > 0.9; centre = tri.mean(1)[flat]; area = area[flat]
tree = cKDTree(C[:, :2]); dist, near = tree.query(centre[:, :2]); drop = C[near, 2] - centre[:, 2]
floor = (dist < 2.5) & (drop > 0.8) & (drop < 2.3); centre, area = centre[floor], area[floor]
cell = 0.25; key = np.floor(centre[:, :2] / cell).astype(int); order = np.lexsort((centre[:, 2], key[:, 1], key[:, 0]))
key, z, area = key[order], centre[order, 2], area[order]
starts = np.r_[0, np.flatnonzero(np.any(np.diff(key, axis=0) != 0, axis=1)) + 1, len(key)]
xy, sep = [], []
for a, b in zip(starts, starts[1:]):
    cuts = np.r_[0, np.flatnonzero(np.diff(z[a:b]) > 0.06) + 1, b - a]
    layers = [(np.average(z[a + i:a + j], weights=area[a + i:a + j] + 1e-12), area[a + i:a + j].sum()) for i, j in zip(cuts, cuts[1:])]
    layers = [l for l in layers if l[1] > 0.25 * cell * cell]
    if not layers: continue
    zs = [l[0] for l in layers]; xy.append((key[a] + 0.5) * cell); sep.append(max(zs) - min(zs) if len(zs) > 1 else 0.0)
xy, sep = np.array(xy), np.array(sep); double = (sep > 0.08) & (sep < 0.8)
print(f"DOUBLE_FLOOR cells {len(sep)} double {int(double.sum())} ({100*double.mean():.1f}%) median separation {np.median(sep[double]) if double.any() else 0:.2f} m", flush=True)
_, near = tree.query(xy[double]) if double.any() else (None, np.zeros(0, int))
hist = np.histogram(times[near], bins=np.arange(0, 28, 2))[0]; print("double cells by capture minute (nearest camera):", {f"{2*i}-{2*i+2}": int(v) for i, v in enumerate(hist) if v})
fig, ax = plt.subplots(figsize=(14, 11)); ax.scatter(xy[:, 0], xy[:, 1], c="lightgray", s=14, marker="s", label="single floor")
sc = ax.scatter(xy[double, 0], xy[double, 1], c=sep[double], s=14, marker="s", cmap="autumn_r", vmin=0.08, vmax=0.5)
ax.plot(C[:, 0], C[:, 1], lw=.3, c="k", alpha=.4); ax.set_aspect("equal")
for m in range(0, 27, 2):
    k = np.abs(times - m).argmin(); ax.annotate(f"{m}m", C[k, :2], fontsize=8, color="blue")
plt.colorbar(sc, label="gap between the two floor layers (m)"); ax.set_title(f"Double floor map: {100*double.mean():.1f}% of floor cells have two layers (metres, top-down)"); ax.legend()
fig.savefig(here / "double_floor.png", dpi=110, bbox_inches="tight")
