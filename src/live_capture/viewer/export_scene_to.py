"""Copy of export_scene.py that writes to another scene folder (id = folder name) and leaves the web viewer's index.json alone.
Usage: export_scene_to.py <checkpoint.pt> <mesh.ply> <label> <out dir> [title]"""
import base64, json, os, pickle, re, shutil, subprocess, sys
from pathlib import Path
import cv2, numpy as np, open3d as o3d, torch
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
R = Path("/home/utkarsh/utkarsh-r2-submission"); sys.path.insert(0, str(R))
from src.training.model import GaussianModel, save_ply
from src.bundle.export import write_sog
F = Path("/home/utkarsh/final_capture"); here = F / "viewer"; out = Path(sys.argv[4]).resolve(); out.mkdir(exist_ok=True)
assert out != (here / "final_capture").resolve(), "refusing to overwrite the current final_capture scene"
scene_id = out.name; tmp_ply = out / "full.ply"
ckpt, mesh_path, label = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
data = pickle.load(open(F / "fusion/solution.pkl", "rb"))
times = {f["name"]: f for f in json.loads(Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture/frames/frames.json").read_text())["frames"]}
names = [Path(p).name for p in data["paths"]]; c2w = np.array([c[1] for c in data["cameras"]]); C = c2w[:, :3, 3]
track = np.array(json.load(open(F / "raw/PT_20261216_103001/track.json"))["frames"], float)
upcam = (Rot.from_quat(track[[times[n]["index"] for n in names], 4:8]).as_matrix() @ np.diag([1, -1, -1]))[:, 1, :]
up = np.median(np.einsum("nij,nj->ni", c2w[:, :3, :3], upcam), 0); up /= np.linalg.norm(up)
e1 = np.cross(up, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); rot = np.stack([e1, np.cross(up, e1), up])
eye = 1.2; scale = 1 / 1.5
origin = rot.T @ np.array([0, 0, np.percentile(C @ up, 8) - eye])
to_floor = np.eye(4); to_floor[:3, :3] = rot; to_floor[:3, 3] = -rot @ origin
view_floor = np.array([[scale, 0, 0, 0], [0, 0, scale, 0], [0, -scale, 0, 0], [0, 0, 0, 1.0]])
view_world = view_floor @ to_floor
Cf = C @ rot.T + to_floor[:3, 3]
to_view = lambda p: p @ view_world[:3, :3].T + view_world[:3, 3]

# splat
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
model = GaussianModel({k: v for k, v in ck["params"].items()}, 3); del ck
save_ply(tmp_ply, model); del model
# full scale: every trained Gaussian goes to the viewer (no opacity pruning)
from plyfile import PlyData
count = len(PlyData.read(str(tmp_ply), mmap=True)["vertex"]); size_ply = (tmp_ply).stat().st_size
write_sog(tmp_ply, out / "scene.sog", {"sog_device": os.environ.get("SOG_DEVICE", "cpu"), "sog_max_sh": 3}); (tmp_ply).unlink()
print("splat", count, flush=True)

# mesh in floor frame
mesh = o3d.io.read_triangle_mesh(str(mesh_path)); mesh.transform(to_floor); mesh.compute_vertex_normals()
o3d.io.write_triangle_mesh(str(out / "mesh_web.glb"), mesh); faces = len(mesh.triangles)
subprocess.run([sys.executable, str(here / "repack_glb.py"), str(out / "mesh_web.glb"), str(out / "mesh_web.glb")], check=True)  # viewer sight lines need a BIN chunk

# video, poses, poster
video = out / "capture.mp4"
if not video.exists(): os.link(F / "raw/PT_20261216_103001/video.mp4", video)
K, _, width, height = data["cameras"][0]; fov = float(np.degrees(2 * np.arctan(height / 2 / K[1, 1])))
poses = []
for i, n in enumerate(names):
    q = Rot.from_matrix(view_floor[:3, :3] / scale @ rot @ c2w[i, :3, :3] @ np.diag([1, -1, -1])).as_quat()
    poses.append({"t": times[n]["timestamp_s"], "name": n, "p": to_view(C[i]).tolist(), "q": q.tolist(), "fov": fov, "aspect": width / height, "split": "val" if i % 100 == 50 else "train"})
(out / "poses.json").write_text(json.dumps({"convention": "three.js camera (y up, looking down -z)", "frames": poses}))
cv2.imwrite(str(out / "poster.jpg"), cv2.resize(cv2.imread(data["paths"][len(names) // 2]), (270, 480)))

# walk grid around the capture path, local floor = nearest camera - eye height
cell = 0.1; lo = Cf[:, :2].min(0) - 2; hi = Cf[:, :2].max(0) + 2; nx, ny = np.ceil((hi - lo) / cell).astype(int)
xs, ys = np.meshgrid(lo[0] + (np.arange(nx) + .5) * cell, lo[1] + (np.arange(ny) + .5) * cell)
dist, near = cKDTree(Cf[:, :2]).query(np.stack([xs.ravel(), ys.ravel()], 1)); walk = (dist < 0.6).reshape(ny, nx)
clear = np.clip(np.round(distance_transform_edt(walk)), 0, 255).astype(np.uint8)
floor_cm = np.round((Cf[near, 2] - eye) * 100).astype("<i2")
b64 = lambda a: base64.b64encode(a.tobytes()).decode()
nav = {"schema": "spacegen.nav_bundle", "version": 1, "run": scene_id, "units": {"floor": "metres", "viewer": "camera heights"},
       "grid": {"origin_xy": lo.tolist(), "cell": cell, "ny": int(ny), "nx": int(nx), "params": {"snap_limit": 1.0, "clearance_weight": 1.0, "clearance_preferred": 0.4}, "encoding": "base64", "clear_b64": b64(clear),
                "floor": {"units": "centimetres of floor-frame z (metres x 100)", "encoding": "int16-le-base64", "smoothing_m": 1.5, "b64": b64(floor_cm)}},
       "transforms": {"world_to_floor": {"rotation": rot.tolist(), "origin": origin.tolist(), "metres_per_unit": 1.0, "formula": "floor = (world - origin) @ rotation.T * metres_per_unit"},
                      "viewer_from_world": view_world.ravel().tolist(), "viewer_from_floor": view_floor.ravel().tolist(), "eye_height_m": eye},
       "start_xy_m": Cf[0, :2].tolist(), "camera_path_xy_m": Cf[::2, :2].tolist(), "pois": [], "rooms": [], "doorways": [], "mesh": {"url": "mesh_web.glb", "frame": "floor metres z up"},
       "search": {"docs": []}, "provenance": {"geometry": "TSDF mesh of fused depth", "floor": "camera height - 1.2 m", "navigation": "0.6 m around the capture path", "room_names": "none"}}
pois, docs = [], []
src = here / "pois_world.json"
if src.exists():
    cam_tree = cKDTree(Cf[:, :2])
    for n, p in enumerate(json.loads(src.read_text())["pois"], 1):
        centre = (to_floor @ [*p["position"], 1.0])[:3]; _, k = cam_tree.query(centre[:2]); stand = Cf[k, :2]
        poi = {"id": f"poi-{n:05d}", "label": p["label"], "category": p["category"], "text": p["text"], "kind": "object", "position": p["position"], "centre_m": centre.tolist(),
               "confidence": p["confidence"], "aliases": [], "hints": [], "room": None, "box": {"centre_m": centre.tolist(), "size_m": p["size_m"], "yaw_rad": 0.0},
               "standing_point": {"xy_m": stand.tolist()}, "view": {"position_m": [*stand.tolist(), eye], "look_at_m": centre.tolist()}, "thumbnail": p["thumbnail"],
               "route_from_start": None, "evidence": p["evidence"]}
        pois.append(poi)
        words = lambda t: [w for w in re.split(r"[^a-z0-9]+", (t or "").lower()) if w]
        docs.append({"id": poi["id"], "type": "poi", "label": p["label"], "tokens": {"label": words(p["label"]), "alias": [], "category": words(p["category"]), "hint": words(p["text"]), "room": []},
                     "xy": centre[:2].tolist(), "room": None, "confidence": p["confidence"]})
nav["pois"] = pois; nav["search"] = {"docs": docs}
(out / "nav_bundle.json").write_text(json.dumps(nav))
(out / "pois.json").write_text(json.dumps({"version": 1, "frame": "floor metres z up", "pois": pois}))
print("pois", len(pois), flush=True)

# minimap and walkable (image right = +x, down = +z, viewer space)
V = to_view(C); x0, x1 = V[:, 0].min() - 2, V[:, 0].max() + 2; z0, z1 = V[:, 2].min() - 2, V[:, 2].max() + 2
ppu = 16; W, H = int((x1 - x0) * ppu), int((z1 - z0) * ppu)
pts = np.stack([(V[:, 0] - x0) * ppu, (V[:, 2] - z0) * ppu], 1).astype(np.int32)
plan = np.full((H, W, 3), 30, np.uint8); cv2.polylines(plan, [pts], False, (200, 200, 200), int(1.2 * scale * ppu)); cv2.imwrite(str(out / "minimap.png"), plan)
mask = np.zeros((H, W), np.uint8); cv2.polylines(mask, [pts], False, 255, int(3 * scale * ppu)); cv2.imwrite(str(out / "walkable.png"), mask)
span = {"width": W, "height": H, "x": [float(x0), float(x1)], "z": [float(z0), float(z1)]}
meta = {"schema_version": 1, "id": scene_id, "title": sys.argv[5] if len(sys.argv) > 5 else f"Final capture ({label})", "units": "camera heights (1.5 estimated metres)",
        "viewer_from_world": view_world.ravel().tolist(), "splat": {"url": "scene.sog", "bytes": (out / "scene.sog").stat().st_size, "count": count, "sh_bands": 3, "source_ply_bytes": size_ply},
        "video": {"url": "capture.mp4", "bytes": video.stat().st_size, "width": 1080, "height": 1920, "fps": 30.0, "duration_s": 47784 / 30},
        "poster": "poster.jpg", "poses": {"url": "poses.json", "count": len(poses)}, "start_t": 0.0, "minimap": {"url": "minimap.png", **span},
        "walkable": {"url": "walkable.png", **span, "y": [float(V[:, 1].min() - 1), float(V[:, 1].max() + 0.5)], "share": float((mask > 0).mean())},
        "bounds": {"min": (V.min(0) - 3).tolist(), "max": (V.max(0) + 3).tolist()}, "mesh": {"url": "mesh_web.glb", "frame": "floor frame, metres, z up", "faces": faces}, "nav": {"url": "nav_bundle.json"}}
(out / "meta.json").write_text(json.dumps(meta, indent=2))
from src.bundle.schema import validate_scene, validate_index
validate_scene(out)
print("SCENE_DONE", count, faces, flush=True)  # index.json and the viewer symlink are wired by hand
