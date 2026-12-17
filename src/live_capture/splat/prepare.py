"""Inputs for train_fast.py from the spacegen run: frames/ (720x1280), poses.json, depth/*.npz, init_points.npz."""
import json, shutil
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
from spacegen.contracts import Camera
from spacegen.sfm import load_solution

run = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"); here = Path(__file__).resolve().parent
W, H = 720, 1280
solution = load_solution(run / "sfm", run / "frames")
extra = [f for f in json.loads((run / "reslice/extra.json").read_text())["frames"] if f["registered"]]
items = [(f["index"], c, p, "keyframe") for f, c, p in zip(solution.frames, solution.cameras, solution.image_paths)]
items += [(f["index"], Camera.from_dict(f["camera"]), run / "reslice/images" / f["name"], "extra") for f in extra]
items.sort(key=lambda e: e[0])
(here / "frames").mkdir(exist_ok=True); (here / "depth").mkdir(exist_ok=True)
fits = json.loads((run / "depth/alignment.json").read_text())
rng = np.random.default_rng(0)

def one(k):
    index, camera, path, kind = items[k]
    image = cv2.imread(str(path)); small = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(here / "frames" / f"{index:05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    mono_path, mvs_path = run / "depth" / f"{path.stem}.npy", run / "depth/mvs" / f"{path.stem}.npy"
    mvs = np.load(mvs_path).astype(np.float32) if mvs_path.exists() else None
    depth = confidence = None
    if path.stem in fits and mono_path.exists():
        mono = np.load(mono_path).astype(np.float32); inverse = fits[path.stem]["a"] * mono + fits[path.stem]["b"]
        depth = np.where(inverse > 1e-3, 1 / np.maximum(inverse, 1e-3), 0).astype(np.float32); confidence = np.where(depth > 0, 0.3, 0).astype(np.float32)
    if mvs is not None and (mvs > 0).any():
        if depth is None:
            depth, confidence = np.zeros_like(mvs), np.zeros_like(mvs)
        elif depth.shape != mvs.shape:
            depth = cv2.resize(depth, mvs.shape[::-1], interpolation=cv2.INTER_NEAREST); confidence = cv2.resize(confidence, mvs.shape[::-1], interpolation=cv2.INTER_NEAREST)
        depth = np.where(mvs > 0, mvs, depth); confidence = np.where(mvs > 0, 1.0, confidence).astype(np.float32)
    fused = Path("/home/utkarsh/final_capture/fusion/depth") / f"{path.stem}.npz"
    if kind == "keyframe" and fused.exists():
        with np.load(fused) as d:
            depth, confidence = d["depth"], np.where(d["confidence"] >= 0.3, d["confidence"], 0)
    if depth is not None and (confidence > 0).any():
        size = (depth.shape[1] // 2, depth.shape[0] // 2)
        d2 = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST); c2 = cv2.resize(confidence, size, interpolation=cv2.INTER_NEAREST)
        np.savez_compressed(here / "depth" / f"{index:05d}.npz", depth=d2.astype(np.float16), confidence=c2.astype(np.float16))
    seeds = np.zeros((0, 6), np.float32)
    if mvs is not None:
        ys, xs = np.nonzero(mvs > 0)
        if len(ys):
            pick = np.random.default_rng(k).choice(len(ys), min(150, len(ys)), replace=False); ys, xs = ys[pick], xs[pick]
            K = camera.resized(mvs.shape[1], mvs.shape[0]).intrinsics; z = mvs[ys, xs]
            local = np.stack(((xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z), 1)
            world = local @ camera.camera_to_world[:3, :3].T + camera.camera_to_world[:3, 3]
            rgb = cv2.resize(image, mvs.shape[::-1], interpolation=cv2.INTER_AREA)[ys, xs, ::-1] / 255
            seeds = np.c_[world, rgb].astype(np.float32)
    return seeds

with Pool(16) as pool:
    seeds = np.concatenate(pool.map(one, range(len(items)), chunksize=8))
points = np.r_[solution.points, seeds[:, :3]].astype(np.float32); colours = np.r_[solution.colors, seeds[:, 3:]].astype(np.float32)
np.savez(here / "init_points.npz", points=points, colours=colours)

# intrinsics in OpenCV pixel convention at 720x1280
c = solution.cameras[0]; sx, sy = W / c.width, H / c.height; K = c.intrinsics.copy()
K[0, 0] *= sx; K[1, 1] *= sy; K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5; K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
frames = [{"index": int(i), "name": f"{i:05d}.jpg", "posed": True, "source": "keyframe", "camera_to_world": cam.camera_to_world.tolist()} for i, cam, _, _ in items]
(here / "poses.json").write_text(json.dumps({"summary": {"intrinsics_opencv": K.tolist()}, "frames": frames}))
print("PREPARE_DONE frames", len(items), "extras", len(extra), "depth files", len(list((here / "depth").glob("*.npz"))), "init points", len(points))
