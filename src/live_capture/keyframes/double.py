"""Double the keyframes: the middle video frame of every gap, posed by PnP against both neighbours.

Writes <run>/reslice/{images,extra.json} in the format of spacegen.reslice (training only),
mono depth for the new frames and their fits into <run>/depth/.
"""
import json, time
from collections import OrderedDict
from pathlib import Path
import cv2, numpy as np, pycolmap
from spacegen.config import PipelineConfig
from spacegen.contracts import Camera, write_text_atomic
from spacegen.depth import compute_depth, fit_inverse_depth
from spacegen.ingest import _decode, _rotation
from spacegen.reslice import Matcher, register, undistort_map
from spacegen.sfm import load_solution

run = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture")
config = PipelineConfig.from_toml(None); out = run / "reslice"; (out / "images").mkdir(parents=True, exist_ok=True)
assert not (out / "extra.json").exists()
listing = json.loads((run / "frames/frames.json").read_text()); source = Path(listing["source"])
solution = load_solution(run / "sfm", run / "frames"); by_index = {f["index"]: k for k, f in enumerate(solution.frames)}
sharp = np.load(run / "frames/measures.npz")["sharpness"]

# one frame per gap: the sharpest of the middle third, so it stays well between its neighbours
indices = [f["index"] for f in listing["frames"]]; picks = {}
for a, b in zip(indices, indices[1:]):
    if b - a < 2: continue
    lo, hi = a + max(1, (b - a) // 3), b - max(1, (b - a) // 3)
    picks[lo + int(np.argmax(sharp[lo:max(hi, lo) + 1]))] = (a, b)
print("gaps", len(indices) - 1, "extra frames chosen", len(picks), flush=True)

lens = next(iter(pycolmap.Reconstruction(run / "sfm/sparse/0").cameras.values()))
template = solution.cameras[0]
raw = {"model": lens.model.name, "params": [float(x) for x in lens.params], "width": lens.width, "height": lens.height}
map_x, map_y = undistort_map(raw, template)

t0 = time.time()
todo = {i for i in picks if not (out / "images" / f"x{i:06d}.jpg").exists()}
seconds = {i: i / listing["fps"] for i in picks}
for n, (index, sec, rgb) in enumerate(_decode(source, config.ingest.max_long_side, _rotation(source), todo)):
    seconds[index] = float(sec)
    u = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    cv2.imwrite(str(out / "images" / f"x{index:06d}.jpg"), u[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    if n % 500 == 0: print(f"decoded {n}/{len(todo)} {time.time()-t0:.0f}s", flush=True)

# lifting depth comes from MVS
while not (run / "depth/mvs/mvs.json").exists(): time.sleep(20)
matcher = Matcher(config, "cuda:0"); cache = OrderedDict()
def neighbour(k):
    if k not in cache:
        cam, path = solution.cameras[k], solution.image_paths[k]
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        depth = np.load(run / "depth/mvs" / f"{path.stem}.npy").astype(np.float32)
        cache[k] = (path.name, cam, rgb, depth)
        while len(cache) > 6:
            old = cache.popitem(last=False)[1]; matcher.cache.pop(old[0], None)
    return cache[k]

records, fits_new = [], {}
for n, index in enumerate(sorted(picks)):
    a, b = picks[index]; name = f"x{index:06d}.jpg"
    record = {"name": name, "index": index, "timestamp_s": seconds[index], "extra": True, "segment": [], "reasons": ["doubling"], "registered": False}
    ks = [by_index[x] for x in (a, b) if x in by_index]
    if ks:
        rgb = cv2.cvtColor(cv2.imread(str(out / "images" / name)), cv2.COLOR_BGR2RGB)
        near = [neighbour(k) for k in ks]
        if all((d[3] > 0).any() for d in near):
            camera, info = register(rgb, Camera(name, template.width, template.height, template.intrinsics, template.world_to_camera), near, matcher, config)
            record.update(info)
            if camera is not None:
                record.update(registered=True, camera=camera.to_dict())
    records.append(record)
    if n % 500 == 0: print(f"posed {n}/{len(picks)}, registered {sum(r['registered'] for r in records)} {time.time()-t0:.0f}s", flush=True)
good = [r for r in records if r["registered"]]
print("registered", len(good), "of", len(records), flush=True)
del matcher

# monocular depth, fitted to the SfM points each new camera sees (nearest point per pixel)
compute_depth([out / "images" / r["name"] for r in good], run / "depth", config.depth, "cuda:0")
points = solution.points.astype(np.float64)
views = [[] for _ in solution.cameras]
for p, vs in enumerate(solution.point_views):
    for v in vs: views[v].append(p)
for r in good:
    camera = Camera.from_dict(r["camera"]); mono = np.load(run / "depth" / f"{Path(r['name']).stem}.npy").astype(np.float32)
    a_, b_ = picks[r["index"]]; ids = sorted({p for x in (a_, b_) if x in by_index for p in views[by_index[x]]})
    if len(ids) < 30: continue
    small = camera.resized(mono.shape[1], mono.shape[0]); w2c = small.world_to_camera; K = small.intrinsics
    q = points[ids] @ w2c[:3, :3].T + w2c[:3, 3]; q = q[q[:, 2] > 1e-3]
    px = np.round(q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int)
    ok = (px[:, 0] >= 0) & (px[:, 0] < mono.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < mono.shape[0])
    if ok.sum() < 30: continue
    fa, fb, err = fit_inverse_depth(mono[px[ok, 1], px[ok, 0]], 1 / q[ok, 2])
    if fa > 0 and err <= 0.15: fits_new[Path(r["name"]).stem] = {"a": float(fa), "b": float(fb), "points": int(ok.sum()), "error": float(err), "source": "sfm"}

path = run / "depth/alignment.json"; fits = json.loads(path.read_text()); fits.update(fits_new)
write_text_atomic(path, json.dumps(fits, indent=1) + "\n")
summary = {"chosen": len(records), "registered": len(good), "depth_fits": len(fits_new), "mode": "doubling"}
write_text_atomic(out / "extra.json", json.dumps({"summary": summary, "frames": records}) + "\n")
print("DOUBLE_DONE", summary, f"{time.time()-t0:.0f}s", flush=True)
