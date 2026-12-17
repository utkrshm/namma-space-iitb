"""Qwen labels -> 3D landmarks (world frame) for the viewer: lift each box with the MVSA fused depth, cluster per category,
keep landmarks seen in >= 2 frames. Output viewer/pois_world.json and thumbnails in viewer/final_capture/pois_thumbs/."""
import json, re
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np, pycolmap
from scipy.cluster.hierarchy import fcluster, linkage
from spacegen.sfm import load_solution
run = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture"); F = Path("/home/utkarsh/final_capture")
out = F / "viewer"; thumbs = out / "final_capture/pois_thumbs"; thumbs.mkdir(parents=True, exist_ok=True)
s = load_solution(run / "sfm", run / "frames"); by_name = {p.name: k for k, p in enumerate(s.image_paths)}
frames = json.loads((run / "frames/frames.json").read_text())["frames"]
cam = next(iter(pycolmap.Reconstruction(str(run / "sfm/sparse/0")).cameras.values())); fx, fy, cx, cy, k1, k2, p1, p2 = cam.params
Kd = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); dist = np.array([k1, k2, p1, p2])
KEEP = {"door": 1.0, "fire extinguisher": 1.2, "fire exit": 1.5, "podium": 3.0, "stage": 8.0, "stairs": 3.0, "lift": 2.0, "restroom": 1.2,
        "reception": 3.0, "projector screen": 5.0, "fire alarm / hose reel": 1.2, "first aid": 1.2, "room sign": 1.2, "floor sign": 1.5}
dets = []
for line in open(F / "labeling/results.jsonl"):
    r = json.loads(line); a = r.get("answer") or {}; fr = frames[r["key"]]
    if fr["name"] not in by_name: continue
    i = by_name[fr["name"]]; c = s.cameras[i]
    for d in a.get("detections") or []:
        if not isinstance(d, dict): continue
        cat = str(d.get("category") or d.get("label") or "").lower().strip()
        box = d.get("bbox") or d.get("bbox_2d")
        if cat not in KEEP or not isinstance(box, list) or len(box) != 4 or str(d.get("confidence", "high")).lower() == "low": continue
        x1, y1, x2, y2 = [float(v) / 1000 for v in box]
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1): continue
        corners = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]]) * [1080, 1920]
        und = cv2.undistortPoints(corners[:, None].astype(np.float64), Kd, dist, P=c.intrinsics)[:, 0]   # pixels of the undistorted image
        z = np.load(F / "fusion/depth_mvsa" / f"{s.image_paths[i].stem}.npz"); D = z["depth"]; H, W = D.shape
        sx, sy = W / c.width, H / c.height; u0, v0 = und.min(0) * [sx, sy]; u1, v1 = und.max(0) * [sx, sy]
        u0, v0, u1, v1 = max(0, int(u0)), max(0, int(v0)), min(W, int(np.ceil(u1))), min(H, int(np.ceil(v1)))
        if u1 - u0 < 1 or v1 - v0 < 1: continue
        patch = D[v0:v1, u0:u1]; ok = np.isfinite(patch) & (patch > 0) & (z["confidence"][v0:v1, u0:u1] >= 0.3)
        if ok.sum() < 3 or np.median(patch[ok]) > 6.0: continue
        vv, uu = np.nonzero(ok); zz = patch[ok]; med = np.median(zz); keep = np.abs(zz - med) <= max(0.05 * med, 3 * np.median(np.abs(zz - med)))
        uu, vv, zz = uu[keep] + u0, vv[keep] + v0, zz[keep]
        K = c.resized(W, H).intrinsics; pts = np.stack(((uu - K[0, 2]) / K[0, 0] * zz, (vv - K[1, 2]) / K[1, 1] * zz, zz), 1)
        world = pts @ c.camera_to_world[:3, :3].T + c.camera_to_world[:3, 3]
        dets.append({"cat": cat, "text": d.get("text"), "frame": fr["name"], "i": i, "box_px": [float(v) for v in corners.min(0).tolist() + corners.max(0).tolist()],
                     "bbox_0_1000": [float(v) for v in box], "position": np.median(world, 0), "size": np.ptp(np.quantile(world, [0.05, 0.95], 0), 0), "depth": float(med),
                     "conf": {"high": 0.9, "medium": 0.7}.get(str(d.get("confidence", "high")).lower(), 0.7)})
print("lifted detections", len(dets), flush=True)
pois = []
for cat, radius in KEEP.items():
    group = [d for d in dets if d["cat"] == cat]
    if len(group) < 2: continue
    P = np.array([d["position"] for d in group]); labels = fcluster(linkage(P, "average"), radius, "distance")
    for l in np.unique(labels):
        members = [group[k] for k in np.flatnonzero(labels == l)]
        if len({m["frame"] for m in members}) < 3: continue
        near = sorted(members, key=lambda m: m["depth"])[:max(3, len(members) // 2)]; centre = np.median([m["position"] for m in near], 0); best = min(members, key=lambda m: m["depth"])
        texts = [m["text"] for m in members if isinstance(m["text"], str) and m["text"].strip()]
        text = max(set(texts), key=texts.count) if texts else None
        n = len(pois) + 1; img = cv2.imread(str(run / "frames/images" / best["frame"])); x0, y0, x1, y1 = [int(v) for v in best["box_px"]]
        pad = int(0.15 * max(x1 - x0, y1 - y0)) + 10; crop = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
        crop = cv2.resize(crop, None, fx=min(1, 240 / max(crop.shape[:2])), fy=min(1, 240 / max(crop.shape[:2])), interpolation=cv2.INTER_AREA)
        thumb = f"pois_thumbs/{n:04d}.jpg"; cv2.imwrite(str(out / "final_capture" / thumb), crop)
        label = f"{cat} ({text})" if cat in ("room sign", "floor sign") and text else cat
        pois.append({"label": label, "category": cat, "text": text, "position": centre.tolist(), "size_m": np.median([m["size"] for m in members], 0).tolist(),
                     "confidence": float(np.mean([m["conf"] for m in members])), "views": len(members), "thumbnail": thumb, "camera_index": best["i"],
                     "evidence": [{"frame": m["frame"], "bbox_0_1000": m["bbox_0_1000"], "position_world": m["position"].tolist(), "depth_median": m["depth"]} for m in members[:12]]})
(out / "pois_world.json").write_text(json.dumps({"frame": "SfM world", "pois": pois}, indent=1))
from collections import Counter
print("POIS", len(pois), dict(Counter(p["category"] for p in pois)), flush=True)
