"""Remove false wall layers (double walls) from the TSDF mesh by free-space votes.
A keyframe's fused depth says the space between the camera and the observed surface is empty. A wall-like triangle
that such rays pass through (mesh first hit well in front of the observed depth) gets a 'seen through' vote from that
frame; a hit at the observed depth gets a 'support' vote. A triangle is removed when at least MIN_VOTES frames saw
through it and they outnumber the supporting frames RATIO to 1. Triangles within BODY_M of a camera centre are removed
too (the phone was there, so it is free space). Repeated PASSES times, because removing a front layer exposes the next.
Usage: carve.py <in.ply> <out.ply>   (world frame in and out; units are the reconstruction's metres)"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np, open3d as o3d
from scipy.spatial import cKDTree
F = Path("/home/utkarsh/final_capture"); STRIDE, MIN_VOTES, RATIO, BODY_M, PASSES = 3, 3, 2.0, 0.30, 2
src, dst = sys.argv[1], sys.argv[2]
data = pickle.load(open(F / "fusion/solution.pkl", "rb")); cams = data["cameras"]
nav = json.load(open(F / "viewer/final_capture/nav_bundle.json")); up = np.array(nav["transforms"]["world_to_floor"]["rotation"])[2]

mesh = o3d.io.read_triangle_mesh(src); V = np.asarray(mesh.vertices); T = np.asarray(mesh.triangles)
n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
wall = np.abs(n @ up) < 0.6                       # near-vertical triangles only: floors, stairs and seats tops are left alone
keep = np.ones(len(T), bool)
C = np.array([c[1][:3, 3] for c in cams]); cent = V[T].mean(1)
near_cam = np.zeros(len(T), bool); dist, _ = cKDTree(C).query(cent, distance_upper_bound=BODY_M); near_cam[np.isfinite(dist)] = True
keep &= ~(near_cam & wall); print("inside the camera's body radius:", int((near_cam & wall).sum()), flush=True)

for p in range(PASSES):
    idx = np.nonzero(keep)[0]; tm = o3d.t.geometry.TriangleMesh()
    tm.vertex.positions = o3d.core.Tensor(V.astype(np.float32)); tm.triangle.indices = o3d.core.Tensor(T[idx].astype(np.int32))
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(tm)
    seen = np.zeros(len(T), np.int32); sup = np.zeros(len(T), np.int32); t0 = time.time()
    for i, (K, c2w, w, h) in enumerate(cams):
        fp = F / f"fusion/depth_mvsa/{Path(data['paths'][i]).stem}.npz"
        if not fp.exists(): continue
        z = np.load(fp); d = z["depth"][::STRIDE, ::STRIDE]; cf = z["confidence"][::STRIDE, ::STRIDE]
        H, W = z["depth"].shape; s = W / w
        v, u = np.mgrid[0:H:STRIDE, 0:W:STRIDE].astype(np.float32) + 0.5
        ray = np.stack([(u / s - K[0, 2]) / K[0, 0], (v / s - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
        ok = (cf >= 0.3) & (d > 0.3) & (d < 8)
        rng = d[ok] * np.linalg.norm(ray[ok], axis=1); dirs = ray[ok] / np.linalg.norm(ray[ok], axis=1, keepdims=True) @ c2w[:3, :3].T
        r = scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(c2w[:3, 3], dirs.shape), dirs], 1).astype(np.float32)))
        th = r["t_hit"].numpy(); pid = r["primitive_ids"].numpy(); hit = np.isfinite(th)
        margin = 0.10 + 0.04 * rng
        front = hit & (th < rng - margin); onit = hit & (np.abs(th - rng) <= margin)
        seen[idx[np.unique(pid[front])]] += 1; sup[idx[np.unique(pid[onit])]] += 1
        if i % 500 == 0: print(f"pass {p} frame {i} {time.time() - t0:.0f}s", flush=True)
    drop = keep & wall & (seen >= MIN_VOTES) & (seen >= RATIO * sup)
    keep &= ~drop; print(f"pass {p}: removed {int(drop.sum())} wall triangles seen through", flush=True)
    np.savez(Path(dst).with_suffix(f".votes{p}.npz"), seen=seen, sup=sup)

out = o3d.geometry.TriangleMesh(mesh.vertices, o3d.utility.Vector3iVector(T[keep]))
if mesh.has_vertex_colors(): out.vertex_colors = mesh.vertex_colors
out.remove_unreferenced_vertices(); o3d.io.write_triangle_mesh(dst, out)
np.save(Path(dst).with_suffix(".removed.npy"), np.nonzero(~keep)[0]); print("kept", int(keep.sum()), "of", len(T), flush=True)
