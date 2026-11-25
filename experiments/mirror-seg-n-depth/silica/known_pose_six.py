"""Isolated supplied-pose MVSA experiment; never reads reference labels/depth.

Run prepare and finish in the depth checkout environment and infer in the MVSA
environment. Camera-to-world matrices use OpenCV axes and metric translations;
intrinsics use MVSA's pixel-corner convention. Depth is camera-Z in metres.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/utkarsh/r2-wt/openings/outputs/openings")
BASE = ROOT / "wp-baseline"
OUT = Path(os.environ.get("KNOWN_POSE_OUT", str(ROOT / "silica/seq1/known-pose-mvsa-six")))
DEPTH_REPO = Path("/home/utkarsh/r2-wt/depth/spacegen")


def select_sources(solution, index, limit=7):
    """Rank nearby, co-oriented views by shared tracks, then baseline proximity."""
    cameras = solution.cameras
    camera = cameras[index]
    shared = np.zeros(len(cameras), dtype=int)
    for views in solution.point_views:
        if index in views:
            shared[views] += 1
    candidates = []
    for j, other in enumerate(cameras):
        if j == index or not solution.image_paths[j].is_file():
            continue
        baseline = float(np.linalg.norm(camera.centre - other.centre))
        cosine = float(np.clip(camera.camera_to_world[:3, 2] @ other.camera_to_world[:3, 2], -1, 1))
        angle = float(np.degrees(np.arccos(cosine)))
        if 0.03 <= baseline <= 1.0 and angle <= 30:
            candidates.append((j, int(shared[j]), baseline, angle))
    candidates.sort(key=lambda x: (-x[1], abs(x[2] - 0.20), x[3], x[0]))
    return candidates[:limit]


def prepare():
    import pycolmap
    from spacegen.sfm.solve import load_solution

    previous = json.loads((ROOT / "silica/seq1/wp2-da2-fallback-six/report.json").read_text())
    ids = [f["id"] for f in previous["frames"]]
    if len(ids) != 6 or len(set(ids)) != 6:
        raise ValueError("expected six distinct target IDs")
    solution = load_solution(BASE / "sfm", BASE / "frames", min_points=0)
    index = {p.stem: i for i, p in enumerate(solution.image_paths)}
    if any(stem not in index for stem in ids):
        raise ValueError("target missing after unfiltered load or continuity check")
    known = pycolmap.Reconstruction(str(BASE / "sfm/known_poses"))
    supplied = {Path(im.name).stem: im for im in known.images.values()}
    frame = json.loads((BASE / "scene_frame.json").read_text())
    unit = frame["scale"]["metres_per_unit"]
    if unit != 1.0:
        raise ValueError("unexpected metric scale")
    rotation, origin = np.array(frame["rotation"]), np.array(frame["origin"])
    n = len(solution.cameras)
    poses, intrinsics = np.zeros((n, 4, 4)), np.zeros((n, 4, 4))
    max_pose_error = 0.0
    for i, (camera, path) in enumerate(zip(solution.cameras, solution.image_paths)):
        if path.stem not in supplied or not path.is_file():
            raise ValueError(f"missing supplied pose or image: {path}")
        known_pose = np.eye(4)
        known_pose[:3] = supplied[path.stem].cam_from_world().matrix()
        error = float(np.max(np.abs(camera.world_to_camera - known_pose)))
        max_pose_error = max(max_pose_error, error)
        if error > 1e-5:
            raise ValueError(f"pose differs from supplied pose: {path}, {error}")
        intrinsics[i, :3, :3] = camera.intrinsics
        intrinsics[i, :2, 2] += 0.5
        intrinsics[i, 3, 3] = 1
        poses[i, :3, :3] = rotation @ camera.camera_to_world[:3, :3]
        poses[i, :3, 3] = unit * rotation @ (camera.centre - origin)
        poses[i, 3, 3] = 1
    rows = []
    for stem in ids:
        i = index[stem]
        chosen = select_sources(solution, i)
        if len(chosen) < 2:
            raise ValueError(f"{stem}: fewer than two valid sources")
        observed = sum(i in views for views in solution.point_views)
        rows.append(
            {
                "id": stem,
                "index": i,
                "observed_tracks": int(observed),
                "sources": [
                    {
                        "id": solution.image_paths[j].stem,
                        "index": j,
                        "shared_tracks": s,
                        "baseline_m": b,
                        "view_angle_deg": a,
                    }
                    for j, s, b, a in chosen
                ],
            }
        )
    OUT.mkdir(parents=True, exist_ok=False)
    np.savez(
        OUT / "job.npz",
        paths=np.array([str(p) for p in solution.image_paths]),
        poses=poses,
        intrinsics=intrinsics,
    )
    (OUT / "selection.json").write_text(
        json.dumps(
            {
                "frames": rows,
                "camera_count": n,
                "max_supplied_pose_matrix_error": max_pose_error,
                "continuity_filter": "load_solution",
                "metres_per_unit": unit,
                "source_rule": "shared tracks descending; 0.03–1 m baseline, <=30 degree forward-axis angle; proximity to 0.2 m breaks ties",
                "grid": [250, 250],
                "long_side": 640,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(rows, indent=2), flush=True)


def infer():
    import torch

    spec = importlib.util.spec_from_file_location(
        "mvsa_infer", DEPTH_REPO / "scripts/mvsanywhere_infer.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    job = np.load(OUT / "job.npz", allow_pickle=False)
    selection = json.loads((OUT / "selection.json").read_text())
    model = module.load_model(
        "/home/utkarsh/mvsanywhere-setup/mvsanywhere", "/home/utkarsh/data/3dref/weights"
    )
    target = OUT / "mvsa"
    target.mkdir(exist_ok=False)
    for row in selection["frames"]:
        i = row["index"]
        sources = [s["index"] for s in row["sources"]]

        def image(j):
            value = cv2.imread(str(job["paths"][j]))
            if value is None:
                raise ValueError(f"cannot read image {job['paths'][j]}")
            return cv2.cvtColor(value, cv2.COLOR_BGR2RGB)

        current = image(i)
        h, w = current.shape[:2]
        scale = 640 / max(h, w)
        size = [max(32, round(h * scale / 32) * 32), max(32, round(w * scale / 32) * 32)]
        with torch.inference_mode():
            result = model.preprocess_and_run(
                cur_image=current,
                src_image=[image(j) for j in sources],
                cur_pose=job["poses"][i],
                src_pose=job["poses"][sources],
                cur_intrinsics=job["intrinsics"][i].copy(),
                src_intrinsics=job["intrinsics"][sources].copy(),
                target_image_size=size,
                device="cuda",
            )
        depth = np.nan_to_num(
            result["depth_masked"].float().cpu().numpy(), nan=0, posinf=0, neginf=0
        )
        depth = cv2.resize(depth, (250, 250), interpolation=cv2.INTER_NEAREST).astype(np.float16)
        module.save_atomic(target / f"{row['id']}.npy", depth)
        print(f"{row['id']}: {(depth > 0).sum()} valid pixels", flush=True)


def finish():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from alignment import fit, resize_valid

    selection = json.loads((OUT / "selection.json").read_text())
    (OUT / "aligned").mkdir(exist_ok=False)
    (OUT / "maps").mkdir(exist_ok=False)
    results = []
    for row in selection["frames"]:
        stem = row["id"]
        depth = np.load(OUT / "mvsa" / f"{stem}.npy", allow_pickle=False)
        if depth.shape != (250, 250) or not np.any(np.isfinite(depth) & (depth > 0)):
            raise ValueError(f"{stem}: no usable MVSA prediction")
        wp = resize_valid(depth.astype(np.float32), (500, 500), cv2.INTER_LINEAR)
        disp = np.load(ROOT / "silica/seq1/glass/depth_np" / f"{stem}.npy", allow_pickle=False)
        seg = cv2.imread(str(ROOT / "silica/seq1/glass/segmentation" / f"{stem}.png"), 0)
        if disp.shape != (1000, 1000) or seg is None or seg.shape != disp.shape:
            raise ValueError(f"{stem}: unexpected SILICA grid")
        disp = cv2.resize(disp, (500, 500), interpolation=cv2.INTER_NEAREST)
        glass = cv2.resize(seg, (500, 500), interpolation=cv2.INTER_NEAREST) > 0
        aligned, stats = fit(disp, wp, glass)
        if aligned is None:
            raise ValueError(f"{stem}: {stats}")
        np.save(OUT / "aligned" / f"{stem}.npy", aligned.astype(np.float32))
        positive = np.concatenate(
            [wp[np.isfinite(wp) & (wp > 0)], aligned[np.isfinite(aligned) & (aligned > 0)]]
        )
        vmax = float(np.percentile(positive, 98))
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
        for ax, data, title in zip(
            axes, [wp, aligned], ["MVSA camera-Z", "SILICA aligned camera-Z"]
        ):
            im = ax.imshow(
                np.ma.masked_invalid(np.where(data > 0, data, np.nan)),
                cmap="viridis",
                vmin=0,
                vmax=vmax,
            )
            ax.set_title(title)
            ax.axis("off")
            fig.colorbar(
                im, ax=ax, label="metres (display clipped at 98th percentile)", extend="max"
            )
        fig.suptitle(stem)
        fig.savefig(OUT / "maps" / f"{stem}.png", dpi=130)
        plt.close(fig)
        results.append(
            {
                "id": stem,
                "mvsa_valid_pixels": int((depth > 0).sum()),
                "aligned_valid_pixels": int(np.isfinite(aligned).sum()),
                "fit": stats,
                "display_max_m": vmax,
            }
        )
    (OUT / "report.json").write_text(
        json.dumps(
            {
                "frames": results,
                "notes": [
                    "MVSA used supplied camera poses and RGB only; no reference masks or depths.",
                    "SILICA fit uses predicted non-glass pixels and MVSA depth only; approximate grid registration.",
                    "Metric scale comes from supplied 3DRef poses; results are not frozen WP2 outputs.",
                ],
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "infer", "finish"])
    args = parser.parse_args()
    {"prepare": prepare, "infer": infer, "finish": finish}[args.stage]()
