"""Compare fixed and refined intrinsics on the cached SJT Part 1 verified graph."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

WINDOWS = ((697, 817), (747, 867), (797, 917))


def solve(database, images, folder, names, fixed):
    import pycolmap as colmap

    options = colmap.GlobalPipelineOptions(image_names=names, num_threads=4, random_seed=0)
    mapper = options.mapper
    mapper.num_threads = 4
    mapper.random_seed = 0
    mapper.global_positioning.random_seed = 0
    mapper.global_positioning.use_gpu = False
    ba = mapper.bundle_adjustment
    ba.refine_focal_length = ba.refine_extra_params = not fixed
    ba.refine_principal_point = False
    ba.ceres.use_gpu = False
    ba.ceres.solver_options.num_threads = 4
    with colmap.Database.open(database) as db:
        initial = {c.camera_id: c.params.tolist() for c in db.read_all_cameras()}

    start = perf_counter()
    models = colmap.global_mapping(database, images, folder, options)
    ordered = sorted(models.values(), key=lambda model: -model.num_reg_images())
    if not ordered:
        raise RuntimeError("COLMAP produced no local model")
    model = ordered[0]
    primary = folder / "primary"
    primary.mkdir()
    model.write(primary)
    cameras = {c.camera_id: c.params.tolist() for c in model.cameras.values()}
    if fixed and any(not np.allclose(p, initial[i], rtol=0, atol=1e-9) for i, p in cameras.items()):
        raise RuntimeError("Fixed-intrinsics solve changed the camera parameters")
    return {
        "components": [x.num_reg_images() for x in ordered],
        "initial": initial,
        "final": cameras,
        "reprojection_px": model.compute_mean_reprojection_error(),
        "wall_s": perf_counter() - start,
    }


def poses(model):
    return {
        i.name: (i.projection_center(), i.cam_from_world().rotation.matrix().T)
        for i in model.images.values()
        if i.has_pose
    }


def compare(left, right, shared):
    names = [n for n in shared if n in left and n in right]
    if len(names) < 30:
        return {"pass": False, "shared": len(names), "reason": "fewer than 30 shared poses"}
    a, ar = map(np.array, zip(*(left[n] for n in names), strict=True))
    b, br = map(np.array, zip(*(right[n] for n in names), strict=True))
    relative = ar @ br.transpose(0, 2, 1)
    held = np.arange(len(names)) % 3 == 1
    train = ~held
    span = float(np.percentile(pdist(a[train]), 75))
    if span < 1e-8:
        return {"pass": False, "shared": len(names), "reason": "no camera baseline"}

    def fit(mask):
        r = Rotation.from_matrix(relative[mask]).mean().as_matrix()
        a0, b0 = a[mask].mean(axis=0), b[mask].mean(axis=0)
        b_centered = (b[mask] - b0) @ r.T
        s = float(np.sum((a[mask] - a0) * b_centered) / max(np.sum(b_centered**2), 1e-15))
        return s, r, a0 - s * r @ b0

    scale, r, t = fit(train)
    for _ in range(3):
        center = np.linalg.norm(scale * b @ r.T + t - a, axis=1) / span
        angles = Rotation.from_matrix(relative @ r.T).magnitude() * 180 / np.pi
        indices = np.flatnonzero(train)
        good = indices[np.argsort((center + angles / 60)[indices])[: int(len(indices) * 0.8)]]
        scale, r, t = fit(np.isin(np.arange(len(names)), good))

    center = 100 * np.linalg.norm(scale * b[held] @ r.T + t - a[held], axis=1) / span
    angles = Rotation.from_matrix(relative[held] @ r.T).magnitude() * 180 / np.pi
    p90_center, p90_angle = map(float, (np.percentile(center, 90), np.percentile(angles, 90)))
    local_scales = []
    for part in np.array_split(np.flatnonzero(train), 3):
        if np.percentile(pdist(a[part]), 75) >= 0.05 * span:
            local_scales.append(fit(np.isin(np.arange(len(names)), part))[0])
    scale_ratio = (
        max(local_scales) / min(local_scales)
        if len(local_scales) >= 2 and min(local_scales) > 0
        else None
    )
    return {
        "pass": scale > 0
        and p90_center <= 5
        and p90_angle <= 3
        and scale_ratio is not None
        and scale_ratio <= 1.1,
        "shared": len(names),
        "held_out": int(held.sum()),
        "held_out_center_p90_percent": p90_center,
        "held_out_rotation_p90_deg": p90_angle,
        "local_scales": local_scales,
        "local_scale_max_min": scale_ratio,
        "scale": scale,
    }


def run(args):
    import pycolmap as colmap

    from spacegen.sfm.solve import continuity

    frames = json.loads((args.frames / "frames.json").read_text())["frames"]
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [
        (arm, idx, lo, hi) for idx, (lo, hi) in enumerate(WINDOWS) for arm in ("fixed", "refined")
    ]

    def launch(job):
        arm, idx, lo, hi = job
        folder = args.output / f"{arm}-{idx}"
        folder.mkdir()
        names = [f["name"] for f in frames[lo:hi]]
        (folder / "names.json").write_text(json.dumps(names))
        with (folder / "colmap.log").open("w") as log:
            command = [
                sys.executable,
                __file__,
                str(args.database),
                str(args.frames),
                str(folder),
                "--worker",
                arm,
            ]
            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                env=dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1"),
            )
        print(f"Completed {arm} window {idx} [{lo}, {hi})", flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(launch, jobs))

    summary = {}
    for arm in ("fixed", "refined"):
        folders = [args.output / f"{arm}-{idx}" for idx in range(3)]
        models = [colmap.Reconstruction(folder / "primary") for folder in folders]
        results = [json.loads((folder / "result.json").read_text()) for folder in folders]
        for result, model, (lo, hi) in zip(results, models, WINDOWS, strict=True):
            result.update(
                continuity=continuity(model, frames), coverage=model.num_reg_images() / (hi - lo)
            )
        tracks = [poses(m) for m in models]
        overlap = [
            compare(
                tracks[i],
                tracks[i + 1],
                [f["name"] for f in frames[WINDOWS[i + 1][0] : WINDOWS[i][1]]],
            )
            for i in range(2)
        ]
        summary[arm] = {"windows": results, "overlaps": overlap}
    (args.output / "report.json").write_text(
        json.dumps({"windows": WINDOWS, "arms": summary}, indent=2) + "\n"
    )
    print(args.output / "report.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", choices=("fixed", "refined"))
    args = parser.parse_args()
    if args.worker:
        names = json.loads((args.output / "names.json").read_text())
        result = solve(
            args.database, args.frames / "images", args.output, names, args.worker == "fixed"
        )
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    else:
        run(args)
