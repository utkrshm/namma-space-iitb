"""Run the official temporal streaming model on the ordered capture, then score it."""

import csv
import hashlib
import json
import subprocess
import threading
import time

import cv2
import matplotlib
import numpy as np
import torch
from depth_pro_2 import create_model_and_transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from apple_depth_pro2 import BASE, DATA, PREV, SCALE, grid
from apple_depth_pro2 import OUT as STILL
from evaluate import metrics, read_reference, valid

OUT = BASE / "apple_depth_pro2_video"


def image_paths():
    paths = sorted((DATA / "images").glob("frame_*.jpg"))
    expected = [f"frame_{i:05d}" for i in range(1, 392)]
    if [p.stem for p in paths] != expected:
        raise ValueError("Expected exactly the ordered 391 capture images")
    return paths


def gpu_monitor(stop):
    with (OUT / "gpu.csv").open("w") as f:
        f.write("timestamp,index,memory_used_mib,utilization_gpu_percent\n")
        while not stop.is_set():
            sample = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=timestamp,index,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            f.write(sample.stdout)
            f.flush()
            stop.wait(5)


def infer():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "depth_grid").mkdir(exist_ok=True)
    (OUT / "heldout_native").mkdir(exist_ok=True)
    paths = image_paths()
    targets = set(json.loads((BASE / "da3_comparison/manifest.json").read_text())["test"])
    stop = threading.Event()
    monitor = threading.Thread(target=gpu_monitor, args=(stop,), daemon=True)
    monitor.start()
    try:
        model, transform = create_model_and_transforms(
            "depthpro2-s", device="cuda", precision=torch.float16
        )

        def frames():
            for path in paths:
                bgr = cv2.imread(str(path))
                if bgr is None or bgr.shape != (994, 738, 3):
                    raise ValueError(f"Unexpected image: {path}")
                yield transform(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        predictions = model.infer_video(frames(), window=16, mode="unbuffered", f_px=None)
        count = 0
        focals = []
        for path, prediction in zip(paths, predictions, strict=True):
            depth = prediction["depth"].float().cpu().numpy()
            focal = float(prediction["focallength_px"].cpu())
            if depth.shape != (994, 738):
                raise ValueError(f"Unexpected depth for {path}")
            np.save(OUT / "depth_grid" / f"{path.stem}.npy", grid(depth))
            if path.stem in targets:
                np.savez_compressed(
                    OUT / "heldout_native" / f"{path.stem}.npz", depth_m=depth, focal_px=focal
                )
            count += 1
            focals.append(focal)
            print("frame", count, path.stem, "focal_px", focal, flush=True)

        provenance = {
            "frames": [p.stem for p in paths],
            "image_sha256": {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "model": "official Depth Pro 2 S",
            "precision": "float16",
            "mode": "unbuffered",
            "window": 16,
            "input_shape_h_w": [994, 738],
            "focal_px": focals,
            "focal_source": "official infer_video first-window estimate",
            "seconds": time.monotonic() - start,
            "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
            "weights_and_source": str(STILL / "provenance.json"),
        }
        (OUT / "inference.json").write_text(json.dumps(provenance, indent=2) + "\n")
        print("completed", count, "seconds", provenance["seconds"], flush=True)
    finally:
        stop.set()
        monitor.join()


def training_scale(train_ids, test_ids):
    """Fit median of image medians from 4x4 spatial tiles, training references only."""
    if not train_ids or set(train_ids) & set(test_ids):
        raise ValueError("Training IDs must be nonempty and disjoint from all test IDs")
    medians = []
    for stem in train_ids:
        ref = grid(read_reference(DATA / "reference_depth" / f"{stem}.png"))
        pred = np.load(OUT / "depth_grid" / f"{stem}.npy", allow_pickle=False)
        ratios = []
        for ys in np.array_split(np.arange(ref.shape[0]), 4):
            for xs in np.array_split(np.arange(ref.shape[1]), 4):
                r, p = ref[np.ix_(ys, xs)], pred[np.ix_(ys, xs)]
                mask = valid(r) & valid(p)
                values = (r[mask] / p[mask]).astype(np.float64)
                if values.size:
                    idx = np.linspace(0, values.size - 1, min(256, values.size), dtype=int)
                    ratios.extend(values[idx])
        if not ratios:
            raise ValueError(f"No valid training reference pixels for {stem}")
        medians.append(float(np.median(ratios)))
    return {
        "scale": float(np.median(medians)),
        "train_frame_ids": train_ids,
        "frame_medians": medians,
        "method": "median of frame medians, 4x4 tiles, 256 samples/tile",
    }


def figure(stem, ref, depths, common):
    fig, axes = plt.subplots(2, 6, figsize=(22, 7), constrained_layout=True)
    rgb = cv2.cvtColor(cv2.imread(str(DATA / "images" / f"{stem}.jpg")), cv2.COLOR_BGR2RGB)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title(f"{stem} RGB")
    axes[1, 0].axis("off")
    cmap = plt.get_cmap("viridis").copy()
    errmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#999999")
    errmap.set_bad("#999999")
    depth_image = axes[0, 1].imshow(np.ma.masked_where(~valid(ref), ref), cmap=cmap, vmin=0, vmax=8)
    axes[0, 1].set_title("Faro reference")
    axes[1, 1].axis("off")
    names = (
        "apple_video_absolute",
        "apple_still_absolute",
        "da3_pose_aligned_shared_scale",
        "mvsanywhere_shared_scale",
    )
    for col, name in enumerate(names, 2):
        z = depths[name]
        axes[0, col].imshow(np.ma.masked_where(~valid(z), z), cmap=cmap, vmin=0, vmax=8)
        axes[0, col].set_title(name.replace("_", " "))
        error_image = axes[1, col].imshow(
            np.ma.masked_where(~common, abs(z - ref)), cmap=errmap, vmin=0, vmax=1
        )
        axes[1, col].set_title("Absolute error")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(depth_image, ax=list(axes[0, 1:]), label="Camera Z (m), clipped at 8")
    fig.colorbar(error_image, ax=list(axes[1, 2:]), label="Absolute error (m), clipped at 1")
    fig.savefig(OUT / f"{stem}_comparison.png", dpi=120)
    plt.close(fig)


def score():
    manifest = json.loads((BASE / "da3_comparison/manifest.json").read_text())
    stems = manifest["test"]
    all_test = set((DATA / "test.txt").read_text().split())
    train_ids = json.loads((BASE / "full_runs/exhaustive/shared_scale.json").read_text())[
        "train_frame_ids"
    ]
    assert len(stems) == 27 and set(stems) <= all_test
    calibration = training_scale(train_ids, all_test)
    (OUT / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    frames = {}
    for stem in stems:
        ref = grid(read_reference(DATA / "reference_depth" / f"{stem}.png"))
        raw = np.load(OUT / "depth_grid" / f"{stem}.npy", allow_pickle=False)
        with np.load(STILL / f"{stem}.npz") as still, np.load(PREV / f"{stem}.npz") as old:
            depths = {
                "apple_video_absolute": raw,
                "apple_video_train_calibrated": raw * calibration["scale"],
                "apple_still_absolute": grid(still["depth_m"]),
                "da3_pose_aligned_shared_scale": old["da3_raw"] * SCALE,
                "mvsanywhere_shared_scale": old["mvsa_raw"] * SCALE,
            }
        with np.load(STILL / f"{stem}_masks.npz") as old_mask:
            common = old_mask["common"].astype(bool)
        for depth in depths.values():
            if not np.all(valid(depth)[common]):
                raise ValueError(f"Prediction invalid on frozen mask: {stem}")
        np.savez_compressed(OUT / f"{stem}_mask.npz", common=common)
        frames[stem] = {
            "common_pixels": int(common.sum()),
            "reference_pixels": int(valid(ref).sum()),
            "arms": {
                name: {
                    "coverage": float((valid(ref) & valid(z)).sum() / valid(ref).sum()),
                    **metrics(z, ref, common),
                }
                for name, z in depths.items()
            },
        }
        if stem in {stems[0], stems[13], stems[-1]}:
            figure(stem, ref, depths, common)

    summary = {}
    for name in depths:
        arms = [f["arms"][name] for f in frames.values()]
        summary[name] = {
            k: float(np.mean([a[k] for a in arms]))
            for k in ("mean_abs_rel", "rmse_m", "delta_1_25", "coverage")
        }
    result = {
        "frame_count": len(stems),
        "common_pixels": sum(f["common_pixels"] for f in frames.values()),
        "calibration": calibration,
        "frames": frames,
        "summary_mean_frame": summary,
    }
    (OUT / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (OUT / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "frames",
                "common_pixels",
                "mean_frame_absrel",
                "mean_frame_rmse_m",
                "mean_frame_delta_1_25",
                "mean_coverage",
            ],
        )
        writer.writeheader()
        for name, x in summary.items():
            writer.writerow(
                {
                    "method": name,
                    "frames": len(stems),
                    "common_pixels": result["common_pixels"],
                    "mean_frame_absrel": x["mean_abs_rel"],
                    "mean_frame_rmse_m": x["rmse_m"],
                    "mean_frame_delta_1_25": x["delta_1_25"],
                    "mean_coverage": x["coverage"],
                }
            )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["infer", "score"])
    args = parser.parse_args()
    {"infer": infer, "score": score}[args.action]()
