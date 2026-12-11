"""Independent official Depth Pro 2 S inference and matched held-out scoring."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from depth_pro_2 import create_model_and_transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate import metrics, read_reference, valid

BASE = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/evaluation/coffee_room_long")
DATA = Path("/home/utkarsh/data/room_datasets/coffee_room/iphone/long_capture")
PREV = BASE / "mvsa_da3_fusion"
OUT = BASE / "apple_depth_pro2"
GRID = (249, 185)
SCALE = 0.46693190932273865


def grid(z):
    return cv2.resize(z.astype(np.float32), GRID[::-1], interpolation=cv2.INTER_NEAREST_EXACT)


def smooth(z):
    """Depth-only bilateral filter, diameter 5, sigma 0.1 metres and 2 pixels.

    Invalid inputs remain invalid; this implementation requires all inputs valid.
    Filtering is applied after nearest-exact resampling to the evaluation grid.
    """
    if not valid(z).all():
        raise ValueError("Bilateral filtering requires positive finite input")
    return cv2.bilateralFilter(z.astype(np.float32), 5, 0.1, 2.0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    manifest = json.loads((BASE / "da3_comparison/manifest.json").read_text())
    stems = manifest["test"]
    test = set((DATA / "test.txt").read_text().split())
    assert len(stems) == 27 and len(set(stems)) == 27 and set(stems) <= test

    model, transform = create_model_and_transforms(
        "depthpro2-s", device="cuda", precision=torch.float16
    )
    for stem in stems:
        image = cv2.imread(str(DATA / "images" / f"{stem}.jpg"))
        if image is None:
            raise ValueError(stem)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            prediction = model.infer(transform(rgb), f_px=None)
        depth = prediction["depth"].float().cpu().numpy()
        focal = float(torch.as_tensor(prediction["focallength_px"]).cpu())
        assert depth.shape == rgb.shape[:2]
        np.savez_compressed(OUT / f"{stem}.npz", depth_m=depth, focal_px=focal)
        print("inferred", stem, depth.shape, focal, flush=True)

    frames = {}
    for stem in stems:
        ref = grid(read_reference(DATA / "reference_depth" / f"{stem}.png"))
        with np.load(OUT / f"{stem}.npz") as p, np.load(PREV / f"{stem}.npz") as prior:
            raw = grid(p["depth_m"])
            depths = {
                "apple_raw": raw,
                "apple_bilateral": smooth(raw),
                "da3_pose_aligned": prior["da3_raw"] * SCALE,
                "mvsanywhere": prior["mvsa_raw"] * SCALE,
            }
        with np.load(PREV / f"{stem}_masks.npz") as masks:
            old = masks["common"].astype(bool)
        common = old.copy()
        for z in depths.values():
            common &= valid(z)
        np.savez_compressed(OUT / f"{stem}_masks.npz", common=common, prior_common=old)
        frames[stem] = {
            "reference_pixels": int(valid(ref).sum()),
            "prior_common_pixels": int(old.sum()),
            "common_pixels": int(common.sum()),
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
        print("scored", stem, flush=True)
    summary = {}
    for name in depths:
        arms = [f["arms"][name] for f in frames.values()]
        summary[name] = {
            key: float(np.mean([a[key] for a in arms]))
            for key in ("mean_abs_rel", "rmse_m", "delta_1_25", "coverage")
        }
    (OUT / "scores.json").write_text(
        json.dumps({"frames": frames, "summary_mean_frame": summary}, indent=2, allow_nan=False)
        + "\n"
    )
    weights = Path(os.environ["TORCH_HOME"]) / "hub/checkpoints"
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    source = Path(__import__("depth_pro_2").__file__).resolve().parents[2]
    provenance = {
        "source_commit": subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip(),
        "weights_sha256": {p.name: sha(p) for p in sorted(weights.glob("depthpro2-*.pt"))},
        "frames": {
            s: {
                "image_sha256": sha(DATA / "images" / f"{s}.jpg"),
                "reference_sha256": sha(DATA / "reference_depth" / f"{s}.png"),
                "previous_prediction_sha256": sha(PREV / f"{s}.npz"),
                "previous_mask_sha256": sha(PREV / f"{s}_masks.npz"),
            }
            for s in stems
        },
        "source": "https://github.com/apple-aiml-research/ml-depth-pro-2",
        "model": "depthpro2-s",
        "precision": "float16",
        "focal": "independently estimated per image",
        "previous_sfm_scale_m_per_unit": SCALE,
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def figure(stem, ref, depths, common):
    fig, ax = plt.subplots(2, 6, figsize=(21, 7), constrained_layout=True)
    rgb = cv2.cvtColor(cv2.imread(str(DATA / "images" / f"{stem}.jpg")), cv2.COLOR_BGR2RGB)
    ax[0, 0].imshow(rgb)
    ax[0, 0].set_title(stem + " RGB")
    ax[1, 0].axis("off")
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#999999")
    errmap = plt.get_cmap("magma").copy()
    errmap.set_bad("#999999")
    d = ax[0, 1].imshow(np.ma.masked_where(~valid(ref), ref), cmap=cmap, vmin=0, vmax=8)
    ax[0, 1].set_title("Faro reference")
    ax[1, 1].text(0.5, 0.5, "Gray: invalid or\noutside common mask", ha="center")
    ax[1, 1].axis("off")
    for col, (name, z) in enumerate(depths.items(), 2):
        ax[0, col].imshow(np.ma.masked_where(~valid(z), z), cmap=cmap, vmin=0, vmax=8)
        ax[0, col].set_title(name.replace("_", " "))
        e = ax[1, col].imshow(
            np.ma.masked_where(~common, abs(z - ref)), cmap=errmap, vmin=0, vmax=1
        )
        ax[1, col].set_title("Absolute error")
    for a in ax.flat:
        a.set_xticks([])
        a.set_yticks([])
    fig.colorbar(d, ax=list(ax[0, 1:]), label="Camera Z (m), clipped at 8")
    fig.colorbar(e, ax=list(ax[1, 2:]), label="Absolute error (m), clipped at 1")
    fig.savefig(OUT / f"{stem}_comparison.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
