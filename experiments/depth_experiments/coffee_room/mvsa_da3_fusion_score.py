"""Score all six cached fusion arms on the same native-grid support."""

import itertools
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate import intrinsics_for_grid, metrics, normals, read_reference, strata, valid
from mvsa_da3_fusion import DA3, DATA, GRID, OUT, to_grid, validate_output
from paths import protect_configured_inputs, require_absent

ARMS = tuple(f"{b}_{m}" for b in ("mvsa", "da3") for m in ("raw", "mono_first", "stereo_first"))


def depth_boundary(ref):
    good = valid(ref)
    edge = np.zeros(ref.shape, bool)
    for a, b in ((ref[:, 1:], ref[:, :-1]), (ref[1:, :], ref[:-1, :])):
        jump = valid(a) & valid(b) & (np.abs(a - b) > 0.1 * np.minimum(a, b))
        if a.shape[0] == ref.shape[0]:
            edge[:, 1:] |= jump
            edge[:, :-1] |= jump
        else:
            edge[1:, :] |= jump
            edge[:-1, :] |= jump
    return cv2.dilate((edge & good).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def visualize(stem, rgb, ref, depths, common):
    fig, axes = plt.subplots(2, 8, figsize=(25, 8), constrained_layout=True)
    axes[0, 0].imshow(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f"{stem} RGB")
    axes[1, 0].axis("off")
    depth_cmap = plt.get_cmap("viridis").copy()
    error_cmap = plt.get_cmap("magma").copy()
    depth_cmap.set_bad("#999999")
    error_cmap.set_bad("#999999")
    d = axes[0, 1].imshow(np.ma.masked_where(~valid(ref), ref), cmap=depth_cmap, vmin=0, vmax=8)
    axes[0, 1].set_title("Faro reference Z")
    axes[1, 1].text(0.5, 0.5, "Gray: invalid /\noutside common mask", ha="center", va="center")
    axes[1, 1].axis("off")
    for col, name in enumerate(ARMS, 2):
        z = depths[name]
        axes[0, col].imshow(np.ma.masked_where(~valid(z), z), cmap=depth_cmap, vmin=0, vmax=8)
        axes[0, col].set_title(name.replace("_", " "))
        e = axes[1, col].imshow(
            np.ma.masked_where(~common, np.abs(z - ref)), cmap=error_cmap, vmin=0, vmax=1
        )
        axes[1, col].set_title("Absolute error")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(d, ax=list(axes[0, 1:]), fraction=0.012, label="Camera Z (m), clipped at 8")
    fig.colorbar(e, ax=list(axes[1, 2:]), fraction=0.012, label="Absolute error (m), clipped at 1")
    fig.savefig(OUT / f"{stem}_comparison.png", dpi=120)
    plt.close(fig)


def main():
    cv2.setNumThreads(4)
    protect_configured_inputs(OUT)
    validate_output(OUT, DATA)
    manifest = json.loads((DA3 / "manifest.json").read_text())
    if any(Path(stem).name != stem or stem in ('.', '..') for stem in manifest['test']):
        raise ValueError('Invalid frame ID in DA3 manifest')
    scale = json.loads((OUT / 'provenance.json').read_text())['scale']['scale_m_per_unit']
    camera = json.loads((DATA / "transformations_colmap.json").read_text())
    frames = {}
    chosen = {manifest["test"][0], manifest["test"][len(manifest['test']) // 2], manifest["test"][-1]}
    outputs = [OUT / 'scores.json']
    outputs += [OUT / f'{stem}_masks.npz' for stem in manifest['test']]
    outputs += [OUT / f'{stem}_comparison.png' for stem in chosen]
    for path in outputs:
        require_absent(path)
    for stem in manifest["test"]:
        ref = to_grid(read_reference(DATA / "reference_depth" / f"{stem}.png"))
        rgb = cv2.resize(
            cv2.imread(str(DATA / "images" / f"{stem}.jpg")),
            GRID[::-1],
            interpolation=cv2.INTER_AREA,
        )
        with np.load(OUT / f"{stem}.npz") as data:
            depths = {arm: data[arm] * scale for arm in ARMS}
        common = valid(ref)
        for z in depths.values():
            common &= valid(z)
        regions = {
            "all": np.ones(GRID, bool),
            "textureless": strata(ref, rgb)["textureless_gradient_lt_20"],
            "depth_boundary": depth_boundary(ref),
        }
        rn, rm = normals(ref, intrinsics_for_grid(camera, GRID))
        n = {a: normals(z, intrinsics_for_grid(camera, GRID)) for a, z in depths.items()}
        support = cv2.erode(
            common.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
        ).astype(bool)
        normal_common = support & rm
        for _, mask in n.values():
            normal_common &= mask
        np.savez_compressed(
            OUT / f"{stem}_masks.npz",
            reference_valid=valid(ref),
            common=common,
            normal_common=normal_common,
            textureless=regions["textureless"],
            depth_boundary=regions["depth_boundary"],
        )
        frame = {
            "reference_pixels": int(valid(ref).sum()),
            "common_pixels": int(common.sum()),
            "normal_common_pixels": int(normal_common.sum()),
            "arms": {},
        }
        for arm, z in depths.items():
            angles = np.degrees(
                np.arccos(
                    np.clip(np.sum(n[arm][0][normal_common] * rn[normal_common], axis=-1), -1, 1)
                )
            )
            frame["arms"][arm] = {
                "coverage": float((valid(z) & valid(ref)).sum() / valid(ref).sum()),
                "regions": {key: metrics(z, ref, common & mask) for key, mask in regions.items()},
                "normal_mean_deg": float(angles.mean()) if angles.size else None,
                "normal_median_deg": float(np.median(angles)) if angles.size else None,
            }
        frames[stem] = frame
        if stem in chosen:
            visualize(stem, rgb, ref, depths, common)
        print("score", stem, flush=True)
    summary = {}
    for arm in ARMS:
        records = [f["arms"][arm] for f in frames.values()]
        summary[arm] = {
            "mean_frame_absrel": float(
                np.mean([r["regions"]["all"]["mean_abs_rel"] for r in records])
            ),
            "median_frame_absrel": float(
                np.median([r["regions"]["all"]["mean_abs_rel"] for r in records])
            ),
            "median_frame_rmse_m": float(
                np.median([r["regions"]["all"]["rmse_m"] for r in records])
            ),
            "median_frame_normal_deg": float(np.median([r["normal_median_deg"] for r in records])),
            "median_coverage": float(np.median([r["coverage"] for r in records])),
        }
    paired = {}
    for left, right in itertools.combinations(ARMS, 2):
        diff = np.array(
            [
                f["arms"][left]["regions"]["all"]["mean_abs_rel"]
                - f["arms"][right]["regions"]["all"]["mean_abs_rel"]
                for f in frames.values()
            ]
        )
        paired[f"{left} vs {right}"] = {
            "wins": int((diff < 0).sum()),
            "losses": int((diff > 0).sum()),
            "ties": int((diff == 0).sum()),
            "median_difference": float(np.median(diff)),
        }
    (OUT / "scores.json").write_text(
        json.dumps(
            {"frames": frames, "summary": summary, "paired": paired}, indent=2, allow_nan=False
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
