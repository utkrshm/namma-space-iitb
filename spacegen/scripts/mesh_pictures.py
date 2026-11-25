"""Pictures of a `splat_mesh.py` output folder, for checking the mesh by eye.

    python scripts/mesh_pictures.py MESH_DIR [--z-band 1.9 2.3] [--out FILE.png]

Panels (floor frame, metres, x right, y up): (1) vertices from above, colour = height;
(2) a horizontal slice of wall vertices in ``--z-band`` with each vertex's normal facing
(the side the free space is on), to see doubled walls; (3) heights of up-facing vertices
below 0.3 m (the floor should be one spike at 0); (4) a vertical section through the
middle of the mesh; (5) ``nav_overlay.png`` when present.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mesh_dir", type=Path)
    parser.add_argument("--z-band", type=float, nargs=2, default=(1.9, 2.3))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    mesh = trimesh.load(args.mesh_dir / "mesh.ply", process=False)
    v = np.asarray(mesh.vertices)
    n = np.asarray(mesh.vertex_normals)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(v), min(len(v), 300_000), replace=False)
    overlay = args.mesh_dir / "nav_overlay.png"

    fig, axes = plt.subplots(1, 5 if overlay.exists() else 4, figsize=(30, 7))
    order = pick[np.argsort(v[pick, 2])]
    axes[0].scatter(
        v[order, 0], v[order, 1], c=v[order, 2], s=0.2, cmap="viridis", vmin=0, vmax=2.8
    )
    axes[0].set_title("from above, colour = height (0–2.8 m)")

    lo, hi = args.z_band
    band = (v[:, 2] >= lo) & (v[:, 2] <= hi) & (np.abs(n[:, 2]) < 0.3)
    axes[1].quiver(
        v[band, 0],
        v[band, 1],
        n[band, 0],
        n[band, 1],
        angles="xy",
        scale=60,
        width=0.0015,
        color="k",
    )
    axes[1].scatter(v[band, 0], v[band, 1], s=0.3, c="tab:red")
    axes[1].set_title(f"wall vertices {lo}–{hi} m with normals (towards free space)")

    up = (n[:, 2] > 0.9) & (v[:, 2] < 0.3)
    axes[2].hist(v[up, 2], bins=np.arange(-0.1, 0.3, 0.005))
    axes[2].set_title("height of up-facing vertices below 0.3 m")
    axes[2].set_xlabel("z (m)")

    mid = np.median(v[:, 1])
    cut = np.abs(v[:, 1] - mid) < 0.02
    axes[3].scatter(v[cut, 0], v[cut, 2], s=0.5, c=n[cut, 2], cmap="coolwarm", vmin=-1, vmax=1)
    axes[3].set_title(f"vertical section y = {mid:.2f} ± 0.02 m, colour = normal z")

    for ax in axes[[0, 1, 3]]:
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    if overlay.exists():
        axes[4].imshow(plt.imread(overlay))
        axes[4].set_title("walkable: both green, depth grid only red, mesh only blue")
        axes[4].axis("off")
    fig.tight_layout()
    out = args.out or args.mesh_dir.with_name(args.mesh_dir.name + "_pictures.png")
    fig.savefig(out, dpi=80)
    print(out)


if __name__ == "__main__":
    main()
