"""Run the production splat mesh script while retaining its complete fused TSDF.

This wrapper delegates rendering, TSDF fusion, extraction, and all mesh exports to
``namma-r2/spacegen/scripts/splat_mesh.py``. It intercepts the real fusion result
before that script releases it and stores every voxel, including unobserved voxels.
The compressed archive is lossless; it is not a surface-only reconstruction.

Volume contract (``--out/volume.npz``): ``tsdf`` and ``weight`` have the original
fusion dtype and XYZ box shape. ``volume.json`` records their layout, box origin,
voxel size, frame transform, source paths, and source-script Git revision. TSDF
values at zero weight are retained exactly as returned by ``fuse_tsdf`` and must
be interpreted as unknown, not as observed free space.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

DEFAULT_SCRIPT = Path("/home/utkarsh/namma-r2/spacegen/scripts/splat_mesh.py")
CACHED_GSPLAT = Path(__file__).resolve().parents[1] / "mirror-seg-n-depth/splat-adapter/cached_gsplat.py"


def ensure_cached_gsplat():
    """Load the training process's cached extension before importing Spacegen."""
    if not CACHED_GSPLAT.is_file():
        raise FileNotFoundError(f"cached gsplat loader not found: {CACHED_GSPLAT}")
    spec = importlib.util.spec_from_file_location("new_home_cached_gsplat", CACHED_GSPLAT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load cached gsplat loader: {CACHED_GSPLAT}")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    result = loader.ensure_extension()
    print(f"gsplat extension: {json.dumps(result, sort_keys=True)}")
    return result


def as_numpy(array):
    """Copy a NumPy or torch fusion result to a host NumPy array."""
    if hasattr(array, "detach"):
        array = array.detach()
    if hasattr(array, "cpu"):
        array = array.cpu()
    if hasattr(array, "numpy"):
        array = array.numpy()
    return np.asarray(array)


def source_revision(script: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(script.parent.parent), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Persist the complete TSDF and weights, then run production mesh extraction."
    )
    parser.add_argument("--script", type=Path, default=DEFAULT_SCRIPT)
    args, script_args = parser.parse_known_args()
    script = args.script.resolve()
    if not script.is_file():
        parser.error(f"production mesh script not found: {script}")
    if not script_args or script_args[0].startswith("-"):
        parser.error("expected production script arguments, starting with RUN")

    # Read output location without changing or consuming the production CLI arguments.
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("run", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--frame", type=Path)
    cli.add_argument("--splat", type=Path)
    known, _ = cli.parse_known_args(script_args)
    run = known.run.resolve()
    output = (known.out or run / "mesh").resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame_path = (known.frame or run / "scene_frame.json").resolve()
    frame = json.loads(frame_path.read_text())

    # Ensure the same-process torch extension is populated before production imports gsplat.
    ensure_cached_gsplat()
    mesh_api = importlib.import_module("spacegen.mesh")
    from spacegen.mesh import FloorTransform
    from spacegen.scene_frame import SceneFrame

    transform = FloorTransform.from_frame(SceneFrame.load(frame_path))
    original_fuse = mesh_api.fuse_tsdf

    def persist_then_fuse(views, transform, box, truncation, device):
        tsdf, weight = original_fuse(views, transform, box, truncation, device)
        # Compressed NPZ retains the full arrays (including all unknown weights).
        # NumPy performs host conversion before writing, avoiding GPU-backed archives.
        host_tsdf = as_numpy(tsdf)
        host_weight = as_numpy(weight)
        np.savez_compressed(output / "volume.npz", tsdf=host_tsdf, weight=host_weight)
        metadata = {
            "format": "compressed NumPy NPZ; lossless arrays",
            "arrays": {
                "tsdf": {"shape_xyz": list(host_tsdf.shape), "dtype": str(host_tsdf.dtype)},
                "weight": {"shape_xyz": list(host_weight.shape), "dtype": str(host_weight.dtype)},
            },
            "box": {
                "origin_xyz_m": as_numpy(box.low).tolist(),
                "voxel_m": float(box.voxel),
                "shape_xyz": list(box.shape),
            },
            "unknown_voxels": "weight == 0; TSDF values are retained but must not be interpreted as observations",
            "frame": frame,
            "world_to_floor": {
                "rotation": transform.rotation.tolist(),
                "origin": transform.origin.tolist(),
                "metres_per_unit": transform.mpu,
            },
            "frame_file": str(frame_path),
            "source_splat": str((known.splat or run / "splat").resolve()),
            "source_script": str(script),
            "source_script_git_revision": source_revision(script),
        }
        (output / "volume.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"saved full volume: {output / 'volume.npz'} ({host_tsdf.shape}, {host_tsdf.dtype})")
        return tsdf, weight

    mesh_api.fuse_tsdf = persist_then_fuse
    try:
        sys.argv = [str(script), *map(str, script_args)]
        runpy.run_path(str(script), run_name="__main__")
    finally:
        mesh_api.fuse_tsdf = original_fuse


if __name__ == "__main__":
    main()
