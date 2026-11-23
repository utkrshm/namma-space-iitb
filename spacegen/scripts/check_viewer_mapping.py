"""Check, on a real capture, how a floor-frame point maps into the web viewer's space.

    uv run python scripts/check_viewer_mapping.py RUN --nav DIR --pois DIR --out FILE.json
        [--web-viewer DIR]

RUN is a run folder with ``splat/{scene.ply, cameras.json}``, ``scene_frame.json`` and the
nav grid (``--nav``). The chain checked is floor --(grid.json world_to_floor)--> SfM world
--(viewer_from_world of ``web-viewer/tools/build_scene.py``)--> viewer. It reports:

1. the matrix of ``spacegen.viewer_export.viewer_from_world_builder`` against the one the
   viewer's own ``build_scene`` functions give (needs ``--web-viewer``; the folder is only read);
2. every splat camera: floor position (grid.json transform) against the camera path the grid was
   built from, then floor -> viewer by ``navkit.js`` (run under Node) against the viewer's own
   ``viewer_poses``;
3. camera height in floor metres and in viewer units, and a similarity fit floor (x, y) -> viewer
   (x, z): scale, rotation, reflection and residual;
4. the splat itself: the density of opaque Gaussians between 0.3 and 1.3 m above the floor, put
   into the grid through grid.json, against the grid's obstacle layer, with the same transform
   shifted, rotated or mirrored as controls.

Writes only ``--out``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from spacegen.navmap import load_navgrid
from spacegen.viewer_export import build_bundle, read_ply_plan_points, viewer_from_world_builder

KIT = Path(__file__).resolve().parent.parent / "viewer_kit"
DRIVER = Path(__file__).resolve().parent.parent / "tests" / "viewer_kit_driver.mjs"


def camera_centres(cameras: list[dict]) -> np.ndarray:
    out = []
    for cam in cameras:
        w2c = np.array(cam["world_to_camera"], float)
        out.append(-w2c[:3, :3].T @ w2c[:3, 3])
    return np.array(out)


def viewer_builder_functions(web_viewer: Path):
    """Import the viewer's ``tools.build_scene`` without writing into its folder."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(web_viewer))
    try:
        return importlib.import_module("tools.build_scene")
    finally:
        sys.path.remove(str(web_viewer))


def similarity_fit(src: np.ndarray, dst: np.ndarray) -> dict:
    """Least-squares scale, rotation, optional reflection and translation src -> dst (2D)."""
    best = None
    for reflect in (False, True):
        s = src * [1, -1] if reflect else src
        sm, dm = s.mean(0), dst.mean(0)
        u, sig, vt = np.linalg.svd((dst - dm).T @ (s - sm))
        d = np.sign(np.linalg.det(u @ vt))
        rot = u @ np.diag([1, d]) @ vt
        scale = (sig * [1, d]).sum() / ((s - sm) ** 2).sum()
        fitted = scale * (s - sm) @ rot.T + dm
        rms = float(np.sqrt(((fitted - dst) ** 2).sum(1).mean()))
        angle = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
        if best is None or rms < best["rms"]:
            best = {"reflect": reflect, "scale": float(scale), "rotation_deg": angle, "rms": rms}
    return best


def density_correlation(grid, floor_xy: np.ndarray) -> float:
    """Pearson correlation of the (blurred) point density with the obstacle layer."""
    iy = np.floor((floor_xy[:, 1] - grid.origin_xy[1]) / grid.cell).astype(int)
    ix = np.floor((floor_xy[:, 0] - grid.origin_xy[0]) / grid.cell).astype(int)
    h, w = grid.shape
    ok = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
    density = np.zeros(grid.shape)
    np.add.at(density, (iy[ok], ix[ok]), 1.0)
    density = ndimage.gaussian_filter(density, 2.0)
    obstacle = ndimage.gaussian_filter(grid.layers["obstacle"].astype(float), 2.0)
    return float(np.corrcoef(density.ravel(), obstacle.ravel())[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--nav", type=Path, required=True)
    parser.add_argument("--pois", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--web-viewer", type=Path, default=None)
    args = parser.parse_args()

    grid = load_navgrid(args.nav)
    frame = json.loads((args.run / "scene_frame.json").read_text())
    cameras = json.loads((args.run / "splat" / "cameras.json").read_text())["cameras"]
    xyz, opacity = read_ply_plan_points(args.run / "splat" / "scene.ply")
    report: dict = {"run": str(args.run), "cameras": len(cameras), "gaussians": len(xyz)}

    matrix = viewer_from_world_builder(frame, xyz, opacity)
    builder_poses = None
    if args.web_viewer:
        build = viewer_builder_functions(args.web_viewer)
        points = build.read_splat_points(args.run / "splat" / "scene.ply")
        # The viewer's builder needs a timestamp for every camera; frames added by reslicing
        # have none in frames.json, and times play no part in the geometry checked here.
        frames = json.loads((args.run / "frames" / "frames.json").read_text())["frames"]
        known = {f["name"] for f in frames}
        extra = [{"name": c["name"], "timestamp_s": 0.0} for c in cameras if c["name"] not in known]
        timed = args.out.with_suffix(".frames.json")
        timed.write_text(json.dumps({"frames": frames + extra}))
        report["cameras_without_timestamp_in_frames_json"] = len(extra)
        scene = {
            "scene_frame": "scene_frame.json",
            "cameras": "splat/cameras.json",
            "frames": str(timed),
            "timestamps": "frames_json",
        }
        poses = build.load_poses(scene, args.run)
        timed.unlink()
        theirs_frame = build.load_scene_frame(scene, args.run, poses, points)
        theirs = build.viewer_from_world(theirs_frame)
        report["matrix_difference_vs_web_viewer_code"] = float(np.abs(theirs - matrix).max())
        builder_poses = {p["name"]: p["p"] for p in build.viewer_poses(poses, theirs_frame, theirs)}
        report["web_viewer_camera_height_world_units"] = float(theirs_frame["camera_height"])
    report["viewer_from_world"] = matrix.flatten().tolist()

    # Cameras: floor frame from grid.json, compared with the path the grid was built from.
    centres = camera_centres(cameras)
    floor = np.array([grid.to_floor(c) for c in centres])
    path = np.asarray(grid.camera_path_xy)
    nearest = np.array([np.linalg.norm(path - f[:2], axis=1).min() for f in floor])
    report["camera_floor_height_m"] = {
        "median": float(np.median(floor[:, 2])),
        "p5": float(np.percentile(floor[:, 2], 5)),
        "p95": float(np.percentile(floor[:, 2], 95)),
    }
    report["camera_to_grid_path_m"] = {
        "median": float(np.median(nearest)),
        "max": float(nearest.max()),
    }

    # The kit under Node: floor -> viewer for every camera.
    contract = json.loads((args.pois / "pois.json").read_text())
    bundle = build_bundle(args.run.name, grid, contract, matrix.flatten().tolist(), "builder")
    scratch = args.out.with_suffix(".bundle.json")
    scratch.write_text(json.dumps(bundle))
    spec = args.out.with_suffix(".spec.json")
    spec.write_text(json.dumps({"bundle": str(scratch), "frames": floor.tolist()}))
    done = subprocess.run(
        ["node", str(DRIVER), str(spec)], capture_output=True, text=True, check=True
    )
    kit_viewer = np.array([f["viewer"] for f in json.loads(done.stdout)["frames"]])
    scratch.unlink()
    spec.unlink()
    expected = np.array([matrix[:3, :3] @ c + matrix[:3, 3] for c in centres])
    report["kit_vs_matrix_viewer_max_error"] = float(np.abs(kit_viewer - expected).max())
    if builder_poses is not None:
        theirs_p = np.array([builder_poses[c["name"]] for c in cameras])
        report["kit_vs_web_viewer_pose_max_error"] = float(np.abs(kit_viewer - theirs_p).max())
    report["camera_viewer_height"] = {
        "median": float(np.median(kit_viewer[:, 1])),
        "metres_per_viewer_unit": float(np.median(floor[:, 2]) / np.median(kit_viewer[:, 1])),
    }
    report["plan_fit_floor_xy_to_viewer_xz"] = similarity_fit(floor[:, :2], kit_viewer[:, [0, 2]])

    # The splat in the grid.
    solid = opacity > 0.5
    pts = np.array([grid.to_floor(p) for p in xyz[solid][::3]])
    band = pts[(pts[:, 2] > 0.3) & (pts[:, 2] < 1.3)][:, :2]
    controls = {"as_is": band}
    for name, shift in {"shift_0.5m": (0.5, 0.0), "shift_1.0m": (0.0, 1.0)}.items():
        controls[name] = band + shift
    angle = np.radians(10)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    centre = band.mean(0)
    controls["rotate_10deg"] = (band - centre) @ rot.T + centre
    controls["mirror_y"] = band * [1, -1]
    report["gaussian_band_vs_obstacle_correlation"] = {
        k: density_correlation(grid, v) for k, v in controls.items()
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "viewer_from_world"}, indent=1))


if __name__ == "__main__":
    main()
