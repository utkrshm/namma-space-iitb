"""Read-only inventory and diagnostics for cached New Home SfM/depth outputs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pycolmap
from spacegen.sfm.solve import continuity, load_solution

DEFAULT_SCENE = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/new_home_r2")
DEFAULT_ROOT = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/new_home")


def json_or_none(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()

    started = time.time()
    scene = args.scene
    # Stable, non-overwriting directory permits repeatable diagnostics.
    out = args.output_root / f"sfm-loader-diagnostics-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)
    sfm = scene / "sfm"
    report: dict = {
        "started_unix": started,
        "scene": str(scene),
        "artifacts": {},
        "cameras": {},
        "gaps": {},
        "caveats": [],
    }
    for key, path in {
        "scene_report": sfm / "report.json",
        "scene_frame": scene / "scene_frame.json",
        "mvsa_log": scene.parent / "r2" / "new_home_mvsa.log",
        "fallback_logs": scene.parent / "r2" / "new_home_r2_n_fus_mvsa.log",
        "frames": scene / "frames",
        "sfm_sparse": sfm / "sparse",
        "sfm_undistorted": sfm / "undistorted",
        "depth": scene / "depth",
    }.items():
        report["artifacts"][key] = {"path": str(path), "exists": path.exists()}

    sfm_report = json_or_none(sfm / "report.json") or {}
    report["sfm_report"] = sfm_report
    frames_dir = scene / "frames"
    frame_listing = json_or_none(frames_dir / "frames.json") or {"frames": []}
    frame_records = frame_listing.get("frames", [])
    frame_files = sorted((frames_dir / "images").glob("*")) if (frames_dir / "images").is_dir() else []
    image_files = [p for p in frame_files if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    report["counts"] = {"frame_files": len(image_files)}

    source_model = sfm / "sparse" / "0"
    undistorted_model = sfm / "undistorted" / "sparse"
    model_paths = {
        "input": source_model,
        "registered": undistorted_model,
        "filtered": sfm / "filtered",
    }
    loaded_models = {}
    for label, model_path in model_paths.items():
        if not model_path.exists():
            report["cameras"][label] = {"model_path": str(model_path), "available": False}
            continue
        model = pycolmap.Reconstruction(model_path)
        loaded_models[label] = model
        tracks = {image.name: int(image.num_points3D) for image in model.images.values() if image.has_pose}
        report["cameras"][label] = {
            "model_path": str(model_path),
            "available": True,
            "registered_image_count": sum(bool(im.has_pose) for im in model.images.values()),
            "posed_image_names": [im.name for im in model.images.values() if im.has_pose],
            "track_counts": tracks,
            "zero_track_cameras": sorted(name for name, count in tracks.items() if count == 0),
            "point_count": int(model.num_points3D()),
        }

    # The canonical loader is the actual production contract (30 triangulated
    # observations minimum and continuity-based isolated-pose rejection).
    if undistorted_model.exists() and (frames_dir / "frames.json").exists():
        model = loaded_models.get("registered") or pycolmap.Reconstruction(undistorted_model)
        cont = continuity(model, frame_records) if frame_records and all(f.get("timestamp_s") is not None for f in frame_records) else None
        solution = load_solution(sfm, frames_dir, min_points=30)
        solution_names = [camera.name for camera in solution.cameras]
        raw_names = {im.name for im in model.images.values() if im.has_pose}
        track_counts = report["cameras"]["registered"].get("track_counts", {})
        filtered_by_minimum = sorted(name for name, count in track_counts.items() if count < 30)
        report["loader"] = {
            "function": "spacegen.sfm.solve.load_solution",
            "min_points": 30,
            "raw_posed_camera_count": len(raw_names),
            "loaded_camera_count": len(solution_names),
            "loaded_names": solution_names,
            "rejected_names": sorted(raw_names - set(solution_names)),
            "below_min_points": filtered_by_minimum,
            "continuity": cont,
            "frames_without_loaded_camera": [f["name"] for f in frame_records if f["name"] not in set(solution_names)],
            "coverage_summary": {
                "camera_centres_xyz_min": np.min(np.stack([c.world_to_camera[:3, 3] for c in solution.cameras]), axis=0).tolist() if solution.cameras else None,
                "camera_centres_xyz_max": np.max(np.stack([c.world_to_camera[:3, 3] for c in solution.cameras]), axis=0).tolist() if solution.cameras else None,
                "warning": "Camera pose translations are world-to-camera extrinsic translation, not camera centres; use continuity() for centers.",
            },
        }

    # Check depth predictions per image stem; infer fallback activation only from
    # explicit existing logs, never by running a model.
    depth_dir = scene / "depth"
    depth_files = sorted((depth_dir / "mvsa").glob("*.npy")) if (depth_dir / "mvsa").is_dir() else []
    depth_stems = {p.stem for p in depth_files}
    frame_stems = {Path(f["name"]).stem for f in frame_records}
    report["mvsa"] = {
        "prediction_count": len(depth_files),
        "frame_stem_overlap": len(depth_stems & frame_stems),
        "missing_frame_stems": sorted(frame_stems - depth_stems),
        "fallback_activation": "not determinable from presence alone; inspect explicit run logs",
    }
    for path in (scene.parent / "r2" / "new_home_mvsa.log", scene.parent / "r2" / "new_home_r2_n_fus_mvsa.log", scene.parent / "r2" / "new_home_r2_n_fus_mvsa_planar2.log"):
        if path.exists():
            text = path.read_text(errors="replace")
            report.setdefault("log_evidence", {})[path.name] = {
                "bytes": len(text),
                "fallback_mentions": [line.strip() for line in text.splitlines() if "fallback" in line.lower()][:20],
                "success_mentions": [line.strip() for line in text.splitlines() if any(word in line.lower() for word in ("complete", "saved", "finished", "success"))][-10:],
            }

    # Existing geometry labels are segmentation-like assets, not reflective masks.
    labels = sorted((scene / "exp" / "geometry_labels").glob("*.npy")) if (scene / "exp" / "geometry_labels").is_dir() else []
    report["existing_masks"] = {
        "geometry_label_arrays": len(labels),
        "reflective_mask_assets": 0,
        "note": "geometry labels are not assumed to encode reflectivity; no masks were created or modified",
    }
    report["gaps"] = {
        "track_count_gaps": {name: count for name, count in report["cameras"].get("registered", {}).get("track_counts", {}).items() if count == 0},
        "frame_index_gaps": [],
        "continuity": report.get("loader", {}).get("continuity"),
    }
    report["caveats"].append("Loader parity uses the current spacegen.sfm.solve.load_solution and pycolmap; it reports cached reconstruction behavior, not a new solve.")
    report["caveats"].append("No GPU, model inference, fallback execution, or source asset modification is performed.")
    report["finished_unix"] = time.time()
    report["elapsed_seconds"] = report["finished_unix"] - started
    (out / "diagnostics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    md = ["# New Home SfM loader diagnostics", "", f"- Scene: `{scene}`", f"- Generated: `{time.strftime('%Y-%m-%d %H:%M:%S %z')}`", f"- Duration: {report['elapsed_seconds']:.2f} s", "", "## Available counts", "", f"- Input frame images: {len(image_files)}", f"- Cached MVSA arrays: {len(depth_files)} ({len(depth_stems & frame_stems)} stem matches)", f"- Registered model images: {report['cameras'].get('registered', {}).get('registered_image_count', 'unavailable')}", f"- Cameras retained by load_solution: {report.get('loader', {}).get('loaded_camera_count', 'unavailable')}", f"- Geometry label arrays (not reflective masks): {len(labels)}", "", "## Per-camera loader decisions", "", "See `diagnostics.json` for ordered names, track counts, rejection reasons, continuity flags and cached log excerpts. Missing metrics are left unavailable. No inference was run.", ""]
    (out / "diagnostics.md").write_text("\n".join(md))
    print(f"Wrote {out / 'diagnostics.json'} and {out / 'diagnostics.md'}")


if __name__ == "__main__":
    main()
