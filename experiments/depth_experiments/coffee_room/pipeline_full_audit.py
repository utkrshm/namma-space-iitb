"""Audit existing full-run artifacts without changing the original runs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pycolmap
from paths import configured

DATA = configured("EVAL_DATA")
BASE = configured("EVAL_OUT")
DEST = BASE / "full_runs/audit_20261120"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    supplied = json.loads((DATA / "transformations_colmap.json").read_text())
    poses = {
        Path(f["file_path"]).name: np.asarray(f["transform_matrix"]) for f in supplied["frames"]
    }
    model = pycolmap.Reconstruction(BASE / "pose_conditioned/triangulated")
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    errors, positive, total = [], 0, 0
    for image in model.images.values():
        if not image.has_pose:
            continue
        w2c = np.eye(4)
        w2c[:3] = image.cam_from_world().matrix()
        errors.append(float(np.max(np.abs(np.linalg.inv(w2c) - poses[image.name] @ flip))))
        for point in image.points2D:
            if point.has_point3D():
                xyz = model.points3D[point.point3D_id].xyz
                positive += int((w2c[:3, :3] @ xyz + w2c[:3, 3])[2] > 0)
                total += 1
    assert len(errors) == 353 and max(errors) < 1e-5 and total and positive == total

    test = set((DATA / "test.txt").read_text().split())
    references = {p.stem for p in (DATA / "reference_depth").glob("frame_*.png")}
    images = sorted((DATA / "images").glob("frame_*.jpg"))
    assert len(test) == 38 and len(images) == 391 and len(test & references) == 35
    tracks = {}
    for track in ("supplied", "exhaustive"):
        root = BASE / "full_runs" / track
        calibration = json.loads((root / "shared_scale.json").read_text())
        assert not test.intersection(calibration["train_frame_ids"])
        arms = {}
        for directory in sorted((root / "predictions").iterdir()):
            if not directory.is_dir():
                continue
            paths = sorted(directory.glob("frame_*.npy"))
            counts = {"files": len(paths), "reference_test_files": 0, "reference_test_nonempty": 0}
            for path in paths:
                if path.stem not in test & references:
                    continue
                depth = np.load(path, allow_pickle=False)
                assert depth.ndim == 2 and np.isfinite(depth).all() and (depth >= 0).all()
                counts["reference_test_files"] += 1
                counts["reference_test_nonempty"] += int((depth > 0).any())
                counts.setdefault("grids_hw", set()).add(tuple(depth.shape))
            counts["grids_hw"] = sorted(map(list, counts.get("grids_hw", set())))
            if directory.is_symlink():
                counts["symlink_target"] = str(directory.resolve())
            arms[directory.name] = counts
        tracks[track] = {
            "arms": arms,
            "scale_m_per_unit": calibration["scale_m_per_unit"],
            "calibration_frames": len(calibration["train_frame_ids"]),
        }

    sources = images + sorted((DATA / "reference_depth").glob("frame_*.png"))
    sources += [DATA / "test.txt", DATA / "transformations_colmap.json"]
    sources += sorted(Path(__file__).parent.glob("pipeline*.py"))
    sources += [Path(__file__).parent / "evaluate.py"]
    hashes = {str(p): sha256(p) for p in sources}
    result = {
        "purpose": "Read-only audit of prior full runs, not a new inference run.",
        "pose_audit": {
            "frames": len(errors),
            "max_c2w_matrix_difference": max(errors),
            "positive_z_observations": positive,
            "total_triangulated_observations": total,
            "conversion": "OpenGL camera-to-world @ diag(1,-1,-1,1) -> OpenCV camera-to-world",
        },
        "test_ids": sorted(test),
        "test_ids_without_reference": sorted(test - references),
        "tracks": tracks,
        "cautions": [
            "Supplied-pose geometry is transductive and uses externally supplied reference cameras.",
            "Both prior runs symlink metric_mono to the shared baseline; pipeline_mvsa.py writes manifest.json through that link. Baseline metadata was therefore overwritten; the map files are shared, not independently generated run artifacts.",
            "Source hashes are observed at audit time, not recorded at inference time; they cannot prove historical identity.",
            "The prediction evaluation uses nearest-neighbour resize for every arm, including metric mono; the metric mono manifest claims bilinear and is incorrect.",
            "A file may have no positive pixels; count nonempty maps rather than files for evaluation.",
        ],
        "sha256_at_audit_time": hashes,
    }
    DEST.mkdir(parents=False, exist_ok=False)
    (DEST / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "sha256_at_audit_time"}, indent=2))
    print("source files hashed:", len(hashes), "audit:", DEST / "audit.json")


if __name__ == "__main__":
    main()
