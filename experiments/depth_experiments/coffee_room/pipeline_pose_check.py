"""Audit independent COLMAP poses against provided cameras, without changing them.

Fit one proper similarity on non-test camera centres, then report centre and
orientation errors separately for train and test. This diagnostic is not used by
any depth model, pose conditioning, or depth scale calibration.
"""

import json
from pathlib import Path

import numpy as np
import pycolmap
from paths import configured, require_absent

DATA = configured("EVAL_DATA")
OUT = configured("EVAL_OUT")


def main():
    require_absent(OUT / "full_runs/exhaustive/pose_audit.json")
    model = pycolmap.Reconstruction(OUT / "pose_conditioned/independent_exhaustive/0")
    supplied = json.loads((DATA / "transformations_colmap.json").read_text())
    truth = {
        Path(f["file_path"]).name: np.asarray(f["transform_matrix"]) @ np.diag([1, -1, -1, 1])
        for f in supplied["frames"]
    }
    test = set((DATA / "test.txt").read_text().split())
    images = [im for im in model.images.values() if im.has_pose and im.name in truth]
    x = np.stack([im.projection_center() for im in images])
    y = np.stack([truth[im.name][:3, 3] for im in images])
    is_test = np.array([Path(im.name).stem in test for im in images])
    a, b = x[~is_test], y[~is_test]
    am, bm = a.mean(0), b.mean(0)
    u, singular, vt = np.linalg.svd((b - bm).T @ (a - am) / len(a))
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(sign) @ vt
    scale = float((singular * sign).sum() / np.mean(np.sum((a - am) ** 2, axis=1)))
    translation = bm - scale * rotation @ am
    errors = np.linalg.norm((scale * (rotation @ x.T)).T + translation - y, axis=1)
    angles = []
    for im in images:
        c2w = np.linalg.inv(np.vstack((im.cam_from_world().matrix(), [0, 0, 0, 1])))
        relative = truth[im.name][:3, :3].T @ rotation @ c2w[:3, :3]
        angles.append(float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))))
    angles = np.array(angles)

    def summary(mask):
        return {
            "frames": int(mask.sum()),
            "centre_median_dataset_units": float(np.median(errors[mask])),
            "centre_p90_dataset_units": float(np.quantile(errors[mask], 0.9)),
            "orientation_median_deg": float(np.median(angles[mask])),
            "orientation_p90_deg": float(np.quantile(angles[mask], 0.9)),
        }

    result = {
        "fit": "proper 7-DoF similarity of independent camera centres to supplied camera centres, train IDs only",
        "not_used_for_predictions": True,
        "scale_dataset_units_per_sfm_unit": scale,
        "train": summary(~is_test),
        "test": summary(is_test),
    }
    (OUT / "full_runs/exhaustive/pose_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
