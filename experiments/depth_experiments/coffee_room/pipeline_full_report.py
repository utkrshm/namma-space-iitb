"""Finalize provenance and representative visual checks for full-run tracks."""

import json

import cv2
import numpy as np
from evaluate import read_prediction, read_reference, save_visual
from paths import configured, require_absent

DATA = configured("EVAL_DATA")
BASE = configured("EVAL_OUT")


def main():
    for track in ('supplied', 'exhaustive'):
        manifest_path = BASE / 'full_runs' / track / 'prediction_manifest.json'
        if 'evaluation' in json.loads(manifest_path.read_text()):
            raise FileExistsError(f'Already finalized: {manifest_path}')
    require_absent(BASE / 'full_runs/supplied/evaluation/frame_00136_methods.png')
    baseline = json.loads((BASE / "prediction_manifest.json").read_text())
    for track in ("supplied", "exhaustive"):
        out = BASE / "full_runs" / track
        path = out / "prediction_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["arms"]["metric_mono"] = baseline["arms"]["metric_mono"]
        job = np.load(out / "depth/mvsa_job.npz")
        stems = set(map(str, job["stems"]))
        fits = json.loads((out / "intermediates/sfm_component_depth/alignment.json").read_text())
        manifest["track"] = track
        manifest["camera_provenance"] = (
            "Dataset-provided COLMAP camera poses, OpenGL C2W converted to OpenCV; "
            "real exhaustive SIFT tracks triangulated with fixed cameras. The Faro "
            "reference is rendered using these cameras, so this is pose-conditioned."
            if track == "supplied"
            else "Independent exhaustive SIFT matching and incremental COLMAP, fixed dataset intrinsics; "
            "all images including test images used in SfM. No supplied camera poses used."
        )
        manifest["frames_without_accepted_mono_fit"] = sorted(stems - set(fits))
        manifest["shared_evaluation_scale"] = json.loads((out / "shared_scale.json").read_text())
        manifest["evaluation"] = (
            "Nearest-neighbour resize for all predictions; own-valid and common-all masks; one scale for all SfM arms; see evaluation/report.json."
        )
        manifest["limitations"] = [
            "Transductive: test images participate in feature matching and SfM.",
            "No reference depths used in prediction; training Faro depths used for a shared evaluation scale.",
            "Fitted mono and fusion outputs absent when production SfM-fit quality checks reject an image.",
        ]
        for arm, entry in manifest["arms"].items():
            if arm == "metric_mono":
                continue
            entry["evaluator_resize"] = "nearest neighbour to original 994x738 reference grid"
            entry["warning"] = (
                "All 353 supplied dataset poses, not an independent reconstruction. "
                if track == "supplied"
                else "Largest independent 296-image component only. "
            ) + "One shared scale fitted on training reference depths is used for evaluation."
        path.write_text(json.dumps(manifest, indent=2) + "\n")

        if track == "supplied":
            frame = "frame_00136"
            ref = read_reference(DATA / "reference_depth" / f"{frame}.png")
            rgb = cv2.imread(str(DATA / "images" / f"{frame}.jpg"))
            scale = manifest["shared_evaluation_scale"]["scale_m_per_unit"]
            arms = ("raw_mvsanywhere", "own_mvs", "mono_first_metric", "stereo_first_metric")
            predictions = {
                arm: read_prediction(out / "predictions" / arm / f"{frame}.npy", ref.shape) * scale
                for arm in arms
            }
            save_visual(
                out / "evaluation" / f"{frame}_methods.png", rgb, ref, predictions, 8.0, 2.0
            )
        print(
            track,
            len(stems),
            "frames,",
            len(fits),
            "accepted fits,",
            len(manifest["frames_without_accepted_mono_fit"]),
            "without",
        )


if __name__ == "__main__":
    main()
