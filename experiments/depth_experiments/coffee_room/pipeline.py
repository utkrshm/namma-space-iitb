"""Run real Depth Anything V2 on the MuSHRoom coffee-room iPhone capture.

This is a monocular baseline, not an SfM or WP2 reconstruction. Metric output is
camera-z metres; relative model output is inverse-depth-like and is kept only as
an intermediate until an independently reconstructed SfM alignment is available.
The original 738x994 portrait image is area-resized by two before inference; output
is on that same 369x497 portrait grid, to be bilinearly resized by the evaluator.
"""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from paths import configured, require_absent
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

DATA = configured("EVAL_DATA")
OUT = configured("EVAL_OUT")
MODELS = {
    "metric_mono": str(configured("EVAL_METRIC_MODEL")),
    "relative_inverse_intermediate": str(configured("EVAL_RELATIVE_MODEL")),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    for destination in (OUT / 'predictions/metric_mono', OUT / 'intermediates/relative_inverse_intermediate', OUT / 'prediction_manifest.json'):
        require_absent(destination)
    paths = sorted((DATA / "images").glob("frame_*.jpg"))
    if args.limit is not None:
        paths = paths[: args.limit]
    assert paths and torch.cuda.is_available()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    for arm, name in MODELS.items():
        dest = OUT / ("predictions" if arm == "metric_mono" else "intermediates") / arm
        dest.mkdir(parents=True, exist_ok=True)
        missing = [p for p in paths if not (dest / f"{p.stem}.npy").exists()]
        if not missing:
            continue
        processor = AutoImageProcessor.from_pretrained(name, local_files_only=True)
        model = (
            AutoModelForDepthEstimation.from_pretrained(name, local_files_only=True).eval().cuda()
        )
        for index, path in enumerate(missing):
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != (994, 738):
                raise ValueError(
                    f"unexpected image shape: {path}: {None if bgr is None else bgr.shape}"
                )
            rgb = cv2.cvtColor(
                cv2.resize(bgr, (369, 497), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
            )
            inputs = processor(images=rgb, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                predicted = model(**inputs).predicted_depth[:, None]
                prediction = (
                    torch.nn.functional.interpolate(
                        predicted, size=(497, 369), mode="bilinear", align_corners=False
                    )[0, 0]
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
            if (
                not np.isfinite(prediction).all()
                or (prediction < 0).any()
                or (arm == "metric_mono" and (prediction == 0).any())
            ):
                raise ValueError(f"invalid prediction {arm} {path}")
            target = dest / f"{path.stem}.npy"
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.save(handle, prediction)
            temporary.replace(target)
            if index % 25 == 0:
                print(
                    f"{arm} {index + 1}/{len(missing)} {path.stem} elapsed={time.monotonic() - started:.1f}s",
                    flush=True,
                )
        del model, processor
        torch.cuda.empty_cache()

    arms = {
        "metric_mono": {
            "status": "complete"
            if len(list((OUT / "predictions/metric_mono").glob("frame_*.npy"))) == 391
            else "partial",
            "model": MODELS["metric_mono"],
            "unit": "metres",
            "depth_type": "camera-z",
            "invalid": 0,
            "source": "original frame image, no poses or reference depth",
            "frame_count": len(list((OUT / "predictions/metric_mono").glob("frame_*.npy"))),
            "native_grid_hw": [497, 369],
            "original_grid_hw": [994, 738],
            "transform": "area resize image by 1/2; model processor; bilinear prediction resize align_corners=false to 497x369",
            "evaluator_resize": "bilinear to 994x738; no crop or rotation",
        },
        **{
            name: {
                "status": "not run",
                "reason": "independent SfM tracks and stereo pipeline not yet available",
            }
            for name in [
                "relative_mono",
                "raw_mvsanywhere",
                "own_mvs",
                "legacy_wp2",
                "legacy_wp2_metric",
                "mono_first",
                "mono_first_metric",
                "stereo_first",
                "stereo_first_metric",
            ]
        },
    }
    previous_path = OUT / "prediction_manifest.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    for arm, entry in previous.get("arms", {}).items():
        if arm != "metric_mono" and entry.get("status") != "not run":
            arms[arm] = entry
    manifest = {
        **previous,
        "dataset": str(DATA),
        "input_images": 391,
        "frame_identity": "original frame_XXXXX stem",
        "reference": "official Faro rendered depth, mm camera-z, zero invalid; not used by prediction",
        "arms": arms,
        "relative_intermediate": {
            "model": MODELS["relative_inverse_intermediate"],
            "frame_count": len(
                list((OUT / "intermediates/relative_inverse_intermediate").glob("frame_*.npy"))
            ),
            "note": "relative inverse depth, not a z-depth prediction and not evaluated without SfM alignment",
        },
    }
    (OUT / "predictions/metric_mono/manifest.json").write_text(
        json.dumps(
            {"units": "m", "model": MODELS["metric_mono"], "depth_type": "camera-z"}, indent=2
        )
        + "\n"
    )
    (OUT / "prediction_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
