"""Render a reproducible description and summary of the saved experiment."""

# ruff: noqa: ISC004

import json

import numpy as np
from mvsa_da3_fusion import OUT
from mvsa_da3_fusion_score import ARMS


def main():
    scores = json.loads((OUT / "scores.json").read_text())
    frames = scores["frames"]
    lines = [
        "# Coffee Room: matched Niantic MVSAnywhere and DA3 fusion",
        "",
        "**Status:** local CPU experiment, awaiting independent human review. No Telegram delivery.",
        "",
        "## Results",
        "",
        "27 reference-backed test views in the independent exhaustive COLMAP 296-camera component. "
        "All six arms use exactly the same per-frame depth-valid intersection; normal results additionally "
        "share a single six-arm normal-valid stencil intersection. Values are image-weighted summaries, "
        "not independent pixel or frame trials. AbsRel is mean absolute relative camera-Z error per frame.",
        "",
        "| Arm | mean frame AbsRel | median frame AbsRel | median frame RMSE m | median frame normal median ° | median own coverage | textureless AbsRel | depth-boundary AbsRel |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        s = scores["summary"][arm]
        region = []
        for key in ("textureless", "depth_boundary"):
            values = [
                f["arms"][arm]["regions"][key]["mean_abs_rel"]
                for f in frames.values()
                if f["arms"][arm]["regions"][key]["count"]
            ]
            region.append(float(np.median(values)) if values else float("nan"))
        lines.append(
            f"| {arm} | {s['mean_frame_absrel']:.5f} | {s['median_frame_absrel']:.5f} | {s['median_frame_rmse_m']:.4f} | {s['median_frame_normal_deg']:.2f} | {s['median_coverage']:.3f} | {region[0]:.5f} | {region[1]:.5f} |"
        )
    ref = sum(f["reference_pixels"] for f in frames.values())
    common = sum(f["common_pixels"] for f in frames.values())
    normal = sum(f["normal_common_pixels"] for f in frames.values())
    lines += [
        "",
        f"Pooled common depth/reference coverage: {common}/{ref} = {common / ref:.4%}; pooled common normal pixels: {normal}. Own coverage is against reference validity. Per-frame masks are in `frame_*_masks.npz`; per-frame metrics, pixel error quantiles, and all 15 paired comparisons are in `scores.json`.",
        "",
        "Paired lower-AbsRel wins/losses/ties against the same backend's raw output:",
    ]
    for backend in ("mvsa", "da3"):
        for method in ("mono_first", "stereo_first"):
            name = f"{backend}_raw vs {backend}_{method}"
            p = scores["paired"][name]
            lines.append(
                f"- {name}: {p['wins']}/{p['losses']}/{p['ties']} (raw minus fusion median {p['median_difference']:+.5f})."
            )
    lines += [
        "",
        "## Inputs, coordinate gauge and fusion",
        "",
        "All maps are OpenCV camera-coordinate Z (not ray length), in the independent SfM gauge before scoring. "
        "The identical frozen 0.4669319093 m/SfM-unit scalar, fitted previously from 269 non-test Faro-reference frames and own-MVS, "
        "is applied to every arm; the separate prior 24-frame DA3 calibration is not used. No test Faro depth is used for fitting. "
        "DA3 official input-pose alignment fits each eight-camera context by Umeyama without RANSAC, dividing predicted depth "
        "by the pose-derived scale; supplied SfM target and source poses include test cameras. It is camera-only alignment, "
        "not Faro fitting; shared nominal units do not guarantee equal local scale or shape.",
        "",
        "Niantic input is exactly `full_runs/exhaustive/depth/mvsa/<frame>.npy`, checked against published "
        "`predictions/raw_mvsanywhere`; DA3 input is target index 0 from `da3_comparison/pose_alignment/aligned/<frame>.npz`, "
        "with frame/context identity and shared MVSA job checksum checked. The old `pipeline_partial.py` read `sfm_component_depth/mvs` "
        "and thus fused own-MVS, not Niantic. Integration tests independently reload both caches, reject equality with own-MVS, "
        "recompute both fusions directly and check they are not identity bypasses. Input checksums are in `provenance.json`.",
        "",
        "Both backends use exactly the same existing SfM-fitted tilted inverse-depth guide, relative mono, "
        "and area-resized RGB textureless map (gradient scale 0.05). Mono-first directly calls `fuse` with "
        "`guide_from_stereo=False`, window sigma 15, regularization 0.001, half-support 0.02, guide-edge 0.05, "
        "stereo-jump 0.10 and edge ring 2 grid pixels. Niantic uses `stereo_name=mvsanywhere`; DA3 uses "
        "`stereo_name=da3` and `max_disagreement=inf`, deliberately disabling the own-MVS disagreement rejection "
        "without falsely naming DA3 as Niantic. `FusionSettings.stereo=mvsanywhere` is required by its source validator "
        "but does not select an input in direct `fuse` calls; the supplied raw array and stereo_name control routing. "
        "Both use `metric_weight=0`, no metric inverse or near input. Stereo-first is the unmodified external "
        "`stereo_primary_independent.independent_depth(raw, guide, blank)` (sigma 12, min_support 0.01), "
        "with its own trust, inverse-depth fit, blending and heuristic confidence. No metric monocular map enters either fusion. "
        "Niantic inference itself used approximate metric camera translation from a non-test metric-model/SfM vote "
        "and converted its result back to SfM units: cached raw is pre-fusion, not untouched model-native output.",
        "",
        "## Grids, masks and interpretation",
        "",
        "The common fusion/evaluation grid is 249×185; Niantic and guide start there, DA3 starts on a 504×378 "
        "processed-image grid. DA3 depth, confidence and validity are transferred by OpenCV `INTER_NEAREST_EXACT` "
        "to the shared grid, with no filling across invalid samples. Saved DA3 native depth, native confidence and "
        "processed K are also retained. Reference uint16 millimetres is converted to metres and nearest-exact sampled "
        "to the common grid; RGB uses area resize. For a full-frame resize, pixel centres transform as "
        "x'=(x+0.5)*W'/W-0.5 (similarly y). The DA3 saved preprocessing K scales the original principal point "
        "without the half-pixel offset, whereas OpenCV resizing uses pixel centres; the resulting subpixel convention "
        "difference is a registration limitation, not corrected by test fitting. Downsampling changes edge/normal "
        "scores relative to earlier full-reference-grid reports; these numbers must not be mixed with those tables.",
        "",
        "Faro validity and each prediction's positive finite depth define the six-arm common depth mask. "
        "Normal angles use central-difference XYZ normals on the common 249×185 grid, pixel-centre-scaled dataset "
        "intrinsics, full common stencil and 10% relative jump rejection for Faro and every arm; thus every arm "
        "uses identical normal pixels, but high-gradient samples are selectively excluded. Textureless means RGB "
        "Sobel magnitude <20 on the evaluation grid. Depth boundary means a >10% horizontal/vertical Faro-Z "
        "jump between valid neighbours, dilated by one grid pixel; this is a reference-dependent descriptive stratum, "
        "not an RGB edge or a complete physical-boundary detector. Results may depend on thresholds and grid scale.",
        "",
        "Each frame NPZ contains the raw and fused camera-Z arrays, mono-first confidence/source/stereo mask, "
        "stereo-first confidence/support/trusted, and backend raw source-valid masks. Stereo-first source codes "
        "0/1/2 mean invalid / valid without trusted raw / valid with trusted raw, not exclusive attribution: "
        "the algorithm blends the guide and stereo. Mono-first source codes are `spacegen.depth_fusion.SOURCE_NAMES`. "
        "DA3 raw confidence is saved; a Niantic raw confidence map was not present in the cache and is not fabricated. "
        "All confidence values are uncalibrated heuristics or model outputs, not interchangeable probabilities. "
        "Masks retain original zero/nonfinite validity through nearest sampling, not a fabricated dense stereo mask.",
        "",
        "The Faro reference is a mesh render registered with dataset cameras, an imperfect ground-truth proxy; "
        "occlusions, mesh quality, camera differences and resize affect comparisons. Independent SfM used test RGB "
        "and fixed dataset intrinsics, and DA3 contexts can include test RGB and poses: this is test-depth-held-out, "
        "not image-held-out. Pretrained-model training overlap is unknown. Sequential views are correlated; "
        "reported associations do not establish why errors differ. The six-arm common mask can favor denser overlap; "
        "own-MVS and R1 are not included in this core comparison.",
        "",
        "## Figures and reproduction",
        "",
        "Fixed 0–8 m depth and 0–1 m absolute-error colorbars; gray is invalid/outside common error support:",
        "- [frame 00051](frame_00051_comparison.png)",
        "- [frame 00248](frame_00248_comparison.png)",
        "- [frame 00390](frame_00390_comparison.png)",
        "",
        "From the evaluation checkout, set `EVAL_DATA`, `EVAL_OUT`, and `EVAL_STEREO_REPO` "
        "to the capture, baseline output, and independent fusion checkout. "
        "Use the external Spacegen project environment:",
        "```sh",
        'uv run --project "$SPACEGEN_PROJECT" python evaluation/mvsa_da3_fusion.py',
        'uv run --project "$SPACEGEN_PROJECT" python evaluation/mvsa_da3_fusion_score.py',
        'uv run --project "$SPACEGEN_PROJECT" python evaluation/mvsa_da3_fusion_report.py',
        'uv run --project "$SPACEGEN_PROJECT" pytest -q evaluation/test_mvsa_da3_fusion.py',
        "```",
        "Figure frame 00248 was visually inspected for layout, labeling, RGB, Faro, six distinct predictions and "
        "shared colorbars; this is a presentation check, not independent scientific review.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
