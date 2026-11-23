# Round 2 evaluation — MuSHRoom coffee_room long capture

**Status: depth comparison reviewed; R1 splat subsequently trained on reused inputs; full end-to-end reconstruction not completed.** The tables below summarize the earlier V2 review at [`~/namma-space-iitb-vyas/outputs/evaluation/coffee_room_long/REPORT.md`](file:///home/utkarsh/namma-space-iitb-vyas/outputs/evaluation/coffee_room_long/REPORT.md). No GPU execution was performed for that review. The later R1-stage hybrid run and all-arm matched comparison are documented at `outputs/evaluation/coffee_room_long/old_pipeline/README.md`: 30,000 R1 training steps, 27 reference-backed held-out views, median frame AbsRel 0.0194, shared train-only scale. Original R1 ingest/SfM and prior inference were not rerun. Results remain a single-scene, transductive comparison, not an independent generalization test or proof of metric scene geometry.

## Inputs, reference and correspondence

- Capture: `/home/utkarsh/data/room_datasets/coffee_room/iphone/long_capture`; RGB directory `images/`, reference directory `reference_depth/`. The extracted archive MD5 recorded by the evaluation is `accdf6f79aa21b668039ca705b855d2a`; the reviewed run did **not** re-verify that checksum.
- Reference: MuSHRoom coffee_room Faro mesh rendered using dataset COLMAP poses and intrinsics, not direct per-frame sensor depth ([dataset record](https://zenodo.org/records/10808829), [official renderer](https://github.com/maturk/dn-splatter/blob/main/dn_splatter/data/mushroom_utils/render_gt_depth.py)). Reference PNG values are uint16 millimetres; zero is invalid. Valid values were converted to metres.
- Counts: 391 RGB images; 38 test IDs; 35 test frames have reference depth. IDs `00021`, `00113`, `00187` have no matched reference. Association uses frame stem; no nearest-time matching or timestamp tolerance was established. Do not infer results for the three unmatched frames.
- Camera coordinates: positive OpenCV camera Z, x right/y down/z forward. Dataset OpenGL camera-to-world poses were converted by right-multiplying `diag(1,-1,-1,1)`. The audit reported maximum camera-matrix discrepancy `3.66e-7` and positive Z in `75,585/75,585` observations. An independent train-only 7-DoF camera-centre audit reported median test centre error `0.00760` dataset units and orientation error `0.128°`; this is diagnostic, not a transform applied to predictions.
- The reference has mesh, rasterization, registration, intrinsics, occlusion and timing uncertainty. The RGB/reference pairing and shared source poses limit claims about independence and precision.

## What was evaluated

Two pose/SfM tracks were scored against the 35 reference-backed test frames. Both use test RGB images in feature matching/SfM, so both are transductive. “Supplied” uses all 353 dataset COLMAP poses, the same poses underlying reference rendering; it is strongly reference-pose-conditioned, not an independently reconstructed camera solution. “Exhaustive” estimates poses with COLMAP SIFT and fixed dataset intrinsics; its largest eligible component has 296/391 images. It is independent of supplied poses, but not an independent test set or full-capture reconstruction. Neither is the original production SfM pipeline.

The ten reported arms are `legacy_wp2`, `legacy_wp2_metric`, `metric_mono`, `mono_first`, `mono_first_metric`, `own_mvs`, `raw_mvsanywhere`, `relative_mono`, `stereo_first`, and `stereo_first_metric`:

- `legacy_wp2` is an R2 old-prior surrogate, **not** a rerun of the complete original Round 1 WP2 pipeline. Its metric variant also includes measured own-MVS overrides.
- `relative_mono` is a Depth Anything V2 Small relative inverse-depth intermediate fitted to SfM points and inverted; it is not raw relative output or an independent metric monocular estimate.
- `metric_mono` uses Depth Anything V2 Metric Indoor Base, original image only, nominally metres. Its unexpectedly large absolute errors require investigation; checkpoint, processor, load and output convention were not independently verified by fresh inference.
- `raw_mvsanywhere` is a pretrained MVSAnywhere hero prediction before fusion, but not untouched native-grid output: it uses a model mask/grid resizing, and pose/unit conversion based on a non-test metric-model/SfM vote. Do not interpret “raw” as unmodified native model output.
- The original `mono_first` / `stereo_first` rows below fuse **our MVS**, not MVSAnywhere. Their `_metric` variants add near-field metric-model assistance converted to scene units per image via SfM points; **this is not independent physical metric calibration**. Corrected MVSA-backed fusion and DA3-backed fusion were evaluated separately. Arms share upstream images/models/stereo and are not independent trials.
- `own_mvs` is this repository's MVS output.

All SfM arms in each track use a single **frozen** shared scene scalar, documented as fitted on training reference depths by own-MVS versus Faro depth (median of image medians with 4×4 tile quotas), not a per-method or test-fitted scale. Supplied scale: `0.9971906841 m/scene-unit`, 313 training frames. Exhaustive scale: `0.4669319093 m/scene-unit`, 269 training frames. The scale-fit frame lists exclude all 38 test IDs. Recomputing on these same IDs with the current evaluator gives `0.9972852170` and `0.4669365287` (+0.00948% and +0.000989% in scale); the exact earlier evaluator/resampling provenance is unknown. These are factor changes, not measured changes in metrics, and the tables use the frozen values. Exhaustive physical-unit errors are therefore calibrated against training reference, not an absolute scale-accuracy result. `metric_mono` uses exactly 1 m/m and is also reported separately in JSON.

Predictions were nearest-exact sampled to the 994×738 reference grid (native predictions 249×185, except metric mono 497×369); this preserves invalid reference/prediction masks. Depth metrics use common valid pixels. AbsRel is mean `|p-r|/r`, RMSE is `sqrt(mean((p-r)^2))` in metres, and δ1 is the fraction with `max(p/r,r/p)<1.25`. Tables report median of per-frame metrics, weighting frames equally. Normal comparisons use native prediction grids and finer reference-grid derivatives, with conservative stencil/edge masks; resolution and support differences limit normal comparability.

For fair arm-to-arm table comparison, full-valid scores are restricted to frames with nonempty common-all support for every arm: 34 supplied and 27 exhaustive. Per-arm full-valid masks still differ. Common-all is reference intersected with all ten predictions and sparse (own-MVS-support dominated); dense-common-gap is the dense-arm support outside own-MVS support. These are selection-sensitive, not independent outcomes. Overall coverage denominator includes missing reference-backed predictions. Frames are correlated; reported ranges are descriptive, not confidence intervals.

## Results

Median per-frame scores on the all-arm frame sets. “Full-valid” is each arm's own reference/prediction support, on the common set of frames. Common-all scores share the intersection mask. Do not rank arms across different masks.

### Supplied poses — 34/35 all-arm matched frames

| Arm | Full-valid AbsRel | RMSE (m) | δ1 | Median coverage | Common-all AbsRel |
|---|---:|---:|---:|---:|---:|
| `legacy_wp2` | 0.0423 | 0.1894 | 0.9812 | 1.0000 | 0.0239 |
| `legacy_wp2_metric` | 0.0448 | 0.1682 | 0.9812 | 1.0000 | 0.0239 |
| `metric_mono` | 0.5074 | 1.4408 | 0.0118 | 1.0000 | 0.5171 |
| `mono_first` | 0.0360 | 0.1510 | 0.9875 | 1.0000 | 0.0214 |
| `mono_first_metric` | 0.0321 | 0.1521 | 0.9871 | 1.0000 | 0.0214 |
| `own_mvs` | 0.0239 | 0.1909 | 0.9763 | 0.2330 | 0.0239 |
| `raw_mvsanywhere` | 0.0177 | 0.1158 | 0.9885 | 1.0000 | 0.0157 |
| `relative_mono` | 0.0397 | 0.1630 | 0.9885 | 1.0000 | 0.0302 |
| `stereo_first` | 0.0401 | 0.1859 | 0.9720 | 1.0000 | 0.0226 |
| `stereo_first_metric` | 0.0391 | 0.1776 | 0.9720 | 1.0000 | 0.0226 |

Common-all footprint is 26.79% of reference pixels across matched frames. On the same dense-common stereo-gap mask, paired median ΔAbsRel (assisted minus unassisted) was `+0.00222` for mono-first, `-0.00018` for stereo-first and `+0.00159` for legacy WP2; these descriptive paired differences do not establish benefit. Separate metric-mono absolute evaluation across all 35 reference-backed frames: median frame AbsRel `0.5101`, RMSE `1.4376 m`, δ1 `0.0106` (AbsRel range `0.0554–0.9507`).

### Exhaustive poses — 27/35 all-arm matched frames

| Arm | Full-valid AbsRel | RMSE (m) | δ1 | Median coverage | Common-all AbsRel |
|---|---:|---:|---:|---:|---:|
| `legacy_wp2` | 0.0416 | 0.1723 | 0.9830 | 1.0000 | 0.0240 |
| `legacy_wp2_metric` | 0.0403 | 0.1786 | 0.9830 | 1.0000 | 0.0240 |
| `metric_mono` | 0.5046 | 1.5657 | 0.0129 | 1.0000 | 0.5223 |
| `mono_first` | 0.0295 | 0.1474 | 0.9889 | 1.0000 | 0.0182 |
| `mono_first_metric` | 0.0297 | 0.1463 | 0.9897 | 1.0000 | 0.0181 |
| `own_mvs` | 0.0240 | 0.2045 | 0.9769 | 0.2412 | 0.0240 |
| `raw_mvsanywhere` | 0.0178 | 0.1247 | 0.9886 | 1.0000 | 0.0135 |
| `relative_mono` | 0.0393 | 0.1625 | 0.9894 | 1.0000 | 0.0261 |
| `stereo_first` | 0.0383 | 0.1914 | 0.9749 | 1.0000 | 0.0224 |
| `stereo_first_metric` | 0.0400 | 0.1870 | 0.9756 | 1.0000 | 0.0224 |

Common-all footprint is 29.42%. Paired dense-common-gap median ΔAbsRel: mono-first `+0.00254`, stereo-first `+0.00002`, legacy WP2 `+0.00131`. The metric-mono absolute result is identical to the supplied track (same files): median frame AbsRel `0.5101`, RMSE `1.4376 m`, δ1 `0.0106` across 35 frames. This duplication is not an independent reproduction.

Results support only a cautious, support-dependent comparison of these predictions against this rendered reference. They do not demonstrate that the complete pipeline reconstructs the entire capture, that metric scaling is independently correct, or that the scene geometry supports navigation. In particular, low own-MVS coverage (median 23–24%) and sparse common-all support matter; no metric ranking on incomparable masks is warranted.

## Artifacts, commands and validation

The reviewed artifacts are preserved in the source repository, not this documentation checkout:

- Run report: `/home/utkarsh/namma-space-iitb-vyas/outputs/evaluation/coffee_room_long/REPORT.md`
- Machine report: `.../full_runs/{supplied,exhaustive}/evaluation-reviewed-v2/report.json`
- Prediction manifests: `.../full_runs/{supplied,exhaustive}/prediction_manifest.json`
- Per-frame visuals: `.../full_runs/{supplied,exhaustive}/evaluation-reviewed-v2/frame_*.png`; V2 report identifies representative supplied `frame_00228` and exhaustive `frame_00248` inspection. Separate supplied visual uses `frame_00136`.
- Audit: `.../full_runs/audit_20261120/audit.json`; prior report retained at `.../full_runs/supplied/evaluation-reviewed/combined-report-v1.md`.

From `/home/utkarsh/evaluation-r2`, with the external capture and prediction assets available, configure the evaluator paths and re-score an individual track:

```bash
export EVAL_DATA=/home/utkarsh/data/room_datasets/coffee_room/iphone/long_capture
export EVAL_OUT=/home/utkarsh/namma-space-iitb-vyas/outputs/evaluation/coffee_room_long
uv run python evaluation/pipeline_full_evaluate.py supplied
uv run python evaluation/pipeline_full_evaluate.py exhaustive
```

These commands re-score existing predictions; they do not run inference or reconstruct the scene. They write under the external `outputs/evaluation/coffee_room_long/full_runs/<track>/evaluation-reviewed-v2/` path. The reviewed report records the analytic evaluator suite as passed (10 tests):

The wrapper sets `visual_count=0`. Image-only generation scripts and generated
figures remain in the external output tree, not this branch. Re-scoring overwrites
the corresponding V2 reports; earlier reviewed outputs are separate. The analytic
test command is:

```bash
uv run pytest evaluation/test_evaluate.py -q
```

The earlier review used a standalone uv environment after project resolution failed. The lock now declares `splatting-server` (torch `2.5.1+cu121`) incompatible with each of `floor`, `reconstruction`, `sfm`, and `revisits` (torch `>=2.14.1`); use separate environments for those combinations. `uv lock --check` and dry-run syncs passed for default, server and floor; all four incompatible pairs were rejected as intended. The evaluation tests are included in default discovery and passed with project dependencies. Full default collection still fails without optional scipy and torch; `uv run --with scipy python -c 'import src'` succeeds, whereas a base-only import does not. These checks did not rerun inference or re-score the external artifacts. Recorded MVSAnywhere job times (252.17 s / 353 supplied images and 210.63 s / 296 exhaustive) are not end-to-end runtimes or comparable full-pipeline timings. The corrected evaluator was CPU-only and took substantially longer than 20 minutes on the reporting machine.

## Remaining checks and blockers

- MVSAnywhere logs contain two “Couldn’t load DA weights from {weights_path}” initialization messages. Code order and the absence of the normal-load-failure message are strong evidence that the hero checkpoint was restored after initialization; they do not prove historical hash or key-level identity. Treat values as provisional. Its pose scale also uses non-test metric-mono/SfM votes, so it is not metric-model independent.
- `metric_mono` frame 00228 median prediction/reference ratio is 1.5514, and the median of 35 per-frame medians is 1.5148; median frame mean AbsRel is 0.5101. A fresh CPU inference using the current local cache reproduced frame 00228 within 0.000302 m mean absolute difference (0.001922 m maximum) from the saved map; this is not proof of historical checkpoint identity or physical scale. Unit convention and reference-relative bias require further investigation. Training overlap/provenance is unknown.
- No alternative-reference geometry or systematic reference-perturbation sensitivity test, external scene replication, justified confidence intervals, or reliable complete runtime/hardware record was produced. Normals are resolution-sensitive, and no confidence sidecars were available.
- The local checkout exposes external `data/` and `outputs/` trees through untracked symlinks; neither data nor evaluated results are included in the branch. Dataset checksum was recorded but not rechecked.
- The original full WP2 pipeline was not rerun; `legacy_wp2` is a surrogate. R1 depth alignment and splat training have subsequently run on reused independent SfM and prior maps; see the hybrid-run report linked above. Full end-to-end reconstruction, independent held-out evaluation, and navigation/geometry acceptance remain unverified. The root import syntax was repaired, but the full pipeline is not established as runnable.

## Sources

- Reviewed run report and artifacts: `/home/utkarsh/namma-space-iitb-vyas/outputs/evaluation/coffee_room_long/REPORT.md`
- MuSHRoom dataset: <https://zenodo.org/records/10808829>
- DN-Splatter reference renderer: <https://github.com/maturk/dn-splatter/blob/main/dn_splatter/data/mushroom_utils/render_gt_depth.py>
- Repository decisions: [docs/PLANS.md](docs/PLANS.md); current project status: [docs/STATE.md](docs/STATE.md).
