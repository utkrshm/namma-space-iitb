# New Home: controlled 15-view raw-export comparison

## Result

On the same 15 selected held-out capture views, the second joint export has higher mean PSNR and SSIM than both comparators. This is encouraging for these views, **not proof that the free-fly screenshot problem is fixed**. The views are from the same capture sequence, adjacent training views and SfM data are shared, and this is 15 of 121 validation frames, not an independent capture or the full validation set.

| Raw PLY | Mean per-view PSNR (dB) | Mean SSIM | Mean ray alpha |
|---|---:|---:|---:|
| p3_fd merged | 21.725 | 0.8540 | 0.9904 |
| p3_fd first joint | 22.192 | 0.8516 | 0.9796 |
| second joint | 24.238 | 0.8831 | 0.9919 |

Second versus merged: paired PSNR mean +2.513 dB, median +2.791, range -1.773 to +5.117, positive 14/15; SSIM mean +0.0291, positive 14/15. Second versus first joint: PSNR mean +2.046 dB, median +1.508, range -1.265 to +8.759, positive 14/15; SSIM mean +0.0315, positive 15/15. Frame 00440 regresses in PSNR versus both (merged 21.764, first 21.256, second 19.991 dB). Full per-view values are in `per_view.csv`.

The red rectangles reuse the exact two baseline wall crops; right and bottom edges are exclusive. They are small smooth wall subsets, not full-wall masks. Alpha is accumulated ray opacity, not geometric correctness.

| Frame / crop | Metric | Merged | First joint | Second joint |
|---|---|---:|---:|---:|
| 00120 / 128:95:235:402 | PSNR dB | 25.73 | 30.14 | 30.68 |
| 00120 | SSIM | 0.98957 | 0.99016 | 0.98981 |
| 00120 | mean alpha | 0.99768 | 0.96071 | 0.96513 |
| 00128 / 310:95:402:364 | PSNR dB | 25.04 | 33.41 | 34.62 |
| 00128 | SSIM | 0.99234 | 0.99344 | 0.99397 |
| 00128 | mean alpha | 0.99926 | 0.94234 | 0.99451 |

Inspection of `frame_00120.jpg` and `frame_00128.jpg`: the second joint preserves sofa and wall boundaries far better than the visibly blurred first joint, though it remains smoothed relative to the reference; the wall patches are light rather than black in these camera views. In `frame_00600.jpg`, all three retain recognizable room structure with differing colors/detail. Crop color scores alone cannot establish geometric accuracy or edge quality. `screenshot_context_00120.jpg` includes the original user screenshot above the four-panel frame comparison. **The screenshot is not frame matched:** it is an unknown free-fly pose and unknown viewer asset; the visible sofa is the curtain-side sofa, whereas 00120 depicts the wall-side sofa. The dark/streaked screenshot area cannot be assigned to the red ROI without pose/asset registration; see `../../new-home-wall-diagnostics/screenshot/FINDINGS.md`.

## Noise / detail and metric definitions

PSNR is computed on clipped float RGB before preview JPEG encoding. SSIM is channel-mean local RGB SSIM, 11x11 Gaussian sigma 1.5, valid windows, constants 0.01² and 0.03², data range 1. No color fitting. Per-view `hp_rgb_std` is the RGB standard deviation of the image minus its 3x3 box mean; `hp_residual_std` is the same high-pass statistic on render minus reference; `hp_reference_std` is the reference value. Borders are excluded. These are simple high-frequency/detail proxies, **not an estimate of stochastic sensor or training noise**: edges, texture, aliasing and misalignment all contribute, and smoothing can lower them. Mean full-frame residual proxy is 0.01864 merged, 0.01881 first, 0.01712 second. On the two smooth wall crops reference high-pass std is 0.002076 / 0.001422; second is 0.0000653 / 0.0000395 and residual 0.002077 / 0.001423. Small high-pass energy does not prove a wall is noise-free or correctly reconstructed.

Separately, the saved run retains `noise_lr=500000`; the current adapter disables relocation but explicitly retains the MCMC noise update. Thus “relocation disabled” does not mean training noise disabled. The diagnostic files do not isolate the effect of that noise, and the three intentional changes (depth, normal, relocation) cannot be causally separated by this comparison.

## Checkpoint, configuration and training diagnostics

The second `checkpoint.pt` reports **step 10000**, corresponding to 10,000 completed loop iterations 0–9999; last training log is 9999. It stores SH degree 3, 2,634,779 Gaussians, pose/colour/identity corrections, per-Gaussian reflect parameters and four Fresnel values. Its `training` field is `None`: it is a final model checkpoint, not the full optimizer/RNG resume checkpoint. The six PLY Gaussian arrays (means, opacity logits, quaternions, log scales, DC and higher SH) match checkpoint tensors exactly, element for element. The checkpoint's corrections and reflector state are **not** represented by those raw PLY arrays.

Run config and train/val lists match the saved run manifest and prepared manifest. Compared with fields saved in first joint run: depth start/final 0.03 -> 0.06, normal 0.10 -> 0.05; relocation disabled, diagnostic flags and wall association added. The first run did not save the later relocation/diagnostic fields, so their historical runtime values cannot be proved from that run JSON alone. First joint immutable historical lineage/code cannot be fully established; baseline README gives provenance caveats. Prepared and launch manifests match on inputs, extension, config, splits and package list. The merged input and extension binary were rehashed and match the launch manifest; this does **not** rehash every file in its extensive manifest. `summary.json` records all current relevant hashes:

* merged: `5cbb979f9c626fae3c8b221f2e250462bdd76d5e14491549fdef983099de4e82`
* first joint: `9e9be4f43280756de8a7b0d7a4f7da9d17f7050b93892d6af5b82b2f4049327f`
* second PLY: `6b5a218e12b2f23ae11a7006b29b6f1f3626c29ee0e1704264e73da6659af0e1`
* second checkpoint: `6c4d342270a6468b07f61151a5dc24ef60b98b27757d45545efd5df4cc61a3b0`
* gsplat binary: `a8593794a0ec898258ffcc7af3c13e8286c9761e55d99ee0c558dbae8b552be8`

The run's final native evaluation failed on missing `lpips` **after** checkpoint, PLY and cameras were saved; native final metrics and LPIPS are unavailable. The 51 training log entries sample different training views, so their 24.69 dB at step 0 and 24.09 dB at 9999 are not a fixed-view trajectory. Runtime records 3267 s total and 6.10 GiB peak allocated. The 77 refinement rows show zero reported relocations/additions/removals, count unchanged; at step 7900, 1,112,066 primitives were at/below the opacity threshold (not necessarily permanently dead or individually removed). The 78 screen-size rows report 14,176 selection events, 14,175 newly below threshold **events, not unique primitives**, and no wall attribution. Relocation was off, but screen-opacity resets and MCMC noise were not disabled.

`wall_diagnostics.csv` reproduces all 21 saved diagnostic steps/views. This separate training diagnostic uses 268x478, annotated ROI, and a composite depth prior rather than ground truth; the region and renderer are not the baseline crop/renderer above. For held-out 00120, step 0 -> 9999: prior depth MAE 0.0889 -> 0.0699 SfM units, normal component MAE 0.0836 -> 0.0610, mean alpha 0.9982 -> 0.9696. For 00128: depth MAE 0.2401 -> 0.1166, normal 0.0983 -> 0.1098, alpha 0.9946 -> 0.9592; coverage at these endpoints was 1.0. Prior agreement is not ground-truth geometry; masks/coverage can vary at intermediate steps. Diagnostic alpha differs from the above crop because the regions and rendering conditions differ.

## Protocol and reproducibility

15 IDs: 00024, 00080, 00120, 00128, 00200, 00280, 00360, 00440, 00520, 00600, 00680, 00760, 00840, 00920, 00984. Both run splits agree and every ID is in validation; no baseline train-only 00121. All use the first joint saved cameras, verified identical to second joint saved cameras for these held-out IDs, at 536x958, pixel-center-corrected intrinsics; reference is the undistorted source JPEG resized Lanczos. Three models are rendered with the same `prod` renderer, gsplat antialiased SH degree 3, packed, black background, near 0.001 / far 1e6. The cached gsplat loader and shared existing environment are used. Prior baseline merged/first PSNR and alpha were verified for every corresponding row to 1e-4 dB and 1e-5 alpha.

This is **raw PLY**, not full native checkpoint evaluation: no checkpoint appearance or pose corrections, reflector effects, color fitting or neighboring-exposure correction are applied. Held-out cameras are solved poses for every model, but model training may have used corrections. It does not predict a particular browser/SOG renderer. Exact screenshot camera/asset and off-trajectory behaviour remain untested. The files contain 15 labeled same-frame four-panel images, numeric per-view CSV, diagnostic CSV, detailed summary JSON, and screenshot context.

Run `/home/utkarsh/namma-space-iitb-vyas/.venv/bin/python /home/utkarsh/r2-wt/reports/new-home-joint-experiment/comparison/compare.py` followed by the same command with `verify.py`. Verification checks metric identity/self-consistency, baseline agreement, manifest/split equality, saved hashes and checkpoint-PLY tensor equality. Both scripts write only this comparison directory and require the existing CUDA environment and inputs; no training or installation was performed.
