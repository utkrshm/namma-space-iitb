# New Home joint fine-tuning: results

## Answer

The first joint fine-tune improves mean PSNR over its merged input by **0.467 dB** on 15 selected held-out views, but it worsens 5 of those views and visually blurs some sofa and wall boundaries. Its training log samples different training images, so it cannot establish a fixed-view validation trend. The second joint fine-tune, initialized from the same merged splat with relocation disabled, twice the depth weight and half the normal weight, reaches **24.238 dB**, compared with **22.192 dB** for the first joint and **21.725 dB** for the merged input on those same views. This is encouraging, not a causal isolation of which of the three changes helped.

## Matched raw-splat evaluation

| Model | Mean PSNR, dB | Mean SSIM | Mean accumulated alpha |
|---|---:|---:|---:|
| Merged | 21.725 | 0.8540 | 0.9904 |
| First joint | 22.192 | 0.8516 | 0.9796 |
| Second joint | 24.238 | 0.8831 | 0.9919 |

Second vs first is +2.046 dB on average and improves 14/15 views; frame 00440 regresses 1.265 dB. Views are 15 of 121 joint holdouts, with adjacent images and SfM from the same capture. Both comparisons use the same raw PLY renderer and held-out cameras; checkpoint appearance, pose and reflection corrections are not applied. They do not establish performance at the exact free-fly screenshot view. Per-frame numbers, render settings and limitations are in `comparison/per_view.csv` and `comparison/README.md`.

Noise is not directly measured: the full-frame high-frequency residual proxy averages 0.01864 merged, 0.01881 first, 0.01712 second; edges, alignment, texture, and smoothing affect it. The first joint visibly blurs the sofa and wall edge on 00120 and 00128. The second preserves more detail, although still smoother than the reference. MCMC positional noise was retained and its individual effect was not isolated.

## Wall and refinement diagnostics

The second joint run recorded 21 diagnostic steps for 12 conservative manually annotated wall rectangles in frames 00118–00129, not every image containing the wall. Metrics compare with the loaded composite depth prior, **not independent ground truth**. Normal error is mean absolute error over the three normal components, not angular error; depth is camera-Z in arbitrary SfM units.

| Quantity | Step 0 | Step 9999 |
|---|---:|---:|
| Mean rendered wall alpha, mean of 12 views | 0.9970 | 0.9745 |
| Wall depth MAE vs prior, SfM units | 0.1510 | 0.1111 |
| Wall normal component MAE vs prior | 0.0774 | 0.0711 |
| Valid pixel coverage | 100% | 100% |
| Approximate center/depth-associated counts, summed over views | 153 | 182 |
| Mean intrinsic opacity of those candidates, view mean | 0.1913 | 0.1576 |

The candidate counts double-count a primitive seen in multiple views and are **not actual rasterizer contribution counts**; the association excludes centers more than 5% away from rendered and prior depths, can miss contributors whose centers lie outside the ROI, and may select incorrect primitives. Candidate identities can change. Rendered alpha is the more direct per-ray coverage measurement, but is not proof of correct wall depth. At step 500, measured valid coverage temporarily fell to 60.9%, so compare MAEs with coverage rather than assuming a fixed valid set.

At the first logged refinement, 673,067 of 2,634,779 Gaussians (25.55%) were at or below the 0.005 opacity threshold. At the last logged refinement, step 7900, the count was 1,112,066 (42.21%). These are threshold classifications, not proof of physical removal or permanent death. The run logged zero MCMC relocations, additions or removals. The separate screen-size mechanism remained enabled and registered 14,175 newly-below-threshold **events**, not necessarily unique Gaussians; wall membership was not measured. MCMC noise also remained enabled. Original historical logs do not contain these newly added wall/refinement measurements, so no historical values have been invented.

## Meshes and extracted splats

`meshes/expanded/` contains two actual full triangle meshes, their PLY/GLB files, and matched panels showing original RGB, first and second splats, and first and second meshes. The initial extraction box accidentally clipped the white-wall region at its lower X bound. Both meshes were therefore re-extracted with the same larger bounds and otherwise matched TSDF settings, without inpainting. At frame 00120, full-frame mesh triangle coverage is 40.74% first vs 95.82% second; at 00128, 70.49% vs 93.69%. Coverage is not geometric accuracy, both meshes remain non-watertight, and apparent black in the mesh panels means no triangle hit. The floor scale is camera-height estimated. Details and bounds are in `meshes/expanded/README.md`.

Telegram-size `exports/*_sh0.sog` files are derived from the two full PLY splats, but omit higher spherical-harmonic bands and quantize attributes; they are lossy previews, not the original full-fidelity splats. Full PLY and checkpoint locations and hashes are in `comparison/README.md` and `exports/README.md`.

## Training status and implementation

The second optimizer completed 10,000 iterations; its checkpoint reports step 10000, and its exported PLY parameters were verified against the checkpoint. The native final evaluation failed afterward because `lpips` was absent. The independent 15-view raw-PLY comparison above completed; native final LPIPS and full validation evaluation were not produced.

Opt-in joint diagnostic and relocation controls were added in the dirty `r2/world-planes` worktree under `spacegen/src/spacegen/{config.py,partition.py,splat/train.py}`, with focused tests under `spacegen/tests/test_joint_diagnostics.py`. Tests included actual MCMC controls and a small CUDA render/training check. The saved historical baseline was not modified, and its exact original code revision is not proven. The second run retained the recorded p3_fd split/config as available, while the changed current code and dependencies mean this is not a byte-identical historical replay.
