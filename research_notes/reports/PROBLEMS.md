# Round 2 pipeline problems and redesign handoff

**Recorded:** 25-11-26, Asia/Kolkata. WP4's model choice is frozen on SILICA
for reflective-surface segmentation and depth estimation. Its disparity needs
alignment to WP2 non-reflective depth. The intended WP3b handoff uses aligned
surface depth as a depth regularizer and replaces SILICA-masked reflective RGB
with gray grain cells 2.5 cm wide (`#D3D3D3`, `#A9A9A9`). This is an adopted
direction, not a claim that production integration or mirror reliability is proven.

## Problems requiring attention

1. **SfM camera filtration and depth coverage.** The project solution loader
   drops cameras with fewer than 30 observed triangulated points or failing
   continuity checks before MVSA. In 3DRef six useful supplied-pose frames were
   excluded and never submitted to MVSA; this is a project filter, not a proven
   model requirement. In real captures, poorly supported estimated poses can
   also be genuinely wrong, so bypassing the filter without independent checks
   is not automatically safe. Frozen DA2 fallback needs an accepted per-frame
   SfM fit and may not cover completely excluded frames. Record missing frames,
   poses, sources and fallback success, and investigate reliable recovery.
2. **Depth-grid resolution and registration.** The 3DRef experiment used 512px
   RGB but 250×250 depth supervision due to project downsampling and common-grid
   handling, not a proven model limit. Resampling and pixel-centre conventions
   affect edges and alignment; larger arrays alone do not add depth information.
3. **Floor detection and viewer tilt.** The original floor call used sparse SfM
   only and rejected every candidate. A read-only dense-depth replay found an
   unverified candidate; the viewer's original camera pose also appears rolled
   relative to it. Separate viewer orientation from physical floor geometry.
4. **Soft and ghosted splats.** The 3DRef intermediate 2DGS checkpoint showed
   broad blur, wrong-looking depth and gray masked surfaces not faithfully
   reproduced. More iterations, 2D primitives, or Gaussian capacity alone do
   not establish correct geometry. Inspect targets, seeding and consistency.
5. **Reflective-surface mask and alignment failures.** SILICA is glass-focused,
   so mirror recall and independent-scene performance remain unproven. Predicted
   masks may miss surfaces or include occluders. Alignment can produce invalid or
   extreme depths; one experimental fit reached ~7,539 m. Record fit confidence,
   quarantine invalid values and distinguish the trained model's relative
   disparity from metric, camera-Z-aligned depth.
6. **Training target versus actual trainer behavior.** WP3a plane priors can
   override a supplied reflective depth unless the selected target is applied at
   the correct point. SfM seeds and later densification can create ghost
   geometry despite corrected RGB/depth. Gray masking changes appearance and can
   hide real content seen through transparent glass.
7. **Evaluation limitations.** 3DRef depth here is mesh-raycast reference, not
   direct per-pixel ground truth. Pose inputs were supplied, images were used by
   upstream SfM, and held-out evaluation is not strictly unseen-image. SILICA
   reports 3DRef training exposure; generalization remains to be established.
   Per-frame coverage, invalid pixels, provenance and common-support scoring
   must accompany comparisons.
8. **Unfinished integration and active 2DGS run.** SILICA has been selected
   and WP4 research frozen, but WP3b production integration and independent
   verification are not complete. The 2DGS experiment uses the project MCMC
   trainer with a 2DGS renderer, not the complete original 2DGS training recipe;
   its intermediate checkpoint is not the final result.

9. **Mirrors:** The current rendered 2DGS and 3DGS are unable to currently identify Mirror masks and gray those out. The phenomenon has been observed many times on multiple frames in the 3DRef scene.

## Previous response, pasted verbatim

I inspected **30 captured training views** from one consistent 2DGS checkpoint and sent **15 of them to Telegram**. Each image shows, at the same supplied camera pose:

1. The SILICA-masked RGB training target.
2. The original captured RGB.
3. The 2DGS rendered RGB.
4. The actual training depth target.
5. The rendered 2DGS depth.

They all use checkpoint **step 15,001**, not a mixture of checkpoints. These are **training views**, not held-out results, and the depth target is an estimate—not ground truth. I removed the temporary comparison files after sending.

## Why are the depth maps 250×250?

It is primarily a **pipeline configuration and handoff choice**, not a demonstrated hard limitation of one model:

- The 3DRef input images are **1000×1000**.
- WP2’s `DepthConfig` sets **`downscale=4`**, so the DA2 depth maps are prepared on a **250×250 grid**.
- MVSAnywhere receives images at a **640-pixel input size** in this setup, but its output is then explicitly resized to the WP2 depth grid: **250×250**.
- SILICA produced larger maps, but our experiment resampled them to **250×250** so they could be fitted and combined with WP2.
- The splat renders RGB at **512×512**, but its depth loss downsamples the rendered depth to the **250×250 prior grid** for comparison.

So the 250-pixel limit is **our chosen WP2/experiment depth contract**. Increasing it would require regenerating compatible depth inputs and checking their alignment; merely enlarging the existing arrays wouldn’t add detail.

## Why did the floor detector report no floor?

I traced the actual decision in this run:

1. The baseline called the floor estimator using **20,354 sparse SfM points** and **no dense-depth points**.
2. It proposed seven roughly horizontal layers below the cameras.
3. It rejected every layer because none passed its rule for standing out clearly enough from points immediately above and below it. The required density contrast was **2.0**; the strongest candidate was about **1.78**.
4. With no accepted floor, the pipeline fell back to a camera-orientation-based estimate of “up.” It did **not** establish a verified physical floor plane.

I then ran a **read-only diagnostic replay** of the same detector, adding 40,000 points sampled from the saved dense WP2 depth. This time it selected a floor candidate, with contrast **2.44** and an estimated camera height of about **1.85 m**.

That strongly suggests that the original sparse-only evidence was insufficient for this detector’s rule. It does **not yet prove** the newly selected plane is the true floor—the added points are model predictions and need independent visual/geometric validation. I did not change the saved scene frame or retrain anything.

### Why the viewer looks tilted

The viewer starts at the original captured camera pose and does not automatically level its horizon. Relative to the **dense-derived candidate floor**, the starting camera is rolled by approximately **7.5°**. That makes camera orientation a plausible contributor to the visible tilt.

The candidate floor is not yet independently verified, so I would not call 7.5° an exact physical measurement. But it gives us a concrete hypothesis: **part of what you’re seeing may be the camera’s roll, not the floor itself**. The way to test this is to level the viewer camera against a verified floor without rotating the reconstructed scene.

## My conclusions from the 30 views

- **The softness is widespread, not confined to glass.** In corridor views, wall and door edges are visibly smeared compared with the captured RGB. Increasing Gaussian count alone has not made this intermediate checkpoint sharp.
- **Several masked glass regions are not reproducing the gray target.** For example, in frames `1689496440.828000` and `1689496492.953000`, the target shows gray grain on the windows, while the render retains a bright, streaked or reflective-looking appearance.
- **Some rendered depths differ visibly from their training targets**, particularly around distant corridor openings and windows. That is evidence of imperfect fitting to the prior—not, by itself, proof that either map has the correct physical depth.
- In frame **`1689496474.453000`**, the displayed depth target is entirely invalid/gray. That frame’s SILICA mask was empty, and this bypass-frame preparation did not provide non-reflective WP2 supervision. It is a concrete coverage gap, not simply a visualization issue.
- This 2DGS experiment uses a **2DGS renderer with our existing MCMC trainer and depth-based normal prior**. It is not the full original 2DGS training recipe, so we cannot yet conclude that 2DGS itself is the cause of the blur.

My leading interpretation is that we have **at least two issues**: an unlevelled initial viewer pose, and genuine softness/inconsistent fitting in the intermediate reconstruction. I would address those separately rather than rotate the whole model or assume a higher-resolution depth map alone will fix both.
