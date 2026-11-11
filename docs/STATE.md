# Project state

Timestamps use `DD-MM-YY HH:MM:SS IST`, with 24-hour time in Indian Standard Time (`Asia/Kolkata`, UTC+05:30). Keep this document as the current snapshot; retain decision history in [PLANS.md](PLANS.md).

**Last updated:** `11-11-26 16:30:00 IST`

## Challenge Status

- **Round 1 (reconstruction and roaming):** submitted 31-10-26 from branch `r1-submission`
  (commit `5814b19`). Results announced 10-11-26: **the team qualified for Round 2.**
- **Round 2 (POIs and navigation):** in progress; submission due 30-11-26.
- **Round 2 focus:** the reconstruction must now be *geometrically accurate* (true floor
  plane, straight walls, correct obstacle positions, metric scale), since POIs, spatial
  search and walkable floor paths are built on that geometry. Plans and documentation for
  this will be updated separately.

## Current Focus

Current work is on `feat/reconstruction` at `b5878d2`, focused on stabilizing base
reconstruction. Both full captures have real reconstructed point clouds and separate
floor-aligned exports. The interactive viewer remains unexecuted by the agent.
**Last updated:** `11-11-26 16:49:26 IST`

## Historical experiment preservation

At the user's request, this revision preserves the experiment documentation,
three capture/training configurations and `pyproject.toml` changes only. The
supporting section/joint export adapters, corrected viewer navigation,
completed-checkpoint continuation changes and their tests are **not included in
the committed repository**; they remain uncommitted in the original splatting
worktree. The corresponding `uv.lock` update is also not committed. The original
base splatting implementation remains in history, but does not supply these
follow-up features. Commands and verification results below describe historical
local experiments, not reproducible functionality of this committed revision;
viewer ports and process-status statements are historical observations.

## Current Focus

Completed Gaussian-splat training on the development server, on `feat/splatting`.
The user selected the current Coorg section-alignment baseline and the q25/5m
`export_sensitivity/thinning_only` experiment, then added Room M Block. `outputs`
is symlinked to the shared checkout. All three runs completed 30,000 steps and
exported PLY/checkpoints/metrics. All three actual viewers passed HTTP/WebSocket
GPU-rendering smoke checks, including an offline Room check. User-reported keyboard
teleportation has now been reproduced and fixed in real Chrome; the corrected viewer
runs on 8094. The separate section-alignment extension completed 60k steps and is
viewable with corrected navigation on 8095; held-out roughness remains.
**Last updated:** `26-10-26 10:20:08 IST`

## Current Focus

Multi-view refinement is a **promising direction, but explored too early**. Preserve
its executed dense-anchor Coorg run, constrained-pose export, joint-input M Block run,
real matcher controls and export audits as experimental evidence; defer further
refinement until base reconstruction is stabilized, then reassess its interaction
with that stage. Active work is moving to `feat/reconstruction`; no evidence here
establishes that branch as superior. Current refinement results improve some held-out
metrics and visible structure but **do not meet the scene-quality goal**: entrance/
upper-wall layering remains and the cloud is not navigation-ready.
The latest execution checklist, JSON-derived measurements, exact commands and
remaining checks are in [REFINEMENT.md](REFINEMENT.md). Results recorded here are
the current machine's actual outputs; older results below remain historical and are
not substituted for these runs. See [PLANS.md](PLANS.md) for the adopted design.
**Last updated:** `04-11-26 05:06:30 IST`

## Current Focus

**Blocker (since 03-11-26 ~18:50 IST): the GPU is down.** `nvidia-smi` cannot get a
device handle and CUDA finds no device; it needs an admin (reset, driver reload or a
full power-off; see `outputs/automation/GPU_DOWN.md`). Everything below that needs the
GPU is queued to run on its own when it returns (`outputs/automation/IMPROVE_LOOP.md`).

Done since, CPU-tested only (GPU tests and re-renders not run), see [PLANS.md](PLANS.md)
03-11-26 23:25 to 04-11-26 01:12:
- code-review fixes: area numbering across stages, a hang on videos over ~15 min,
  mirrors no longer delete the room behind their wall, mid-run training resume, the
  fill depth double division, reflector cache and frame counts;
- occlusion-aware block merge (a candidate cause of the new_home border losses);
  exact half-resolution reflection canvas; decoding with the frame's colour range;
- walkthrough and highlight clips paced by turning as well as distance (at most 45°/s,
  was up to 700°/s), tilt at most 35° down;
- tour overview and demo build-up framed on the kept geometry (m-block's orbit sat above
  its far walls); look-arounds try up to 5 standing points per area (skipped in 6 of 9
  areas before); `scripts/rerender.py` re-renders finished runs' tours and demos;
- audit and fill redone after a retrain (`made_from`); atomic writes for every file a
  resumed run reuses; A/B runs scale `refine_stop` with their steps;
- two options, off until their A/B tests run: a plane prior for walls, floors and
  ceilings (`splat.planar_prior`) and a per-image bilateral colour grid
  (`splat.bilateral_grid`);
- a CPU rasterizer behind the same render call (`splat.raster`), so tours, demos and
  audits can be rendered and checked without the GPU (`scripts/cpu_preview.py`). The
  first CPU tour of vyas_room_v4 with the new tour code shows both look-arounds (both were
  skipped before) and the whole room in the overview;
- the vyas_room door haze is moving content: the door is open in 00030–00044 and shut
  (door closer) in 00422–00430. In the 30k model the open leaf is gone and a dark haze
  remains, because 45 frames see through where it was. A free-space check of the depth
  targets (`spacegen.transients`, `splat.transient_views`, off until its A/B test,
  `ab_queue4.sh`) leaves such pixels out of training. It flags 14 of 394 vyas_room
  images (mostly the open door), almost nothing on m-block and nothing on new_home.

- tours and demos render with the capture's own exposure near each view
  (`spacegen.exposure`). The white haze around vyas_room's window was the video's
  average exposure, brighter than the phone's whenever the window was in view. On held-out
  views, blending the neighbouring training cameras' colour maps gives 22.06 → 26.15 dB
  (vyas_room), 20.71 → 26.75 (m-block) and 22.33 → 24.85 (new_home). The CPU tour
  shows the window grille and no haze. Held-out `psnr` and `psnr_cc` are unchanged; a
  new `psnr_nb` scores renders with the neighbours' exposure, as the videos show them;
- CPU previews found two more tour faults, both fixed. The overview showed no floor on
  vyas_room and m-block: a glossy floor is learned as a half-transparent surface over a
  mirrored room, and the cut dropped what lies under it. And m-block's walkthrough ended
  in a smear: the video ends looking down at a bed, so walks now leave out a start or
  end steeper than 45° down.

Work is on `feat/spacegen`: `spacegen/`, a standalone pipeline from any indoor video to
a Gaussian splat with tour and demo videos (see `spacegen/docs/ARCHITECTURE.md`,
`spacegen/docs/LEARNINGS.md`, `spacegen/docs/BENCHMARKS.md`). Latest change: near doors
and mirror/window reflections ([PLANS.md](PLANS.md), 31-10-26 20:34:02):
- metric depth (Depth Anything V2 Metric Indoor) for surfaces nearer than the SfM points;
- gap seeds;
- guarded screen-size pruning;
- hard-view sampling;
- a planar reflection layer for mirrors and windows. The floor reflector is built but
  off by default.

On `vyas-room` at 10k steps:
- held-out PSNR 23.14 dB vs 23.32 for the previous default (colour-corrected 29.04 vs 28.91);
- the door leaf appears in its frames;
- mirror views gain 0.9–1.8 dB.

Full remakes (30k steps), all on Drive in "spacegen v4 — doors + mirror reflections
(01 Nov 2026)" as `<label>_v4-doors-mirrors_{splat.zip,tour.mp4,demo.mp4}`:

| Run | Held-out PSNR | Colour-corrected | SSIM | LPIPS | Against the previous build |
|---|---|---|---|---|---|
| `vyas_room_v4` | 22.35 | 28.32 | 0.871 | 0.304 | v3: 22.30 / 28.06 / 0.867 / 0.307; mirror frames +1.6–1.8 dB, door frames +1.1–1.4 dB |
| `new_home_v2` | 22.50 | 26.55 | 0.873 | 0.411 | v1: 23.30 / 26.93 / 0.877 / 0.413 (same 124 frames); 52 frames lose > 1 dB, 19 gain > 1 dB |
| `coorg` | 21.30 | 25.68 | 0.840 | 0.411 | no earlier `spacegen` build (the 29 Oct model used other cameras) |
| `new_home_v3` (2 blocks) | 22.97 | 26.79 | 0.876 | 0.412 | splat zip only; see the regression note below |
| `room_m_block_v4` | 20.80 | 27.20 | 0.845 | 0.306 | first build of `room_m_block.mp4`; single model, 1.5M Gaussians, no reflection layer |

The `new_home` regression ([PLANS.md](PLANS.md), 01-11-26 14:45:00): the settings are
not the cause (10k-step tests: this change's seeds, pruning guard, reflections and hard
views help `new home` by 0.37 dB; the 3f7310e priors cost it 0.25 dB). The block count
is: 2 blocks instead of 3 score 22.97 / 26.79 against 22.50 / 26.55 (v1: 23.30 / 26.93),
and frames near block borders still lose up to 6 dB. Next: single-model training for
captures that fit in GPU memory. GPU tests pass (01-11-26 18:05). Paused: the benchmark
queue (`outputs/spacegen/queue`).

`room_m_block` films the floor and beds from above for its second half, so the cameras'
mean image-up leaned 68° from vertical, no floor was found and its first tour was tilted.
The floor search now also uses the cameras' x axes ([PLANS.md](PLANS.md), 02-11-26
00:50:00); the other three homes keep the same up (within 0.3°). Audit, fill, tour and
demo were rebuilt on the same splat and checked: level walkthrough, top-down overview.

Fixed during the remakes: the fill stage rendered its probe views with gradients on, so
with reflections (a mirrored pass per plane) Coorg ran out of GPU memory; the render is
now under `torch.no_grad()`. The first `new_home_v2` run and the 2-block test were killed by systemd-oomd (memory
pressure in the user session, not RAM use); training now resumes from a final checkpoint.

Known limits:
- standard 3DGS viewers ignore the reflection properties;
- the door is still patchy at 10k steps;
- the window in `vyas-room` (frames 00208, 00216) stays blown out.

Earlier focus (`feat/dense-sfm-splat`):

Work is on `feat/dense-sfm-splat`. It adds full-resolution cameras (`src/sfm/`, see
[SFM.md](SFM.md)) and photoreal Gaussian splatting of the whole Coorg house
(`train_sfm_splat.py` → block training → visibility merge → joint fine-tune; see
[SPLATTING.md](SPLATTING.md#splatting-from-dense-sfm-cameras-train_sfm_splatpy--verified-on-coorg)).
Final model: `outputs/coorg_bnb/splat_runs/opencv/finetune_2` (published in
`results/coorg_bnb/`): merged blocks, 8 frames/s and a depth prior, moved onto the
OPENCV-lens cameras and fine-tuned. On the 20 held-out frames it scores 25.39 dB raw /
27.37 dB colour-corrected, SSIM 0.90; at the 518 grid it scores 26.3 dB raw, against
17.07 dB for the earlier VGGT splat. The tour video now includes an in-room look-around.

Earlier focus (`feat/LoopClosure`):
Work is on `feat/LoopClosure` (from `fix/recon-section-alignment`): loop closure for the
global camera drift seen in the Coorg section-aligned cloud. Two methods are compared,
VGGT-Long-style loop chunks (A) and bundle adjustment (B), plus an optional square-walls
arm (M). See [LOOP_CLOSURE.md](LOOP_CLOSURE.md).

Previous focus (`fix/recon-section-alignment`) was motivated by inspecting the initial
Coorg BnB reconstruction against its source frames: overlapping/warped surfaces,
detached fragments and inconsistent camera/depth geometry persist after floor
leveling. All 161 selected Coorg frames now have a 518-resolution section-aligned
export: four 36-view sections plus four 24-view tail sections, with an optimized
eight-node/13-edge Sim(3) graph. Independent matched-observation consistency and
actual-PLY visual inspection improve substantially over the initial 252 run.
Residual wall/pose distortion and imperfect loop closure remain. Observation fusion
is deferred pending the user's explicit instruction.
See the detailed adopted decision in [PLANS.md](PLANS.md).

## Stage Status

Use: Planned, In progress, Implemented (awaiting verification), Verified, or Blocked.

| Stage | Status |
| --- | --- |
| Documentation scaffolding | Verified |
| Preprocessing | Verified on supplied captures; conservative repeated-structure filtering, known per-frame blur ambiguity |
| Gaussian splatting (`src/splatting`) | Verified CPU/CUDA execution and three completed actual-capture runs; held-out appearance artifacts remain |
| Shared rendering and Python/Viser viewer | Verified CUDA rendering, actual HTTP/WebSocket GPU output, and real Chrome navigation/reset/speed input |
| Upstream VGGT/refinement integration, scene understanding and navigation | Planned |

## Latest Decision

- **Timestamp:** `27-10-26 14:12:18 IST`
- **Decision:** Replace fixed-rate/render-delta keyboard motion with bounded scene-relative navigation, and explicitly fork the completed section-alignment checkpoint for longer fitting.
- **Reference:** “Scale-aware viewer navigation and extended fitting” in [PLANS.md](PLANS.md).

## Current Progress

### Gaussian splatting — development-server verification

- **Navigation correction:** Real Chrome 147/SwiftShader with actual CDP keyboard
  input reproduced a 120 ms W tap after idle translating **1.07 scene units**;
  median adjacent capture spacing is **0.0697972**. Viser used fixed 2 units/s
  multiplied by render-frame delta. Corrected keyboard timing excludes idle time,
  caps each update at 50 ms and defaults to 0.05 × scene radius/s (**0.0919728**
  for Coorg). Camera presets now derive focus distance from sampled scene geometry,
  with scale-relative clipping/orbit bounds. Added per-client speed/reset controls.
  Original model/camera coordinates are unchanged. Viser pinned to 1.1.1; its
  supported JavaScript message mechanism installs the keyboard bridge without
  modifying installed sources or frontend bundles.
- Before/after real Chrome screenshots inspected: original W tap ends at a close
  blurred wall, fixed tap stays at the entrance/door/carpet. Fixed displacement
  **0.00790966** in reproduction and **0.00822237** in the automated regression.
  `NAMMA_VIEWER_URL=http://127.0.0.1:8094 uv run --offline --extra splatting-server
  pytest tests/splatting/test_navigation_browser.py -q -ra -s`: **1 passed** in
  19.53 s, including no drift after keyup, reset to capture pose and keyboard speed
  slider adjustment without camera movement. Four unit/scale-equivariance checks
  also passed. Corrected baseline viewer is running on **8094**; old processes
  require restart to load the new code.
- **Longer fitting:** Added explicit `--continue-from`/Python `continue_from` to
  fork a completed checkpoint into an empty output, permitting only a larger total
  step count. Retains optimizer/refinement/RNG state, source fingerprint/runtime
  validation and original 30k schedule horizon with terminal rates held afterward.
  Updated real CUDA test passed (**2 CUDA tests**, 17.45 s): completed-run extension,
  unchanged parent checkpoint, saved schedule/provenance, extension resume and
  incompatible/unchanged configuration rejection. No original run was overwritten.
- `configs/coorg_splatting_60k.toml` differs from Coorg's original config only in
  total steps. Extension completed in `splatting/section_alignment_60k/`; at 40k,
  held-out PSNR/SSIM **17.05483 / 0.59087**, compared with original **16.98864 /
  0.59392**.
- **60k result:** **1,499,026 Gaussians**, original schedule horizon **30,000**,
  continuation parent step **30,000**. Train PSNR/SSIM **30.63775 / 0.94778**
  versus original **28.68004 / 0.93078**. Held-out PSNR/SSIM **17.06972 / 0.58782**
  versus **16.98864 / 0.59392**. Held-out relative depth error worsened
  **0.06371 → 0.06902**. More fitting improves captured-view appearance but does
  not establish improved novel-view geometry; doubling/roughness remains.
- Inspected 60k final train `00000`, held-out `00015` and an actual Chrome viewer
  screenshot: entrance/carpet reasonably retained; held-out dining chair/cloth
  still smeared and doubled. Corrected 60k viewer running on **8095**. Real Chrome
  after-idle 120 ms W tap moved **0.00714629** scene units; screenshot/measurement
  saved as `section_alignment_60k/navigation_browser.png` and `.json`.
- Final `uv run --offline --extra splatting-server ruff check`, JavaScript syntax
  check and `git diff --check` pass. No original trained run was overwritten.

- NVIDIA RTX A4000 (16 GB), driver 535.309.01. Default PyTorch 2.14.1/CUDA 13
  cannot initialize CUDA on this driver. Added `splatting-server` selecting
  PyTorch 2.5.1+cu121, and a missing gsplat JIT dependency (`setuptools`).
  NVIDIA CUDA 12.1.1 compiler, runtime headers and CCCL were downloaded from the
  official redistribution with SHA-256 verification into
  `outputs/coorg_bnb/splatting/runtime/cuda-12.1`. Set `CUDA_HOME` to that directory.
- Fixed seven original Ruff findings (configuration type exceptions, UTC alias,
  unused suppression comments). `uv run --extra splatting-server ruff check`: passed.
- With `CUDA_HOME`, `MAX_JOBS=4`, `TORCH_CUDA_ARCH_LIST=8.6`,
  `uv run --extra splatting-server pytest tests/splatting -q -ra`: **16 passed**
  in 455.79 s, including real CUDA compilation, training, topology changes,
  PLY render equality, checkpoint resume and raster pixel-centre alignment.
- Added and ran the real saved-export adapter regression: **1 passed** in 1.67 s.
  It checks different sparse sampling retains different geometry while RGB stays
  dense/identical, timestamps are preserved, and existing outputs are protected.
- `uv run --extra splatting-server pytest tests/preprocessing -q -ra`:
  **23 passed, 5 skipped, 1 xfailed** in 217.52 s. Skips: FFmpeg unavailable (1),
  optional revisits extra absent (4). Expected failure: documented per-frame blur ambiguity.
- Prepared `section_alignment_input/scene.json` and `thinning_only_input/scene.json`
  under `outputs/coorg_bnb/splatting/`. Each has 161 original frame IDs, saved
  owner-section RGB/padding/K/pixel transforms and exact exported world points,
  camera-Z depth and aligned poses. All 322 frame geometry checks passed. No
  geometric corrections or source-prediction changes were made.
- Visually inspected aligned input `section_alignment_input/00129.png`: upright
  dining/laptop frame, original model padding retained and masked.
- Training uses `configs/coorg_splatting.toml`: 30,000 steps, 141 train/20 holdout
  views, original 518px grid, up to 1m seeds/1.5m retained Gaussians. Since target
  depth maps contain sparse export samples, cross-view dense-depth support is
  disabled explicitly; own-camera reprojection remains checked. Source maps stay
  sparse for depth supervision, while all valid RGB pixels supervise appearance.
- Baseline training started with **875,336 Gaussians**. Output directories are
  `splatting/section_alignment/` and `splatting/thinning_only/`; logs are adjacent.
- Baseline completed **30,000 steps**, exporting **1,499,026 Gaussians**, a
  **354.5 MiB** PLY and **1,023.6 MiB** checkpoint. Train PSNR/SSIM:
  **28.6800 dB / 0.93078**; held-out: **16.9886 dB / 0.59392**.
  Held-out relative depth error **0.06371**, alpha coverage **0.99629**.
- Inspected final baseline train `00000`, val `00015`, and the actual viewer JPEG.
  Entrance/door/carpet are recognizable and training-view detail is reasonably
  retained. Held-out dining chairs/cloth and walls have substantial smearing,
  doubling and view-dependent artifacts. Completion is not global quality acceptance.
  Preview renders fill the full square camera; white RGB padding is excluded from
  metrics, and render regions outside the original portrait grid are unconstrained.
- Actual baseline viewer HTTP/WebSocket smoke passed and returned a GPU-rendered
  **24,938-byte JPEG** (`section_alignment/viewer_smoke.jpg`); no browser UI was used.
  Keep `MAX_JOBS=4` and `TORCH_CUDA_ARCH_LIST=8.6` when viewing to reuse the tested
  extension. Port 8080 was occupied; use 8090/8091/8092 for the three viewers.
- Thinning-only completed **30,000 steps**, starting with **1,000,000 Gaussians**
  and exporting **1,498,979 Gaussians** (354.5 MiB PLY). Train PSNR/SSIM:
  **28.4750 dB / 0.92849**; held-out **16.9625 dB / 0.59420**; held-out relative
  depth error **0.06063**, alpha coverage **0.99503**. The increased source export
  budget did not produce a clear appearance improvement under these matched
  bounded-Gaussian settings. Both Coorg runs have very similar artifacts/metrics;
  this does not measure a fivefold Gaussian-budget increase.
- Inspected thinning-only final train `00000` and val `00015`: recognizable entrance
  and similarly smeared/doubled dining chair/cloth geometry. Real viewer HTTP and
  WebSocket rendering passed (**24,520-byte JPEG**, `thinning_only/viewer_smoke.jpg`).
- Room M Block: added `prepare_reconstruction` and a root preparation script for
  the saved joint archive. All 36 frames validated; model RGB/padding/cameras/pixel
  transforms and timestamps preserved, depth-unprojected maps filtered by per-view
  q25 confidence. Prepared under `outputs/room_m_block/splatting/input/`; queued
  output `splatting/trained/`. Training started with **300,000 Gaussians**.
  Config: 30k steps, 32 train/4 holdouts, 300k seeds,
  700k retained Gaussians and multiview depth support. Visually checked upright
  `input/00000.png` (wardrobe/clothes/desk scene and original masked padding).
- Dense adapter regression passed (**1 test**, 1.53 s): verifies camera/timestamp
  preservation, q25 geometry exclusion with full RGB supervision, source hashes and
  overwrite protection. Total splatting coverage now includes 16 original tests
  plus the two separately executed real adapter regressions.
- Room M Block completed **30,000 steps**, exporting **699,622 Gaussians**.
  Held-out PSNR/SSIM: **13.9162 dB / 0.42833**; relative depth error **0.05570**;
  alpha coverage **0.99807**. Inspected final held-out `00000.png` (bed/window/draped
  cloth) and actual viewer JPEG (cupboard/clothes/desk): recognizable structure,
  but blurred/doubled details, wall artifacts and missing coverage outside captured
  regions remain. The held-out appearance result is limited, not quality acceptance.
- Room's actual viewer smoke passed using `uv run --offline --extra splatting-server`,
  returning a **32,347-byte JPEG**. All packages, local viewer assets and the tested
  CUDA extension are installed. Viewing works without internet when using `--offline`
  and the documented CUDA environment. Final offline Ruff and `git diff --check` pass.
- Browser follow-up: user Chrome 147 screenshot reports WebGL/OpenGL disabled.
  Current user's Chrome GPU process has `--use-gl=disabled`, Wayland and a forced
  render-node override. NVIDIA device ACLs permit this user. Isolated Chrome tests
  reproduced native GLX `BadMatch` GPU-process exits; EGL selected Mesa/llvmpipe and
  WebGL2 was blocklisted. Explicit ANGLE/SwiftShader plus
  `--enable-unsafe-swiftshader` created **WebGL2 successfully** in a separate headless
  profile. The documented separate-profile visible launch uses that tested backend;
  CUDA splat rendering is unaffected. The exact native driver/compositor failure
  and manual browser orbit/pan remain unverified. No main Chrome settings were edited.

### Gaussian splatting — original authoring record
| VGGT inference and point-cloud export | Verified on both captures; Coorg original/section clouds also reviewed headlessly |
| Floor-plane alignment | Implemented and verified on real outputs; Coorg floor residuals reduced, cross-view drift remains |
| Experimental multi-view refinement | Deferred; explored too early on separate branch `fix/recon-mv-refinement` (not implemented in this branch) |
| Coorg high-resolution section alignment | Verified on real Coorg outputs: connected global graph, all seven primary handoffs pass, improved consistency and visual structure; residual distortion remains |
| Multi-view camera/depth refinement | Implemented and exercised on Coorg and M Block; all execution checks and audits completed, scene-quality goal not met |
| Loop closure (`src/loop_closure/`) | Implemented and run on real Coorg outputs; B gives a measurable gain (sequential −35%, held-out loops −10%); dining-wing drift and wall layering remain (no verifiable dining loop in this capture) |
| Gaussian splatting (`src/splatting`) | Implemented (awaiting verification on development server) |
| Shared rendering and Python/Viser viewer | Implemented (awaiting verification on development server) |
| Dense full-resolution SfM (`src/sfm/`) | Verified on Coorg: 927/927 frames, 1.31 px, loops checked by rotation and epipolar fit |
| SfM-input splatting, block merge, web export, fly-through, tour video (`src/splatting/sfm_*`, `merge_blocks`, `web_export`, `flythrough`, `tour`) | Verified on Coorg: held-out 23.9/27.0 dB, SSIM 0.91; visually inspected |
| Surface reconstruction, scene understanding and navigation | Planned |

## Latest Decision

- **Timestamp:** `26-10-26 10:23:01 IST`
- **Decision:** Focus `feat/reconstruction` on base reconstruction; defer multi-view refinement experiments as a promising direction explored too early.
- **Reference:** “Focus base reconstruction; defer refinement experiments” in [PLANS.md](PLANS.md).

- **Timestamp:** `21-10-26 15:58:08 IST`
- **Decision:** Export separate semantic/RANSAC floor-aligned clouds; preserve Room with one rigid transform, use explicit single-floor per-view constraints for Coorg, and retain camera/point provenance.
- **Reference:** “Floor-constrained point-cloud postprocessing” in [PLANS.md](PLANS.md).

## Current Progress

### Deferred refinement experiments

- User-directed status: per-view camera/depth refinement is a **promising direction,
  but explored too early**. It improved measured correspondence and some living-wall
  appearance, while unsupported components and entrance layering remain unresolved.
- Revisit only after base reconstruction is stabilized. The experiment is preserved
  on `fix/recon-mv-refinement` at commit `6c7d168`; it is not implemented in this
  branch. Its targeted suite reported **88 passed** on that experimental branch only.
- The experimental run reported dense components **8 → 3**, but persistent entrance
  quality issues; these are exploratory results, not a validated claim that this
  branch or method is superior. Generated artifacts remain in ignored local
  `outputs/coorg_bnb/multiview_refinement/` and
  `outputs/room_m_block/multiview_refinement/`.
- **Timestamp:** `26-10-26 10:20:08 IST`
- **Decision:** Preserve multi-view refinement as promising but premature; defer it until base reconstruction is stabilized, reassess its interaction then, and make `feat/reconstruction` active work. No comparative superiority claim is supported.
- **Reference:** “Defer multi-view refinement and return to reconstruction” in [PLANS.md](PLANS.md).

## Current Progress

### Multi-view refinement execution (current machine)

- **Recorded `26-10-26 10:12:33 IST`:** Main execution regenerated the Coorg baseline
  because prior multi-view outputs were not transferred. Its deterministic base tracks
  remain **29,409 tracks / 78,861 observations**, 660 candidates and 252 supported
  pairs. The baseline test median/p90 is **0.014908441925989 / 0.055694211609**.
- Coorg `dense_links_v2` added **363 tracks / 726 observations**. Accepted pair counts:
  23/24 **104**, 24/25 **70**, 36/37 **83**, 37/38 **59**, 140/141 **47**. The graph
  changed from **8 to 3 components**, with anchors **0, 51, 140**; there is still no
  link to isolated views 51–57 or the dining group 140–160. Main inspected two dense
  match sheets from five accepted pair groups: floor/shoe anchors look plausible, while the repetitive grille
  remains ambiguous and there is no independent accuracy proof. The dense result
  improves the living wall, but entrance/upper-wall layering and green floor patches
  remain; it is rejected as a successful whole-scene reconstruction.
- Baseline refinement test median/p90 changes **0.014908441925989 / 0.055694211609 →
  0.002817065372553119 / 0.01319972200159**. Dense-anchor test median/p90 changes
  **0.0149222511 / 0.0557457992 → 0.00289809773 / 0.01325093729**; its denominator
  changes with the added observations. The constrained-pose test used
  `--field-steps 0 --geometry-prior-weight 0.2` and exact effective dense tracks
  `tracks_c53000b9c55f7c84.npz`; its selected initial state is unchanged, before and
  after **0.0149222511 / 0.0557457992**. Coorg dense output contains **1,673,762 points**.
- The joint-input M Block route completed for all **36 frames** after an OpenCV remap
  batch fix and resumption with `--export-only`. On **2,254** test pairs, median/p90
  changed **0.024690008895 / 0.070772898169 → 0.003012746528 / 0.009096651970**.
  It has one training component anchored at view 0 and **1,395,236 points**. Main's
  visual review sees slight bed/room improvement, but holes remain; it is not
  navigation-ready.
- All four `audit_report.json` reports passed: regenerated baseline, dense Coorg,
  constrained-pose Coorg and M Block. Dense Coorg also passed the enhanced
  exact-metadata audit. Dense
  held-out protection compared baseline
  **78,861** to augmented **79,587** observations: **726** additions across five
  pairs, original arrays/pairs unchanged, all additions training-only, **0** held-out
  mask hits, nearest held-out distance **10.1782547 px** (median **46.5522 px**).
  The real matcher controls accepted 400 positive warped matches (24×16 px), with median/p90 residual
  **0.76069 / 1.19252**; blank control returned zero and cross-capture control
  returned zero. Flow added 850 training-only observations with zero held-out mask
  hits. Its minimum integer-rounded Euclidean distance was **9.393 px**; do not
  describe this as satisfying a continuous 10 px radius.
- Main inspected PLY-backed `geometry_comparison.jpg` (three angles), `supported_comparison`,
  and `camera_comparison_00.jpg` for dense Coorg; component views 51 and 140; M Block
  `geometry_comparison.jpg` and `camera_comparison_04`; and constrained-pose geometry
  (initial/identity state). Dense-match sheets `dense_matches_00.jpg` and
  `dense_matches_04.jpg` were inspected (five accepted pair groups, not five sheets).
  Sampled matches look plausible, but
  repeated grille ambiguity remains and there is no independent truth validation.
  These checks support the observations above, not ground-truth geometric accuracy.
- **Confirmed checks:** `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --no-sync pytest tests/test_refinement.py tests/test_refinement_cache.py tests/test_refinement_controls.py tests/test_refinement_inspection.py tests/test_refinement_validation.py tests/reconstruction -q` — **88 passed in 53.87 s**. Targeted Ruff check on `src/refinement`, these five tests, `src/__init__.py` and four refinement/validation scripts passed; formatting on 23 Python files passed; `uv lock --check` and `git diff --check` passed. Unscoped `uv run --no-sync ruff check` returned **1,943 pre-existing findings** under vendored `src/reconstruction/deps`; full-repository Ruff is not clean.

### Earlier multi-view refinement session (historical machine)

- Created `fix/recon-mv-refinement`, implemented separate `src/refinement/` APIs,
  `refine_multiview.py` / `namma-refine`, actual-PLY inspection, documentation and
  meaningful analytic optimizer/geometry tests. Full scene inference artifacts remain
  separate. No source captures, preprocessing selections or section predictions changed.
- Historical real Coorg learned graph: 660 candidates, 252 supported pairs, 29,409 tracks and
  78,861 observations. Whole tracks are split train/validation/test. First-pass test
  median/p90 disagreement improves 0.014908/0.055694 → 0.002722/0.012388; reprojection
  median/p90 improves 5.399/23.305 → 0.827/2.272 model pixels. Actual source-pixel
  clouds show significant entrance regression: these numerical improvements do not
  establish a good scene. User confirms severe multiple entrance layers and improved
  wall behind the person.
- Historical first-pass graph had eight anchored groups, including three unsupported views.
  Independent entrance window/ceiling groups remain a central weakness. Sparse
  texture anchors and a dense initialization-displacement prior were tested, exported
  and inspected, with persistent entrance layering. A first real LoFTR experiment
  at 0.9 confidence accepted no additional observations. A revised 0.5-confidence,
  reciprocal, broader cross-group matcher was not yet run on that historical machine;
  it has since run on the current machine as documented above.
- Historical outputs were not transferred; the current baseline was regenerated.
- The historical machine ran `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --no-sync pytest tests/test_refinement.py tests/reconstruction -q`:
  **57 passed**. Current-machine checks are listed above.

### Fresh Coorg execution and full-duration capture review

- **Recorded `25-10-26 23:17:26 IST`:** Recreated the missing local section outputs
  using the current four 36-view + four 24-view configuration at padded 518×518,
  bfloat16. The first command timed out after four completed sections; resumed
  their checked caches and completed the tail. Installed the already-declared
  alignment extra after a missing-SciPy error, then reran real alignment, revisit
  verification, ICP evaluation, export and benchmarking successfully.
- Final cloud again has **999,971 points from all 161 frames**. All seven primary
  handoffs pass. Independent identical-support median/p90 disagreement is
  **0.231584/0.816671 → 0.014350/0.061621** (93.8% median reduction). Actual PLY/NPZ
  equality, connected graph and camera/depth integrity checks pass.
- Visually inspected actual-PLY multi-angle RGB/section views and orthogonal/local
  diagnostics. Decoded all **12,907** original frames and inspected **216** upright
  one-second samples across the complete **215.44 s** video, all keyframe sheets,
  **20** camera comparisons (also excluding each query frame), and **16**
  confidence-removal/export-pixel comparisons. This is full-duration sampling,
  not viewing every source frame or interactive GUI inspection.
- **Newly localized issues:** TV, backing panel and console are badly incomplete
  despite clear 115–119 s capture; confidence filtering removes connected portions.
  Glass dining tabletop and thin furniture are also heavily lost. Entrance wall,
  door/window and upper trim remain bowed/layered. Floors/shell remain incomplete;
  global display tilt alone is not evidence of physical floor distortion.
- **Internal error:** Same-owner-section frames 112/113 (**160.192/162.207 s**)
  have **366** independent matched observations with normalized median/p90
  **0.2361/0.3550**. This local failure remains despite good pooled/handoff metrics.
- **Separate sources of sparsity:** Median/max keyframe gap is **1.516/2.016 s**;
  selected temporal coverage is complete but surface coverage/baseline is uneven.
  Each frame exports **6,211 pixels**, only **4.08%** of its content grid. Flattened
  evenly spaced pixel sampling produces visible patterned gaps independently of
  keyframe extraction. No denser-keyframe causal ablation was performed.
- Detailed findings, source-time references and diagnostic reproduction script:
  `outputs/coorg_bnb/section_alignment/inspection/REVIEW.md`. Start with
  `missing_surfaces_evidence.jpg`, `section_colored_views.jpg`,
  `camera_comparison_08.jpg` and the six `full_video_*.jpg` sheets in that directory.
  No application code changed and no tests were added/run for this execution review.
- **Timestamp:** `30-10-26 10:30:00 IST` (outcome 11:10)
- **Decision:** Show each room from inside with a look-around that turns only through
  directions filmed from its standing point. Supersample tour renders. Keep the
  free-viewpoint training terms as options; the final model is unchanged.
- **Reference:** “Free-viewpoint quality: solid surfaces and an in-room look-around” in
  [PLANS.md](PLANS.md).

### Earlier decision (29 Oct)

- **Timestamp:** `29-10-26 17:20:00 IST` (amended 21:50)
- **Decision:** Solve Coorg's cameras with the OPENCV lens model; move the trained splat
  onto re-solved cameras (`transfer_splat.py`) and fine-tune; tour video with a local
  floor.
- **Reference:** “Flat-floor check, corrected cameras for the entrance, and a robust tour
  video” in [PLANS.md](PLANS.md).

### Earlier decision

- **Timestamp:** `26-10-26 19:11:38 IST`
- **Decision:** Add a separate read-only loop-closure stage and compare VGGT loop chunks (A) with bundle adjustment (B) on identical held-out correspondences.
- **Reference:** “Loop closure for global camera drift (two compared methods)” in [PLANS.md](PLANS.md).

### Previous decision

- **Timestamp:** `25-10-26 14:12:41 IST`
- **Decision:** Use depth-scaled robust section registration with independent interior handoff validation, explicit endpoint stress reporting, verified revisit constraints and a global Sim(3) solve. Keep the first four 36-view sections and use four 24-view tail sections. Reject ICP corrections that do not improve held-out agreement.
- **Reference:** “Depth-scaled fitting and independent interior handoff validation” in [PLANS.md](PLANS.md).

## Current Progress

### Dense SfM and photoreal splatting on Coorg (`feat/dense-sfm-splat`)

- **Recorded `28-10-26 21:13:39 IST`:** 927 frames (4 per second plus the 161 geometry frames) were
  solved at 1080×1920.
  - GLOMAP with every retrieval pair folded the trajectory: false loops on repeated
    grilles and doors, 10–20% of the pairs, with 100–180° rotation error.
  - A three-pass solve fixed it: sequential → loops checked by rotation → loops checked
    by epipolar fit. The last pass also removed translated-grille false loops at the
    entrance.
  - Final cameras (`sfm_loops2`): 1.31 px, 3 small trajectory breaks, true loops fit
    to 0.97 px median.
- **Splat training (`train_sfm_splat.py`):** MCMC, per-image pose and colour corrections,
  coarse-to-fine resolution. Root causes found and fixed:
  - MCMC noise was not scale-normalized (≈ radius² too strong), which caused fog.
  - Gaussian sizes were unbounded; there was no screen-size pruning (near-camera
    floaters, out-of-memory errors).
  - Budgets above 1.6M were unstable for the whole house.
  - The best single model (`full_loops2_v6b`) scores 19.05/21.6 dB, SSIM 0.80.
- **Blocks:** entrance 0–74.5 s, living room 74.5–180 s, dining 180–216 s, each trained on
  the same cameras with the global holdout (25.8–29.3 dB colour-corrected on their own
  views).
  - Nearest-camera merge: 20.6 dB. Visibility-weighted merge: 24.4 dB (colour-corrected,
    at half resolution).
  - A 6k-step joint fine-tune gives 23.9 / 27.0 dB; a second 10k-step pass gives the final
    24.6 / 27.6 dB, SSIM 0.91. SH degree 3 is needed (SH2 −0.9 dB, SH0 −3.7 dB).
- **Blur filter experiment:** a third fine-tune without motion-blurred training frames tied
  (24.65 / 27.48 dB, SSIM 0.90), so `merged_finetune2` stays final. The 200 s and
  72–80 s weak spots are capture-limited (blurred or textureless source frames).
- **Further experiments (29-10-26):**
  - Bigger per-block budgets: worse for the entrance and living room, +0.2 dB for dining.
  - Monocular depth prior: −0.4 dB on held-out views, fewer floaters in offset views
    (2.65 → 2.35% of pixels), worse at the entrance.
  - **Densification (`densify_sfm.py`):** 834/842 extra frames (8 per second) registered by
    PnP into `sfm_loops2`, with a median of 1814 inliers. The previous model renders them at
    28.87 dB, the same as its training frames.
  - Fine-tuning on the dense frames plus the depth prior gives the new final model
    `merged_dense8_depth`. Further gains need a recapture: slower passes at 199–201 s and
    72–80 s, and a loop back from the dining room.
- **In-room look-around and free-viewpoint tests (30-10-26, recorded 11:10 IST):**
  - *Request:* the user asked for a room without black spots, smears or merged objects,
    and for a view from inside each room before the walkthrough.
  - *Diagnosis:* eye-level renders along the path match the video. A level 360° turn from
    a room's middle smears walls and leaves dark gaps under the ceiling. 88% of the
    Gaussians never show in a training view, but removing them
    (`prune_invisible.py`) changes nothing. The smears are visible Gaussians in the wrong
    place, in directions nobody filmed from there.
  - *Training tests (not adopted):*
    - Random background plus a flatness term plus depth prior 0.2 (`solid.toml`) scores
      25.46 / 27.22 dB and wins only 7 of 20 views.
    - MCMC regrowth lost 2–3 dB; relocating all dead Gaussians at once gave NaN. The
      trainer now stops on a non-finite loss.
  - *Tour:* part 4 is a look-around per room (the living hall gets two). It picks the
    standing point by its filmed arc and a render score that penalises close surfaces.
    It follows the phone's tilt and trims 20° off each end of the arc. Renders are
    supersampled 1.5×.
  - *Visual inspection:* contact sheets every 2 s of the new tour. All four look-arounds
    are clean: the entrance bay window and crocs; the sofa and coffee table; the TV wall
    with the dining room through the door; the dining table, laptop and chairs. The
    build-up no longer shows a hole in the hall floor (reveal distance 1.6 → 3 camera
    heights). Published as `results/coorg_bnb/coorg_tour.mp4` and
    `look_around_frames.jpg`.
  - *Checks:* `uv run --no-sync pytest -q tests/splatting tests/sfm`: 47 passed (CUDA
    tests on the A4000). Ruff passes on the changed files.
- **Entrance floor and tour video (29-10-26, recorded 22:20 IST):**
  - *Problem:* the user found a black hole in the tour's plan view at 1:09. The
    single-coefficient lens solve had sunk the foyer and mat-corridor floor
    0.25–0.3 camera heights, and the tour's one global floor cut it away.
  - *Tour fix:* the tour measures the floor locally and filters glossy-floor reflections
    and floaters.
  - *Camera fix:* cameras re-solved with the OPENCV lens model (`sfm_opencv`, 1.27 px;
    floor spread 0.144 → 0.059 camera heights), then densified (`sfm_opencv_dense8`,
    806/826 extra frames).
  - *New final model `opencv/finetune_2`:* the splat transferred and fine-tuned. Held-out
    25.39 / 27.37 dB, SSIM 0.904; worst view 20.3 → 21.2 dB (colour-corrected, half
    resolution); floaters 2.48%.
  - *Visual inspection:* `results/coorg_bnb/heldout_overview.jpg` (real | previous final |
    new final) and tour frames at the entrance, orbit and walkthrough. The entrance floor,
    mat and crocs show in the plan, and the 50 s door floater is gone.
  - *Failed attempts:* an incremental solve, floor-constrained BA, a piecewise similarity
    and a split focal length (see [SFM.md](SFM.md)).
- **Visual inspection (earlier):** `outputs/coorg_bnb/final/heldout_overview.jpg` (real frame |
  VGGT splat | new splat) and `flythrough_frames.jpg` from
  `outputs/coorg_bnb/final/coorg_flythrough.mp4` (1387 frames).
  - Sharp: furniture, curtains, inlays, grilles.
  - Remaining weak spots: a floater at the left edge of the 50 s door view, a soft shelf
    at 200 s, and the blank-ceiling pan at 72–80 s. The 113 s and 200 s held-out views
    are not better than the VGGT splat.
- **Web export:** pruning at opacity < 0.02 leaves 2.08M Gaussians with no PSNR change.
  The full-SH PLY is 491 MB; the 32-byte `.splat` is 63 MB (it loses view-dependent
  colour, −3 dB).
- **Checks:** `uv run --no-sync pytest tests -q`: 117 passed, 1 skipped, 1 xfailed (CUDA
  tests ran on the A4000). Ruff passes on the changed files.

### Gaussian splatting — authored, not executed

- **Recorded `27-10-26 02:46:18 IST`:** Added `src/splatting`, `src/rendering`,
  `configs/gaussian_splatting.toml`, an example scene manifest, root training/rendering/
  viewing scripts, CLI entry points, optional dependency groups and stage exports.
- The input contract requires aligned RGB, decoded VGGT camera-head world-to-camera
  extrinsics/intrinsics, refined camera-Z depth and world-space point maps. It
  records source frame IDs/timestamps, image transforms, scale and optional masks/
  confidence. Shapes, camera transforms and own-camera depth/reprojection agreement
  are checked explicitly. Paths support per-frame NPY and named/indexed NPZ arrays.
- Training-only bounded point sampling, multiview depth support, voxel fusion,
  outlier removal and nearest-neighbor scales seed fixed-camera RGB/SSIM/depth
  optimization. Budgeted adaptive refinement retains optimizer alignment. Checkpoints
  save parameters, optimizer/refinement/RNG state, input fingerprints and versions.
- Export includes standard full-SH Gaussian PLY, metadata, numeric metrics and
  reference/render previews. The shared renderer produces RGB/alpha/camera-Z depth;
  the server-side Python/Viser viewer uses it for view-dependent appearance.
  The integer-centre VGGT to half-integer gsplat raster convention is converted
  explicitly at the rendering boundary.
- Tests are written for file/camera contracts, geometry filtering, holdout exclusion,
  budgets, SH PLY and Adam checkpoint continuation, NaN-safe losses, topology state,
  real CUDA training/rendering and raster pixel-centre alignment. These were not run
  on the authoring machine; development-server results are recorded above.
  No fake renderer or substitute model was used.
- [SPLATTING.md](SPLATTING.md) documents the exact contract, API, server commands,
  outputs, limitations and verification steps. The lockfile has now been resolved
  on the development server.



### Loop closure on Coorg (`feat/LoopClosure`)

- **Recorded `26-10-26 20:25:16 IST`:** `close_loops.py outputs/coorg_bnb/section_alignment
  --output-dir outputs/coorg_bnb/loop_closure` ran all arms on the A4000. The section
  directory was read-only; every artifact is under `outputs/coorg_bnb/loop_closure/`.
- 494 DINOv2 candidates, 24 verified loops (5 chunk centres / 13 train / 6 held out).
  The repeated-structure guard rejected every true wide-baseline living-room loop, so a
  non-planar override was added. Measured planar fraction was 0.30–0.38 for true loops
  and 0.79–0.98 for grille/inlay false positives. Match images were inspected.
- No verifiable dining→living loop exists. An exhaustive scan of 178–214 s against
  77–146 s found 0 epipolar inliers, and LoFTR indoor found no matches.
- Method A accepted 3/5 loop edges (0↔2, 2↔3, 2↔4); all adjacent held-out checks still
  pass after optimization. B from baseline: inlier reprojection 2.53→1.07 px.
  Normalized held-out loop disagreement 0.0458→0.0413; sequential 0.0166→0.0107.
  A alone and M did not improve the held-out metrics. Full table in
  [LOOP_CLOSURE.md](LOOP_CLOSURE.md#coorg-results-26-10-26-2025-ist-a4000).
- Square-walls diagnosis: frames 0–160 s lie within ±10° of the house axes, while
  frames from 162 s sit at +31–35°. The 160.2→162.2 s transition has 407 feature
  matches, so the turn is image-supported, and the prior does not override it.
- Actual-PLY inspection (`inspection/topdown_comparison.png`, seven camera slices):
  the arms are visually almost identical. The doubled 171 s wall, the dining geometry
  crossing the TV wall and the 158 s pillar layers persist.
- Checks: `uv run --no-sync pytest tests/reconstruction tests/loop_closure -q`
  **60 passed**. Ruff check/format and `uv lock --check` pass. Real VGGT, DINOv2 and
  ALIKED/LightGlue inference ran. No GUI viewer was opened.

### Coorg section alignment after inspection of the initial outputs

- **Recorded `25-10-26 14:23:56 IST`:** Completed on the user-created
  `fix/recon-section-alignment` branch. The motivation was the initial Coorg BnB
  cloud's warped/duplicated surfaces, detached dining fragments and inconsistent
  camera/depth estimates when compared with the source video frames.
- All six initial **36-view, 518×518, bfloat16** sections ran on the A4000. Peak
  allocation was **9.96 GiB**, with **12.21 GiB** reserved. Their last connection
  failed independent support checks; neither ICP nor simply shortening the last
  window repaired the already-distorted preceding section. Superseded predictions
  remain under `section_alignment/experiments/`.
- The final configuration preserves 36-view starts **0,25,50,75**, followed by
  24-view starts **100,113,126,137**, covering all **161** source frames. The smaller
  windows peaked at **9.37 GiB allocated / 13.30 GiB reserved**. These are measured
  PyTorch allocator peaks, not estimates of minimum GPU capacity. Actual image
  content is **294×518** within each padded square.
- Saved `outputs/coorg_bnb/section_alignment/point_cloud.ply`: **999,971 RGB points**,
  exactly **6,211 per source frame**, with matching NPZ confidence, source pixel,
  frame/owner identity, cameras and scaled z-depth. Coordinates use the first
  section's arbitrary scene frame/scale; no floor correction or fusion is applied.
- Registration uses exact shared source pixels, frame/cell-balanced evidence,
  depth-scaled RANSAC/weighted Umeyama and robust refinement. Independent whole
  interior frames validate owner handoffs; shared endpoints are separate stress
  observations and are never used for fitting. Four conservative image revisits
  were reverified using real CPU ALIKED/LightGlue and broad depth-valid/3D support,
  producing **six section-pair measurements** (some source frames belong to two
  sections), including two non-adjacent 0–2 constraints.
- The final **8-node, 13-edge** graph is connected (7 adjacent + 6 revisit
  measurements). Robust objective fell **0.014445 → 0.003561**. All **seven**
  post-optimization primary handoffs pass: normalized median **0.0078–0.0497**,
  p90 **0.0136–0.0965**. This is section-level consistency, not ground-truth accuracy
  or proof that every surface/loop closes perfectly.
- **ICP decision:** Tested robust multiscale point-to-plane ICP on every adjacent
  overlap. **0/7** candidates were retained: six failed the required held-out
  improvement and one exceeded the allowed translation correction. The final
  graph/export therefore uses robust Sim(3) registration without ICP corrections.
- **Independent comparison:** Real ALIKED/LightGlue tested 46 adjacent/owner-boundary
  pairs; 43 supplied **6,937 identical confidence-eligible feature correspondences**
  in both old and new reconstructions. Distances divide by one camera-to-observation
  median per method (**0.52693 old / 0.91638 new** arbitrary units), preserving
  similarity-scale invariance. Pooled normalized median/p90 fell
  **0.23158/0.81667 → 0.01435/0.06162**: **93.8% median reduction**. On **1,101**
  owner-boundary observations, median/p90 fell
  **0.18310/0.35371 → 0.01220/0.05437**. One boundary pair (frames 55–56) has only
  two eligible feature matches; dense held-out shared-frame evidence is recorded
  separately rather than claiming strong independent feature evidence there.
- **Visual inspection:** Read the actual final and original PLYs. Inspected RGB and
  section-colored renders from four angles, common top/side plots, all seven
  boundary correspondence plots, per-section geometry and the camera trajectory.
  Entrance/living/dining geometry and furniture are substantially more recognizable;
  the earlier exploded/smeared footprint is much more coherent. Bowed/doubled wall
  layers and offsets persist around the large wall/door region. At boundary 4/5,
  endpoint-stress median/p90 remain **0.215/0.312**; several globally evaluated
  revisit held-out medians remain **0.085–0.130**. These are retained diagnostics,
  not hidden by observation fusion. The common-display similarity has only
  **113/1,800** supporting calibration samples and is visualization-only; it does
  not enter graph optimization, export or the numerical benchmark.
- **Integrity and review:** Exact actual-PLY XYZ/RGB readback; every source frame
  contributes; proper rotations/positive section scales; camera inverses and
  scaled camera-z depths agree. Independent reviewer additionally checked every
  exported point/color/depth against its original owner-section pixel. No averaging,
  hidden fusion or cross-owner mixing was found. Parallel implementation agents
  and an independent reviewer were used; identified direction, unit, support and
  cache-provenance defects were fixed before the final export.
- **Checks:** `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --no-sync pytest tests/reconstruction -q`:
  **52 passed**. Ruff checks/formatting, `uv lock --check` and `git diff --check`
  pass. Real inference, feature verification, Open3D ICP and headless actual-PLY
  inspection ran; no interactive GUI was opened. Commands/contracts are in
  [the section-alignment guide](RECONSTRUCTION.md#high-resolution-section-alignment).

### Floor alignment after user review

- **Recorded `21-10-26 16:05:39 IST`:** Real SegFormer-B2 ADE20K floor/rug masks
  were inferred for all 197 views. Visually inspected both
  `outputs/<capture>/floor_diagnostics/floor_masks.jpg` sheets: visible floor/tiles
  are generally detected, but masks can omit rug areas or contain boundary errors.
  Coorg's original local floor normals differed by up to 18 degrees.
- Added optional `floor` dependencies, public floor-estimation/transform APIs and
  root `align_floor.py`. All original reconstruction artifacts are retained.
- Saved `outputs/room_m_block/floor_aligned/point_cloud.ply` using one global rigid
  transform, and `outputs/coorg_bnb/floor_aligned/point_cloud.ply` using per-view
  constraints. Each still has **1,000,000** RGB points and unchanged per-point
  confidence, source frame index and pixel identity. Both use Z-up, floor Z=0,
  arbitrary scene units; unrelated scenes do not share an XY origin or metric scale.
- Room supplied **7/36** reliable local planes, used only for diagnosis; its global
  rigid transform leaves relative geometry unchanged. Coorg supplied **90/161**
  reliable planes; the remaining 71 use source-time interpolation/extrapolation.
  The longest gap between reliable Coorg anchors is **27.18 s**.
- On Coorg's reliable-view fitting samples, median / p95 floor residual fell
  **0.01693 / 0.06824 → 0.000840 / 0.005185**. On all **736,706** confident semantic
  floor pixels (including rejected/interpolated views), median / p90 / p95 fell
  **0.01708 / 0.05843 / 0.07504 → 0.001017 / 0.009548 / 0.04554** scene units.
- Real ALIKED/LightGlue correspondence diagnostic: **36** adjacent-frame pairs,
  **7,773** matched confident 3D observations; median / p90 disagreement was
  **0.12430 / 0.54203 → 0.12699 / 0.54342**. Floor consistency improves, but general
  registration accuracy does not; per-view corrections can move walls/objects.
- Verified proper rotations, exact source colors/confidence/frame/pixel provenance,
  camera/extrinsic consistency, transformed plane equations and real PLY readback.
  Maximum sampled within-view distance change is **1.20e-7** scene units (float32).
  Inspected both `floor_aligned/floor_comparison.png` headless plots: Coorg's
  dominant floor band is much tighter, with residual outliers. Room's leveled
  geometry is identical before/after. No GUI viewer or tests were run.
- Full process, reproduction commands, assumptions and artifact contracts are in
  [the reconstruction guide](RECONSTRUCTION.md#floor-detection-and-alignment).
- Ruff lint/format checks on the floor module, public exports and both root scripts,
  `uv lock --check` and `git diff --check` pass. The public transform function exactly
  reproduces both saved aligned clouds. Real inference through the new segmentation
  function exactly reproduces the inspected Coorg view-0 floor mask.

### GPU capture execution

- **Recorded `21-10-26 12:54:56 IST`:** `git pull origin feat/reconstruction`
  fast-forwarded `6018f86` to `175fb6f`; active branch is `feat/reconstruction`.
- Installed preprocessing dependencies with `uv sync --extra revisits --group dev`,
  then ran `uv run --extra revisits namma-preprocess videos/room_m_block.mp4` and
  `uv run --extra revisits namma-preprocess videos/coorg_bnb.mp4` separately.
  Outputs reproduce the 36/161 geometry and 101/399 appearance counts below.
  Revisit inference used CPU because the initial CUDA 13 PyTorch build was
  incompatible with driver 535.309.01; both passes completed successfully.
- Visually inspected `debug/room_m_block_keyframes_00.jpg` and
  `debug/coorg_bnb_keyframes_00.jpg` under the corresponding preprocessing outputs.
  Exports are upright; later Room views visibly retain physical phone roll.
  Coorg's first sheet shows the door/window/floor sweep and its low-texture labels.
- `uv sync --extra revisits --extra reconstruction --extra viewer --group dev`
  now installs the official Linux CUDA 12.6 builds, PyTorch **2.14.1+cu126** and
  torchvision **0.29.1+cu126**, plus Open3D **0.20.0**. A real CUDA matrix
  multiplication passes on the **NVIDIA RTX A4000 (16 GB)**.
- Room: all **36 views** jointly inferred at **518×518**, **bfloat16**.
  Coorg: default 518 resolution failed with CUDA out-of-memory; retry with
  `--image-size 252` jointly inferred all **161 views** at **252×252**, **bfloat16**.
  Neither run drops frames or merges independently inferred chunks.
- Each capture's `outputs/<capture>/reconstruction/` contains `predictions.npz`,
  `metadata.json`, `preview.json`, `point_cloud.npz` and `point_cloud.ply`.
  Both clouds have **1,000,000 RGB points**, use depth-derived geometry, discard
  the bottom confidence quartile, and include observations from every input view.
  Each PLY is **25.75 MiB**. Units are arbitrary scene units, not metres.
- Artifact validation: source frame IDs/order exactly match the preprocessing
  geometry pool; depth shapes are `[36, 518, 518]` / `[161, 252, 252]`; camera
  matrices and cloud XYZ/confidence are finite. Real Open3D PLY readback matches
  saved NPZ XYZ and RGB exactly for both captures.
- Added root `view_point_cloud.py`, a thin CLI around the existing Open3D viewer.
  Per user instruction, no tests are added or run and the viewer is not executed.
  Interactive reconstructed-scene quality remains unassessed.
- `uv run --no-sync ruff check view_point_cloud.py`,
  `uv run --no-sync ruff format --check view_point_cloud.py`, `uv lock --check`
  and `git diff --check`: passed.

### Camera-traversal viewer (26-10-26 11:20:28 IST)

- Added `--follow-cameras` to `view_point_cloud.py` to play saved clouds along
  VGGT, section-aligned or refined camera poses at 3 fps. Camera artifacts are
  auto-discovered beside the cloud or can be passed explicitly. Focused tests pass
  (**6 passed**); interactive playback remains for the user to confirm.

### Reconstruction interface (initial verification, 21-10-26 12:08:13 IST)

- **Recorded `21-10-26 12:08:13 IST`:** `VGGTInference` loads lazily and exposes
  reusable `load()`, `predict()` and `unload()`. It supports one image or ordered
  multi-view input, CUDA precision selection and optional first-image tracking queries.
- CPU outputs include depth/confidence, direct point maps/confidence, depth-derived
  world points, camera encodings/iterations, model/original intrinsics, inverse poses,
  optional tracks and source provenance. Coordinates and arbitrary scene units are
  explicit in [the reconstruction contract](RECONSTRUCTION.md).
- The preprocessing adapter consumes `load_result()`, defaults to geometry frames,
  preserves clip/PTS order and source timing/rotation, and records model-specific
  resize/padding transforms. The preprocessing source and existing capture artifacts
  are unchanged. All selected views run jointly; there is no unaligned chunk merging.
- `get_recon.py` / `namma-reconstruct` export processed arrays, metadata, preview
  settings and coloured point clouds. `--no-view` supports headless export;
  `--view existing.ply` loads only Open3D, without Torch or model weights.
- `uv lock --check`: passed. `uv sync --extra revisits --extra reconstruction`:
  passed, retaining existing revisit dependencies. Actual upstream VGGT model-class
  and camera-decoder imports pass without instantiating a model.
- `uv run --no-sync pytest tests/reconstruction -q -ra`: **8 passed, 1 skipped in
  13.69 s**. Real short-video preprocessing/handoff, relocatability, image transforms,
  analytic camera/depth reprojection, confidence filtering, NumPy/JSON serialization,
  query validation, CLI validation and lazy imports are covered without model inference.
- `uv run --no-sync ruff check src tests get_recon.py preprocess_capture.py --exclude src/reconstruction/deps`:
  passed. Formatting checks on new modules/tests/public exports and root script pass.
  Root CLI help and `git diff --check` pass.
- The real Open3D RGB PLY round-trip test was initially skipped: the 382.2 MiB Open3D wheel
  download exceeded both the 120 s and 300 s installation timeouts. No fake viewer
  substitutes for that check. Interactive GUI viewing and visual reconstructed-scene
  inspection were not run at that stage. Pretrained CUDA inference was deferred
  until this GPU-machine execution request; see the newer results above.

### Frozen preprocessing results

- **Recorded `21-10-26 03:09:09 IST`:** Round-three corrections are implemented and both
  full captures rerun. See [review results and every accepted pair](PREPROCESSING_REVIEW.md)
  for before/after metrics, trigger histograms, labels, timings and debug image paths.
- Ingest was independently checked by the user: exact source PTS for all 2,426 /
  12,907 observations and four geometry exports pixel-identical to FFmpeg. Those
  decoding conventions remain unchanged. Source videos remain unchanged and GPS tags are not copied.
- Whole-frame eigenvalue floors exclude noise corners before cell occupancy;
  reliability uses eight consistent tracks over three cells, not a survival gate.
  Schema 2 adds per-frame edge fraction and re-blur loss. `low_texture` is informational,
  never a selection quality failure, and has separate info intervals.
- `uv sync --extra revisits` installed real inference dependencies and retained dev
  dependencies. Cached weights ran on the 4 GB RTX 3050 using **CUDA**, without fallback.
- `HF_HUB_OFFLINE=1 uv run --extra revisits pytest -q -ra`: **28 passed, 1 xfailed,
  0 skipped, 1 upstream warning in 56.52 s**. The expected failure transparently
  records the ambiguous pure per-frame blur label at 49.5 s; the full pipeline
  flags it with temporal context. Real revisit and cross-building negative tests ran.
- Additional focused cache/splice-report assertions passed: **2 tests in 22.27 s**.
- `uv run --extra revisits ruff check src tests/preprocessing preprocess_capture.py`: passed.
- New fixtures include the metadata-stripped 480-frame ceiling cut at 72–80 s,
  and eight upright analysis PNGs with source timestamps listed in their README.
  Tests now enforce exact 256-frame decoding, positive ~66.6 ms timing flags and
  spatial rejection of >=50 clustered real correspondences versus an equal spread set.
- Added five metadata-free 576×1024 revisit PNGs. The real door positive accepts
  >=50 unambiguous inliers; both reviewed window controls reject. The real splice
  produces exactly one unsupported link and no supported cross-boundary edge.
- The self-match guard uses normalized ALIKED L2 distances, a **0.8 ratio** and a
  **32 px** exclusion radius on both images. Only unambiguous matches contribute
  geometric inliers/spread. Each edge records `ambiguous_matches`; the report has
  `revisits.rejected_repetitive` and per-pair raw/filtered diagnostics.
- Probe, score and select resumed on both videos; their artifact hashes are
  unchanged. Legacy migration used source provenance verified before editing;
  future invalidation uses pass-specific module/record hashes. Only link/export ran.

### Current capture results

| Capture | CSV rows | Geometry | Appearance | Sequential | Revisit | Components |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `room_m_block` | 2,426 | 36 | 101 | 35 | 0 | 1 |
| `coorg_bnb` | 12,907 | 161 | 399 | 160 | 4 | 1 |

- Both sequential graphs are connected before adding revisit edges. Coorg tracking
  breaks dropped **19 → 0**, and its 72–79 s geometry count **20 → 10**. Room's
  8.8–14 s geometry count dropped **15 → 5**. Neither capture has weak-link items.
- All four reviewed false-blur observations now receive informational low texture.
  Coorg has four low-quality intervals and seven separate low-texture info intervals;
  Room has no low-quality intervals. The 5 s sharp observation also gets low texture
  information, not a quality failure. The 25 s and 140 s examples remain unflagged.
- Real DINOv2 retrieval found zero Room candidates above the configured similarity
  threshold, and 28 Coorg candidates; filtered geometry verification accepted **4**
  rather than 18. Fourteen previously accepted pairs are now rejected: all thirteen
  grille links and one luggage link with only 49 unambiguous matches. Thresholds
  were not loosened to preserve it.
  Every accepted pair is outside the 10 s temporal exclusion and has a debug image.

### Inspection and measured timings

- Inspected all four current match images: two shared-door/key/sconce pairs and
  two shared-luggage/table/trim pairs. All previously accepted grille matches were
  rejected. Pair IDs, before/after inlier and ambiguity counts, and current image
  paths are in the review document. Rejected stale match images were cleaned up.
- The user-labelled PNGs are upright and preserve the source observations. The
  49.5 s door cannot be reliably separated from sharp doors using the chosen
  per-frame re-blur measure at 640 px; this is explicitly documented, not overfit.

| Capture | Probe / score / select | Link (CUDA) | Export |
| --- | --- | ---: | ---: |
| Room | Resumed, unchanged | 37.88 s | 46.37 s |
| Coorg | Resumed, unchanged | 182.19 s | 240.26 s |

## Blockers

- All selected splats are generated and viewable. Held-out smearing/doubled surfaces
  and coverage gaps remain; fixed-camera appearance fitting does not resolve upstream
  pose/depth errors. The chosen Coorg inputs are original section-aligned exports,
  not multiview-refined geometry. The 60k extension has completed. Real
  keyboard/reset/speed controls were browser-tested; mouse orbit/pan remains Viser's
  implementation and has not been independently exercised here.
- Whole-scene multi-view refinement is not qualitatively acceptable: distinct
  entrance/upper-wall layers and holes persist. Follow the checklist and visual
  acceptance criteria in [REFINEMENT.md](REFINEMENT.md); improved held-out metrics
  are insufficient for acceptance.
- Coorg's dining wing (≈162–215 s) has no image-verifiable loop to earlier rooms, so its
  ≈30° yaw offset and the resulting TV-wall interpenetration cannot be closed from this
  capture. A recapture that walks back from the dining room into the living room is needed,
  or the user can confirm whether that wing is genuinely angled.
- Remaining wall layering is partly per-frame VGGT depth error on plain walls and
  reflective/translucent regions; camera-only optimization cannot remove it.

- Coorg's initial section-alignment benchmark is met, but residual within-section
  warping, endpoint pose/depth outliers and conflicting revisit measurements remain.
  A single similarity per section cannot remove these. Do not advance to observation
  fusion or multi-view geometry correction until the user explicitly requests it.
- Floor constraints assume one flat storey. Semantics/depth errors remain, 71 Coorg
  views lack an accepted local plane, and per-view leveling is not bundle adjustment.
  Further consistency requires actual multi-view optimization, not more flattening.
- Agent headless actual-PLY review is complete for the new section export. User
  interactive review remains pending; the standalone GUI viewer has not been run.
- Coorg's full 161-view geometry pool exceeds the A4000's memory at 518 resolution.
  A complete joint reconstruction is available at 252 resolution; the implemented
  overlapping-section strategy now also supplies a complete 518-resolution export.
- No preprocessing execution or dependency blockers remain for the supplied SDR videos.
- The development server and actual refined VGGT files are inaccessible. Dependency
  resolution/CUDA compilation, lint/tests, actual file integration, viewer operation,
  memory/performance and real-capture splat quality remain unverified. No visual
  inspection of splatting output has been performed. Resolve the lockfile on the
  development server before using locked dependency workflows.
- No execution or dependency blockers remain for the supplied SDR videos.
- Per-frame blur classification is ambiguous for the labelled 49.5 s door at
  analysis resolution; the full pipeline uses context. Conservative self-similarity
  filtering can discard true loop links, as observed for one luggage pair.
- HDR conversion remains outside the implementation; HDR inputs fail explicitly.

## Next Actions

1. User review of corrected navigation and the completed 30k/60k comparison.
   Assess pose/depth consistency and coverage before further appearance fitting;
   extra training did not remove held-out reconstruction artifacts.
1. Review `uv run --no-sync python view_point_cloud.py outputs/coorg_bnb/section_alignment/point_cloud.ply`.
   RGB/section-colored renders and the detailed inspection are under
   `outputs/coorg_bnb/section_alignment/inspection/`.
2. Use `section_benchmark.json`, graph/held-out/stress diagnostics and the source
   video to review remaining registration and within-section errors.
3. Await explicit user direction before multi-view observation fusion, surface
   generation or navigation work. Preserve frozen preprocessing and provenance.
1. On the development server, resolve splatting dependencies and run the documented
   lint, CPU and real-CUDA tests; record failures and actual versions.
2. Map the actual refined VGGT output layout to the documented manifest. Train a
   representative capture, inspect held-out previews and the viewer, and record
   quality/memory findings before declaring this stage verified.
3. Retain preprocessing follow-ups: review accepted revisit images, consider richer
   blur evidence if needed, and integrate reconstruction through `load_result(output_dir)`
   while preserving source/candidate provenance.
