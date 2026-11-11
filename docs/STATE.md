# Project state

Timestamps use `DD-MM-YY HH:MM:SS IST`, with 24-hour time in Indian Standard Time (`Asia/Kolkata`, UTC+05:30). Keep this document as the current snapshot; retain decision history in [PLANS.md](PLANS.md).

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

### Preprocessing — previous verified results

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
- No execution or dependency blockers remain for the supplied SDR videos.
- Per-frame blur classification is ambiguous for the labelled 49.5 s door at
  analysis resolution; the full pipeline uses context. Conservative self-similarity
  filtering can discard true loop links, as observed for one luggage pair.
- HDR conversion remains outside the implementation; HDR inputs fail explicitly.

## Next Actions

1. User review of corrected navigation and the completed 30k/60k comparison.
   Assess pose/depth consistency and coverage before further appearance fitting;
   extra training did not remove held-out reconstruction artifacts.
3. Retain preprocessing follow-ups: review accepted revisit images, consider richer
   blur evidence if needed, and integrate reconstruction through `load_result(output_dir)`
   while preserving source/candidate provenance.
