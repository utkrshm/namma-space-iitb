# Project state

Timestamps use `DD-MM-YY HH:MM:SS IST`, with 24-hour time in Indian Standard Time (`Asia/Kolkata`, UTC+05:30). Keep this document as the current snapshot; retain decision history in [PLANS.md](PLANS.md).

**Last updated:** `18-12-26 21:20:00 IST`

## Auditorium collision mesh + Recast walk, SJT ReSplat — 18-12-26

**21:20 IST:**
- **Auditorium collision mesh:** TSDF-fused ReSplat rendered depth from 903 frames: every context view plus held-out frames ≥21 dB, alpha ≥0.8, 3 cm voxels, 10 m cap. Scale is 1.925 m per COLMAP unit, set by a 1.5 m median camera height. The seat-row pitch of about 0.9 m agrees with it.
- **Walked floor:** the floor under the walker is almost never seen, so `walked_floor.py` adds floor ribbons under all 942 cameras and carves the walker's body space out of the mesh. The ribbons connect consecutive cameras and any cameras within 1.2 m of each other.
- **Navmesh:** Recast (`recast-navigation` 0.44 WASM) built 20,691 triangles. Agent settings: radius 0.12 m, climb 0.25 m, height 1.6 m, cell 4 cm.
- **Recast pitfalls:** this WASM build crashes with out-of-bounds access when detail sampling is below 1.0 m spacing or 0.25 m error, and 128-cell tiles drop polygons on this mesh. Use 64-cell tiles.
- **Route:** Detour planned one 26 m route, up the central aisle, across the back and down the left aisle; all 10 legs reach their targets.
- **Video:** the collision-mesh + navmesh walk preview (`outputs/resplat_auditorium/walk/walk_mesh_preview.mp4`) has been sent to Telegram.
- **SJT ReSplat:** uses the drift-corrected `sjt_v2/sfm` poses. The model only accepts landscape input, so the portrait images go in rotated 90° clockwise with matching cameras. Windows are 30 frames; 60-frame windows scored 16.7 dB against 23.5 dB on the same frames. 71 of 83 windows are done: 994 held-out frames, mean 26.29 dB. Panels and the chart are in `outputs/resplat_sjt/report`.
- **Blocker:** the machine stalled from about 08:52 to 20:56. The TSDF job took 742 min wall for 22 min of CPU. Since then `nvidia-smi` reports "Unable to determine the device handle… Unknown Error". A GPU reset or reboot needs sudo.
- **After the reset:** run `outputs/resplat_auditorium/after_gpu.sh`. It finishes the SJT windows, renders the splat side of the walk and composites the final side-by-side video. `walk/render_splat.py` has not been run yet.

## Auditorium — COLMAP + ReSplat (feed-forward) experiment, 17-12-26

**22:30 IST:** Ran plain COLMAP 4.2.1 on the 967 auditorium ingest keyframes (`utkarsh-r2-submission/outputs/auditorium/ingest/images`): GPU SIFT, one OPENCV camera, sequential matching (overlap 15) plus the earlier DINOv2 retrieval pairs, incremental mapper. One model with 942/967 registered (frames 515–539 dropped), 200k points, 0.42 px reprojection error, 80 min. Then ran ReSplat (ECCV 2026, `cvg/resplat`, installed at `~/r2-tools/resplat` with torch 2.11 cu128) on 16 windows of 60 registered keyframes. Context views were picked by farthest-point sampling, and every other frame in the window was held out. On the 686 frames held out by both variants: 16-view model 25.92 dB / SSIM 0.898 / LPIPS 0.228; 8-view model 24.40 / 0.877 / 0.220. The 16-view model won 14 of 16 windows on PSNR. Both ran at 448×832 because the A4000 runs out of memory at 512×960, about 1.5 min per window. Each window is a separate local splat, not a whole-scene model. Window-edge frames outside the input views render as fog. Not adopted; the deployed splat is unchanged. Outputs, panels and scripts: `outputs/resplat_auditorium/{report,runs,run_colmap.sh,run_resplat.sh}`.

## Live capture — mesh experiments, 17-12-26

**All-extra full-scene experiment, 07:30 IST:** Built two full-scene 4 cm/6 m TSDFs under `outputs/spacegen/final_capture/mesh_experiments/all_extras/`, each from 4,662 original training frames and one additionally from all 3,960 reslice frames with available RGB/depth (80 of 4,040 missing). The extra frame depths are monocular aligned, and all 3,960 were included without the earlier quality screen. 103 original keyframes withheld from both core inputs but extras include adjacent observations. On those 103 targeted views (four windows), near-depth hit coverage changed 99.25→99.21%, fraction within 10 cm 49.43→48.45%, mean absolute hit error 43.9→46.0 cm; foreground (>8 cm in front) decreased 15.48→9.88%. The first auditorium view lost the very-close obstruction but several lift/lobby views gained wrong surfaces. 596-view broad check mostly contains training frames and is descriptive only. Both candidate meshes are 6 m reconstructions, not the deployed near/far combined method; the deployed mesh had 67.48% within 10 cm on the same held-out near-range pixels. Do not adopt: mixed local improvements, large lift regressions and unvalidated full-scene geometry. See `comparison.png`, `evaluation.json`, `evaluation_broad.json` and `run_summary.json`; original viewer is unchanged.

**Additional-frame experiment, 07:00 IST:** In four lift/auditorium windows, 374 reslice frames remained after excluding ±0.5 s around 103 held-out original keyframes. 364 had enough comparable depth samples; 291 passed a screen against the two nearest-in-time training-keyframe depths (median absolute error <0.12 m and agreement ≥60% within max(0.1 m, 5%)). These extra depths are aligned monocular estimates, not new multiview depth. Controlled 4 cm/3 m local fusion rebuilt 687 original training frames alone and with 250 / 291 screened extras. On held-out 0.1–3 m pixels, adding 250 improved hit coverage by 0.18–0.32 percentage points but reduced fraction within 10 cm in all four windows: auditorium 75.99→74.41% and 60.69→58.45%, lift 92.96→91.98% and 93.74→93.04%. Mean hit depth error also increased in all four. Local candidates retained major missing walls beyond 3 m. `outputs/spacegen/final_capture/mesh_experiments/extras/{selection.json,evaluation.json,comparison.png}`; preserve deployed mesh. Held-out depths are correlated with train depth/poses, and frame screening checks depth consistency rather than independent pose truth. 3–6 m diagnostics from the 3 m-limited meshes are out-of-support, not valid far-surface estimates.

The deployed mesh remains `/home/utkarsh/final_capture/mesh/combined/mesh_2m.ply`. CPU-only tests against 103 near-range fused-depth held-out views found the original 3 m-only mesh `/home/utkarsh/final_capture/mesh/t3_current/mesh_2m.ply` eliminates a near-camera obstruction at 08:22. On reliable reference pixels its mean coverage was 99.64% vs 99.75% in the 08:00–09:30 window, 95.39% vs 95.41% around 15:20–16:20; other windows are in `outputs/spacegen/final_capture/mesh_experiments/visibility/near_metrics.json`. A further 596-view entire-capture test found near-only hit coverage decreased from 97.14% to 94.05% at 3–4.5 m and from 96.67% to 91.09% at 4.5–6 m, despite lower hit-only depth error. It fails the user's full-coverage adoption condition; do not replace deployed mesh. Report: `outputs/spacegen/final_capture/mesh_experiments/fullscene/REPORT.md`. Hit coverage counts any first ray intersection, even one inconsistent with reference depth; depths are fused predictions, not independent survey. Its separately exported floor-frame `near_floor.glb` remains experimental and the current viewer is unchanged. `near_compare.jpg` shows RGB, fused depth and both raycasts.

Dense local 2 cm/4 cm TSDF tests (684 source views, 103 held out) reduced near-depth first-surface disagreement but have holes and do not solve wall coverage; neither was adopted. The visibility-removal candidate lost too much coverage; a later near-plus-combined candidate duplicated geometry. The structural plane fit was rejected. All alternatives and reports live under `outputs/spacegen/final_capture/mesh_experiments/`. The first visibility script's behind-depth test was incorrect and must not be used.

## Live capture — experimental trajectory checkpoint

`outputs/spacegen/final_capture/rescue/bridge/` contains `sparse/` (original portrait OPENCV images, COLMAP world-to-camera) and `trajectory.csv` (source frame, seconds, estimated metres from first camera, +Y up, camera-to-world quaternion xyzw and landmark support). Re-read model passed `is_valid`: 4,808 cameras, 196,826 points, 1.46 px filtered mean error; 36 views below 30 observations. Do not connect navigation across suspect jumps without review (454.60, 540.63, 541.27, 953.57, 1278.73, 1446.20, 1446.47 seconds).

Starting from GP3 with fixed video OPENCV calibration, the CPU Ceres experiment optimised cameras and landmarks using robust visual errors and short phone displacements gated by visual direction and speed. Missing support gets a weak zero-motion prior; bridge pass strengthened large adjacent residuals. Both capped solves are checkpoints. Phone rotations supply the up direction, and drifting phone coordinates are not global control points. Visually reviewed `stairs.jpg` and `bridge.png`: both ascents and returns appear (0.92/1.09 m median rises); an earlier rise around minute 7 needs verification. No target stair heights used. Scale is approximate.

Recheck with `uv run --project spacegen --no-sync python outputs/spacegen/final_capture/rescue/check.py bridge`. Median error on 89,513 observations excluded from refinement fell from 2.78 to 1.39 equivalent pixels; 5,954 on tracks spanning >120 s from the tested observation went from 3.34 to 1.53. These observations participated in initial mapping, so neither test independently certifies loop closure. Splat preview queued using bridge poses and shared 960px undistorted images; training unverified.

**SJT merge repair:** `spacegen.splat.transform_gaussian_vertices` applies Sim(3) to
positions, log radii and wxyz rotations. Rebuilt group 00 separately with
`uv run --no-sync python -B outputs/sjt/recovery/mergecheck/check.py`. Visually checked
`outputs/sjt/recovery/mergecheck/run_hf59pef_/joined.jpg`: frame 00100 shows the corridor
instead of grey (13.64 → 16.56 dB), but p1_001 remains blurry. Original merges unchanged.

## SJT local calibration and independent clip processing

- Six CPU GLOMAP solves on the same cached verified graph compared fixed vs refined intrinsics in three 120-view windows. All registered 120/120. The first overlap (269.39–289.98 s) still failed: held-out p90 centre/heading disagreement was 54.8%/9.0° fixed and 55.6%/10.8° refined. The second passed for both (1.48%/0.82° fixed; 2.81%/1.59° refined). Twenty-three of 70 shared views were held out per test. See `outputs/sjt/part1/local-calibration/report.json`.
- Fixing intrinsics did not resolve the early failure. The 60 fps source is continuous around 268.8 s, but chained optical flow found no reliable full-span track across 268.38–269.39 s, even at native cadence. More frames alone are unlikely to fix that bridge.
- Parts 2–4 completed independent CPU/GPU SfM. All blocks registered every selected view, but none passed the held-out overlap check. Position/rotation p90: Part 2 **7.7% / 3.7°**, Part 3 **112.3% / 81.6°**, Part 4 **31.5% / 3.7°**. Reports are under `outputs/sjt/partN/independent_review/`. Merging is on hold.
- A bounded cross-clip matching probe found one candidate passing pairwise geometry checks: Part 1 at 29.41 s and Part 4 at 80.44 s, with 78 of 96 matches consistent with the epipolar model. Its inliers are spatially concentrated; it is not a confirmed loop closure. See `outputs/sjt/return-loop-probe/results.json`.

## SJT Part 1 pose gate

- All four source videos are under `data/videos/sjt/`. Part 1 uses CLAHE only for selected views with median luma below 55/255.
- The revised selection yielded 1,615 views (2.84 fps, versus 687 at 1.21 fps). The maximum gap dropped to 0.72 s. The CPU/GPU sequential solve registered every selected view and merged all 220 shared views, but the independent solutions disagreed by 40.3% of the overlap span and 17.3° at the 90th percentile. The merged trajectory had 16 abrupt jumps and 146 locally isolated poses; the second block showed most of the distortion before merging. The later clips, final return loop and splat remain gated.
- Reports, logs and top-down plots are in `outputs/sjt/part1/`, including `sfm-284fps/report.json` and `sjt-284fps-merge.jpg`.

## Full M Block corridor CLAHE reconstruction

- [Run results and stage timings](CORRIDOR-FULL-CLAHE.md). Ingest completed (1,180 CLAHE keyframes). SfM registered them all in one model but failed visual trajectory review (22 abrupt steps and 115 locally isolated poses). The run stopped before depth fusion, meshing, splat training, POI tagging or viewer export. Logs and reviewed demos are under `outputs/m-block-corridor/clahe-full/`.

## M Block corridor preprocessing experiment — 12-12-26 00:48:08 IST

- [Benchmark and reproduction commands](CORRIDOR-LOW-LIGHT.md): CLAHE increased the largest COLMAP model from 62 to 71 of 200 views and from 49 to 85 of 120 views in two corridor windows. Gamma added at most one pose. Absolute accuracy was not measured.
- On the shorter window, overlapping CPU/GPU CLAHE runs merged the same 85 poses as full GPU and cut wall time from 159.7 s to 111.7 s. The other splits failed the registered-overlap check. The optional benchmark produces comparison sheets and merged pose JSON under `outputs/m-block-corridor/`.

## Vyas Room Android demo

- Both room demos are packaged in `utkrshm/namma-space-app` (`54cc772`) with checkout-relative
  configurations. Vyas Room's runtime grid was recovered from its original viewer bundle.
  M Block was reconstructed from its source video (216 registered frames; 10,000 splat steps)
  and exported with eight POIs and eight LOD blocks. Both packaged scenes loaded and planned
  routes in a phone-sized browser, and the server localised one mapped frame per room.
- The app checkout at `/home/utkarsh/namma-space-app` adds separate move/look joysticks and a
  calibrated ARCore photo capture that requests a floor-frame camera pose from `/localize` and
  snaps the twin camera to a walkable cell. Android and viewer builds passed; phone-sized browser
  checks exercised movement, turning and placement from a supplied pose. A physical-phone capture
  remains unverified; the phone-sized browser checks used a supplied pose.
- The previous local demo served Vyas Room from `outputs/arnav/vyas_scenes.json` and
  `outputs/arnav/vyas_assets/`; the scene had 29 existing
  POIs and six streaming LOD blocks. The navigation grid and viewer bundle have identical floor
  transforms, and features for all 393 registered images match the SfM model's keypoint order.
- In a phone-sized browser simulation the scene loaded, streamed additional blocks, planned a
  route to the desk and exposed the AR handoff. The server independently returned a desk route.
  The Nord was not connected; real-device AR tracking, floor-arrow placement and collision
  accuracy remain unverified. Some POIs have no navigation standing point.

## M Block Android demo

- M Block is the sole/default scene in `outputs/arnav/mblock_scenes.json`. Its 8 existing POIs,
  nav bundle, splat and floor grid come from `outputs/spacegen/round2/m_block`; generated app
  assets are in `outputs/arnav/mblock_assets/` with 11 streaming LOD blocks. The regenerated
  localisation features in `outputs/arnav/mblock_run/` match the SfM model's keypoint order
  exactly. The scene and nav viewer transforms agree to within 5e-10.
- Previously, the local app server ran on `127.0.0.1:8876`. The Android emulator was restarted and visually
  inspected with M Block loaded. A phone-size browser test planned a route to a cabinet and showed
  the AR handoff; a server smoke test localised a mapped frame with 2,399 inliers. This is not a
  held-out or real-phone AR test. The desk and window have no reachable standing points, so routing
  to them remains unavailable. Live AR on the Nord and collision accuracy remain unverified.

## Local Gaussian viewer

The splat viewer opens a local Tk window using CUDA gsplat and supports adjacent
SpaceGen camera files. A real M Block v4 splat rendered and the window launched on
the development machine. That machine's project environment needed a locally compiled
gsplat extension; a compatible CUDA toolkit or prebuilt extension is still required.

## Current Focus

Round 2: geometrically accurate reconstruction supporting POIs, spatial search and obstacle-aware, floor-constrained navigation on desktop and mobile web. The team qualified after the Round 1 submission from `r1-submission` (`5814b19`); the recorded Round 2 deadline is 30-11-26. Detailed methods and interfaces remain to be decided.

## Stage Status

Use: Planned, In progress, Implemented (awaiting verification), Verified, or Blocked.

| Stage | Status |
| --- | --- |
| Round 2 documentation scaffolding | Verified |
| Existing reconstruction, splatting and rendering packages | Implemented (awaiting verification) |
| Standalone `spacegen` pipeline | Implemented (awaiting verification) |
| Geometry and metric validation for Round 2 | Planned |
| POI tagging and spatial search | Planned |
| Traversability and obstacle-aware path planning | Planned |
| Integrated desktop/mobile web navigation | Planned |

## Latest Decision

- **Timestamp:** `14-11-26 01:46:21 IST`
- **Decision:** Separate Round 2 planning and state from the preserved Round 1 reconstruction records, using the original document formats and links to detailed history as needed.
- **Reference:** “Separate Round 2 planning from Round 1 reconstruction” in [PLANS.md](PLANS.md).

## Current Progress

- Round 1 guides, the full decision log and the historical state are preserved under [Reconstruction (R1)](<Reconstruction (R1)/README.md>). The active plans and state use the formats from `fa57200`; [ARCHITECTURE.md](ARCHITECTURE.md) retains the original full architecture, with a separate Round 1 architecture copy in the archive.
- `src/` contains preprocessing, VGGT/section reconstruction, refinement experiments, loop closure, SfM, splatting and rendering. Root scripts, CLI entries in `pyproject.toml`, configurations and tests are present. Historical real-capture verification and visual inspection are recorded in the archive; these implementations were not rerun for this documentation change.
- The separate [spacegen package](../spacegen/README.md) contains video/image ingestion, SfM/depth, splatting, audit/fill and tour/demo stages. Its detailed contracts and benchmark reports remain alongside that package.
- [Published Coorg artifacts](../results/coorg_bnb/README.md) include a splat, camera exports, metrics and tour/flythrough evidence. The archived report records 25.39 dB raw / 27.37 dB colour-corrected PSNR and SSIM 0.90 on 20 held-out views; these appearance metrics do not establish navigation geometry or metric accuracy.
- Documentation links, archive preservation and the plan/state formats were checked. `uv run --no-sync ruff check` failed on existing source issues, including a missing closing parenthesis in `src/__init__.py:59`, unsorted exports and existing exception/datetime/noqa findings. Pipeline tests, GPU execution and fresh visual output checks were not run for this documentation-only change.

## Blockers

- `src/__init__.py` has a syntax error that prevents importing the root package; the current checkout needs source repair and validation before its pipeline can be treated as runnable.
- Round 2 geometry acceptance criteria, metric calibration and module contracts are not yet defined. Existing outputs have arbitrary scene scale and documented wall/floor distortion, coverage gaps and reflective-surface artifacts.
- Some historical splatting/refinement follow-up code and tests were deliberately excluded from the committed repository. Check the [preservation boundary](<Reconstruction (R1)/STATE.md#historical-experiment-preservation>) before relying on archived commands or reported fixes. The historical GPU outage is not a current hardware diagnosis.

## Next Actions

1. Establish a runnable, verified baseline from the available source and review the Round 1 submission artifacts as needed.
2. Define measurable Round 2 geometry requirements, coordinate frames, scale and acceptance checks; record the adopted method in `docs/PLANS.md` before implementation.
3. Define module handoffs for POIs/search, traversable geometry, route planning and web interaction, then implement and verify the complete Round 2 experience.
