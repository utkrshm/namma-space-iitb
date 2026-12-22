# Project plans

> Round 1: the plans for the existing visually coherent reconstruction pipeline are preserved in [Reconstruction (R1)/PLANS.md](<Reconstruction (R1)/PLANS.md>). This file records Round 2 decisions. Read the archive only when its implementation detail or history is needed.

Record substantive decisions and their implementation steps here before execution. Timestamps use `DD-MM-YY HH:MM:SS IST`, with 24-hour time in Indian Standard Time (`Asia/Kolkata`, UTC+05:30). Latest entries get recoreded first, stale entries come later.

## 17-12-26 07:08:42 IST — full-scene all-extra frame experiment

At user request, integrate all available registered reslice frames (3,960 of 4,040 with RGB and depth) using existing monocular-aligned depth and camera poses. Compare two 4 cm TSDF volumes built from the same original frames, with and without all extras. Reserve original keyframes for evaluation; neighbouring extras may be temporally correlated with them. Test 3 m and 6 m separately only where resources allow, report missing inputs, inspect representative views and preserve existing mesh and running viewer.

## 17-12-26 06:57:28 IST — extra-frame local fusion test

Test reslice-registered additional frames in the lift and auditorium on the same original-keyframe train/held-out split as the existing local TSDF baseline. Compare original-only, 250 and up to 500 extra monocular-depth frames using held-out original fused-depth rays, separating near and far coverage, error and foreground obstructions. Use geometric support from temporally adjacent training keyframes, exclude frames near held-out timestamps, report depth provenance and preserve every existing mesh.

## 17-12-26 06:25:48 IST — mesh root-cause and local fusion experiments

Compare separately reconstructed revisits at the lift and auditorium, inspect depth boundaries and coverage, and test confidence- and boundary-filtered local fusion and structural navigation candidates using existing cameras and fused depths. Select additional already-registered frames only if their poses and depth are usable. Evaluate against held-out views and preserve full-scene coverage before adopting any mesh. Original run and deployed viewer remain the baseline; outputs are experimental under `outputs/spacegen/final_capture/mesh_experiments/`.

## 16-12-26 18:54:06 IST — shared landing test

Compare identical continuations of bridge bundle adjustment with and without a robust relative-height constraint between confirmed upper-level intervals. Fit no numeric landing height. Camera height is only a proxy for the walking surface; check separate windows, floor drift, visual error and jumps. Retain the gravity basis and avoid fitting tilt to early ARCore positions for display.

## 16-12-26 18:01:40 IST — live capture rescue experiment

Reuse the saved GP3 model and its shared landmarks. Test robust bundle adjustment with local phone displacement constraints and gravity alignment under `outputs/spacegen/final_capture/rescue`. Global phone coordinates drift after tracking loss. Check local agreement, held-out visual observations, revisits and stair heights before considering adoption. Preserve the original solve and matching database.

## 13-12-26 06:33:00 IST — Distinguish false detours from broken segments

Check time-adjacent landmark overlap before accepting globally optimized poses. Test skipping isolated excursions when both sides share strong direct support. For unsupported boundaries, decode extra intermediate observations from the original video and test local re-registration. Check the two discovered Part 2 and Part 3 errors and retain rejected bridges as breaks. Keep the registration and visual evidence separate.

## 13-12-26 06:21:00 IST — Evaluate local rendering in common coordinates

The 1,367-view splat renders severe foreground interference. Keep the shared camera frame and fixed validation split. Test local neighborhood visibility and compare the result with the full splat, including novel-view and boundary limitations. Consolidate the interface between independent local models, screening and mapping so another sequence can reuse the workflow.

## 13-12-26 05:59:00 IST — Validate and render the largest available joint map

Compare the latest saved joint maps for coverage, discontinuities, and actual shared 3D landmarks. Render the largest supported reconstruction directly from its shared camera frame. Test the reusable retrieval path on another capture and expose a repeatable command sequence. Keep time-bounded partial results and the 35-view return distinct from a completed floor map.

## 13-12-26 01:47:00 IST — Render the return independently

Test the local return using its two independent camera sets. Triangulate a single, locally consistent reconstruction around the automatically detected windows and compare held-out views of a newly trained splat to the independent blocks. Local evidence must not be extrapolated to the whole venue. Evaluate joint solver snapshots separately.

## 13-12-26 01:42:00 IST — Test joint mapping with independently screened revisits

The coarse and dense candidate pools contain visually convincing false matches. Retain a separate joint run with only cross-clip pairs supported by the local 3D tests, treating short return windows as experimental. Compare coverage and landmark consistency to the unfiltered baseline. Apply the measured Gaussian scale fix to the merger and verify by rendering the same views. Preserve previous outputs for direct comparison.

## 13-12-26 01:28:00 IST — Isolate the failed merged render

Compare identical cameras rendered before and after coordinate conversion, before and after trimming, and after joining. Test for unstable near-camera Gaussians separately from wrong camera poses. Use actual held-out views to check the visual effect. Check if candidate loops persist across nearby frames by sampling densely around automatically retrieved views.

## 13-12-26 01:14:10 IST — Check revisits in local geometry and in the joint solve

Pairwise geometry admitted visually similar fixtures. Use independent temporal neighborhoods around the best retrieved pairs to test registration against 3D landmarks, and inspect corresponding images. Run incremental mapping over a unified set of clip-prefixed keypoints and reverified pairs. Report gaps, trajectory discontinuities and shared landmarks, including snapshots if the global solve is incomplete. Retain the independent-block baseline as a failed control.

## 12-12-26 23:10:00 IST — Reusable loop and pose recovery

Discover revisits across arbitrary sequences without encoding SJT boundaries. Test place matches against distinct landmarks, independent views and camera motion, including checks for repeated corridors. Compare estimated trajectories and projected geometry before accepting joins. Keep the original block run as a baseline; use its renders to expose failures. Require visual review at retrieval, pose and render stages.

## 12-12-26 21:04:00 IST — SJT four-part recovery

Reuse captured frames and verified correspondences, recover smaller local models where global poses drift, seek cross-clip constraints, train Gaussian blocks and merge in supported coordinates. Check renders and seam evidence before declaring a floor solve. Keep new work under `outputs/sjt/overnight` with independent block exports for recovery. Original videos and previous experiments stay intact.

## Entry format

```text
## DD-MM-YY HH:MM:SS IST — Title
- Status: proposed / adopted / superseded
- Decision:
- Rationale and trade-offs:
- Affected components:
- Implementation steps:
- Completion criteria:
```

## 12-12-26 15:50:14 IST — Diagnose the Part 1 weak section and process the other clips independently

- **Decision:** Run three overlapping 120-frame windows on the cached verified matches, with shared initial intrinsics either fixed or refined. Compare pose alignment on held-out overlap views. Start selective-CLAHE ingest and independent block SfM for Parts 2–4 in parallel. Hold reconstruction merging.
- **Rationale:** The second opinion found a weak connection through a mostly blank wall at 268.8 s and large disagreement in estimated movement before the merge.

## 12-12-26 13:21:36 IST — Increase Part 1 keyframe density across the full capture

- **Decision:** Reuse the capture's motion and sharpness analysis with a 0.36 s maximum selection-window duration, motion step 0.10, and cap of 1,710 views. Use selective CLAHE and a 220-frame overlap for the two-block retry.
- **Rationale:** Sparse selection can skip large camera moves, especially around corners. Densifying one turn repaired its connectivity but did not fix the full trajectory. The new settings select 1,615 frames (2.84 fps) along the full 569-second capture.

## 12-12-26 13:11:09 IST — Try incremental mapping on the repaired SJT overlap

- **Decision:** Reuse the dense-turn sequential databases for a bounded concurrent incremental-mapper retry. Densifying the turn restored connectivity but global mapping still produced inconsistent overlap poses.

## 12-12-26 12:30:02 IST — Diagnose SJT registration before training

- **Decision:** Retry Part 1 with cached ALIKED/LightGlue matches limited to sequential pairs. Test whether retrieval constraints caused the failed two-block alignment before accepting any long-range loop for the final model.
- **Rationale:** The first native merge contained all 687 views but its independent overlap solutions disagreed severely and the merged path had 24 abrupt jumps.

## 12-12-26 11:33:43 IST — Gate the new SJT clips on Part 1

- **Decision:** Apply CLAHE only to dark selected frames (original median 8-bit luma below 55) and solve Part 1 with overlapping CPU/GPU blocks. Continue to the remaining clips and splat only after visually checking the trajectory and overlap; require geometric verification of the return to Part 1.
- **Rationale:** The earlier corridor run showed that registration counts can hide large pose jumps. Selective CLAHE preserves the appearance of well-lit frames.

## 12-12-26 01:03:50 IST — Build and review the full CLAHE corridor scene

- **Status:** Adopted for this corridor run.
- **Decision:** Select frames over the whole capture, then apply CLAHE before ALIKED, SfM, depth, training, and asset export. Review reconstructed trajectory and geometry before proceeding to dependent stages. Use the full learned-feature SfM solve rather than a split: the pilot only verified a split for a short piece.
- **Completion criteria:** Capture component and stage wall times, send visual evidence and stop on quality failures, and validate the resulting same-run viewer bundle if all reviewed stages pass.

## 12-12-26 00:07:58 IST — Test low-light preprocessing and parallel corridor poses

- **Status:** Experimental; no production default selected.
- **Decision:** Compare original frames, gamma lift and local contrast enhancement before COLMAP on the M Block corridor. Separately compare a single GPU-backed run to concurrent CPU/GPU runs on overlapping chronological subsets of the same capture.
- **Rationale:** Freeze frame selection so the image transform is the only variable in the enhancement comparison. Independent COLMAP runs have different gauges; align camera centers and orientations of exact shared frames before joining trajectories.
- **Completion criteria:** Report timings, registered frames (including the darkest subset), reprojection error and overlap agreement. Inspect paired image outputs and distinguish registration coverage from absolute pose accuracy.

## 11-12-26 12:27:28 IST — Package both rooms for the Android demo

- **Decision:** Rebuild M Block from its original capture and recover Vyas Room's navigation grid from the surviving viewer bundle. Package the viewer assets and matching localisation maps using paths relative to the app checkout.
- **Rationale:** Reuse Vyas Room's matching reconstruction and viewer assets rather than introduce a coordinate mismatch. Keep raw captures, training outputs and model caches out of the app repository.
- **Completion criteria:** Both rooms load and route from a clean app checkout, the localisation endpoints return a pose for representative frames, and the GitHub push is verified.

## 11-12-26 11:03:58 IST — Photo localisation and two-stick mobile controls

- **Status:** Adopted.
- **Decision:** Add a camera capture flow to the Android twin using the device's calibrated ARCore camera image and intrinsics, and localise that single image with the existing server. Transform its floor-frame camera pose into the viewer, snapping its horizontal location to a walkable cell. Add separate translation and rotation joysticks for the app view.
- **Rationale and trade-offs:** ARCore supplies actual intrinsics alongside its camera image; an external camera app's thumbnail does not reliably supply calibration. The view placement depends on the existing map and localisation quality, and needs real-phone validation.
- **Affected components:** Android camera UI and API, app-view JavaScript bridge, viewer controls and mobile styling.
- **Completion criteria:** Build and unit checks pass; test the viewer controls and localisation placement against the real scene/server where possible, and report device-only checks not run.

## 24-11-26 14:31:13 IST — Local Gaussian splat viewer

- **Status:** Adopted and implemented.
- **Decision:** Replace the browser-based Viser viewer with a local Tk window using the
  shared CUDA gsplat renderer. Accept pipeline and SpaceGen camera lists.
- **Rationale and trade-offs:** A desktop window avoids browser graphics requirements;
  it requires Tk and a compatible CUDA renderer on the local machine.
- **Affected components:** Splat viewer, dependencies, and viewer documentation.
- **Validation:** The M Block v4 PLY and cameras rendered on the GPU in the project
  environment, and the local window launched.

## 14-11-26 01:46:21 IST — Separate Round 2 planning from Round 1 reconstruction

- **Status:** Adopted.
- **Decision:** Archive the Round 1 reconstruction guides, architecture, decision log and state under `docs/Reconstruction (R1)/`. Keep concise Round 2 plans and state at `docs/PLANS.md` and `docs/STATE.md`, using the formats established in `fa57200`; retain the original full top-level architecture alongside its separate Round 1 copy, and keep cross-round goals at the top level.
- **Rationale and trade-offs:** Preserve the existing visually coherent pipeline and its experimental evidence while keeping the context for new decisions small. Historical claims and commands remain in the archive and require checking against the available source and runtime before reuse.
- **Affected components:** `docs/`, documentation links in `README.md`, result and `spacegen` documentation, and references in root script docstrings and configuration comments.
- **Implementation steps:** Move the Round 1 documents; add an archive index; summarize the current baseline and Round 2 scope; update affected references; check archive preservation, links and the original document formats.
- **Completion criteria:** All Round 1 records remain accessible; active plans and state follow the original formats; readers reach detailed history through explicit links; documentation checks pass and existing implementation blockers are recorded.

## 11-11-26 16:30:00 IST — Carry forward the recorded Round 2 focus

- **Status:** Adopted; focus recorded in commit `0bafe37`.
- **Decision:** Build toward geometrically accurate reconstruction supporting POIs, spatial search and obstacle-aware floor paths: a true floor plane, straight walls, correct obstacle positions and metric scale. Round 2 submission is due 30-11-26 according to the recorded challenge schedule.
- **Rationale and trade-offs:** The team qualified after the Round 1 reconstruction and roaming submission. Visually coherent splats provide the appearance baseline; navigation additionally needs validated geometry. Earlier rejected refinement/fusion experiments remain historical evidence and are not automatically adopted for Round 2.
- **Affected components:** Reconstruction and scene-coordinate handoffs, future POI/search and navigation stages, and desktop/mobile web integration; detailed interfaces and methods remain undecided.
- **Implementation steps:** Review the available baseline and geometry limitations; define measurable geometry acceptance criteria and module contracts; record specific implementation decisions here before execution.
- **Completion criteria:** A demonstrated web application supports POI interaction, spatial search and walkable routes around obstacles, with an updated repository branch and a 3–5 minute demonstration video as defined in [GOALS.md](GOALS.md).
