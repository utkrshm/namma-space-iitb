# Implementation decisions

## 16-12-26 02:10 IST — Key-feature POIs only, vLLM labelling backend

The labelling prompt annotated every visible object (floor tiles, door handles, switches), which
clutters the viewer. On user request, POIs are limited to key navigation features: fire exits,
stairs, lecterns, reception/front desks, floor-number signs, room-name signs and office cabins.
The prompt names only these; code also drops any other category, so a stray answer cannot add
clutter. The list, its synonyms and a few text checks (a room name or floor number needs
readable text; notices and lift floor lists are not room names or floor numbers) live in
`KEY_FEATURES` / `checked_feature` in `src/labeling/inference.py`.

Hugging Face `generate` is CPU-launch-bound here (~8 output tokens/s; GPU idle ~75%; measured
16-12-26: 50 s/frame). `labeling.backend = "vllm"` runs the same Qwen3.5-4B in vLLM (CUDA graphs,
continuous batching) through a worker subprocess in a separate environment
(`labeling.vllm_python`), so the pipeline environment keeps its torch. Benchmarked on SJT frames:
1.3 s/frame with unchanged answers for the old prompt. Answers are written per frame as before
and the worker is resumable; an answer that is still invalid after the single-image retry is
recorded as `*.invalid.txt` and counted as no detections instead of stopping the run.

## 15-12-26 12:05 IST — SJT full-video splat: every frame posed, epoch-based fast training

The user asked for a splat trained on the whole SJT video (43,006 frames, not the 2,472 keyframes),
initialised from the BA sparse points, at least 5 epochs, in 5–6 hours. Only keyframes have refined
poses and the phone's own poses update at ~2 Hz, so in-between frames are posed by tracking each
keyframe's sparse-point observations to its neighbours (pyramidal KLT with a forward-backward check)
and PnP + LM. Gate: >= 150 inliers, inlier ratio >= 0.25, median error <= 1.5 px, plus a smoothness
check against neighbouring frames. Validated on held-out keyframes posed from their neighbours (a
harder ~32-frame bridge): median 0.09° / 6 mm, p99 0.57° / 5 cm. The 3,814-frame tracking gap is
entered only 32 frames from each end. Training (outputs/sjt_full/train_fast.py) reuses the trainer's
initialiser, depth-prior loss and MCMC strategy, adding SelectiveAdam (visible-only updates), packed
batched rasterisation (4 views/step), worker-decoded JPEGs, true epochs and resumable checkpoints:
19.9 images/s at the 9M cap versus 4.2 before. No per-frame colour affine (it drifted base colours).
Experiment scripts live in outputs/sjt_full; fold into src/training if the result is adopted.

## 15-12-26 — Isolated SJT v2 deployment validation

Stage the completed V2 assets under their separate `sjt_v2` R2 prefix without changing the live index. Keep the existing POI evidence; do not run new tagging. Validate the full color-refined degree-3 splat, the actual local-floor navigation bundle and the viewer build before any live index change. Browser and depth checks show improved but imperfect results, including visible novel-view artifacts and route-clearance fallbacks. Preserve the currently listed SJT while validating; never label a partial upload complete or silently overwrite other scenes.

## 15-12-26 01:56 IST — Local-floor navigation, path-joined walk grid and bounded collider

Implements the navigation part of the SJT v2 decision (01:40) in `src/bundle/navigation.py`, for any
scene whose floor height drifts (expect up to ~0.5 m after the v2 pose re-solve). A local floor height
per grid cell is estimated from up-facing mesh a plausible eye height (0.9–2.3 m) under each capture
camera, with the camera height (measured median eye) as the fallback where the mesh has none, then
smoothed over the grid; it is exported as the viewer's `grid.floor`. Floor support (±0.15 m) and
obstacles (0.3–1.8 m) are classified against it. The walk grid is support minus obstacles, plus the
capture path widened by 0.4 m (steps over 1.5 m are not drawn), reduced to the one component holding
every capture camera; remaining separate pieces are joined by 0.25 m-radius straight bridges, whose
count is recorded in `navigation.npz` and the nav bundle provenance. This differs from the 01:46
diagnostic rule of never bridging pose jumps: the viewer needs one connected walk grid, so bridges are
made but reported, and the path footprint is still not evidence of clearance. `walkable.png` becomes
the filled walk grid grown by 1.2 m (the viewer's off-map tolerance). The collider removes mesh at
0.3–2.0 m above the local floor within 0.25 m of the capture path, is quadric-decimated to at most 2M
triangles, and gets floor quads at the local floor where the walk grid has no mesh floor. The start
view is the first capture camera with 0.3 m clearance, facing along the path. All rules are
`[bundle.navigation]` settings. `python -m src.bundle.refresh` rebuilds these files for an existing
bundle into a new folder without the splat and video steps.

## 15-12-26 01:46 IST — Evaluate SJT depth-and-path navigation candidate

The deployed 16M-face collider and mesh-derived raster do not provide usable navigation; the start snaps to a two-cell island, and the underlying TSDF has known artifacts. Before changing the site, independently test an experimental CPU grid using observed camera-Z depth and the recorded camera trajectory, not VLM labels. Record floor/obstacle evidence and trajectory discontinuities, never bridge pose jumps or silently treat unknown areas as surveyed. Compare start connectivity, observed camera support and representative routes against RGB evidence; preserve the existing output. A capture-path footprint is only evidence that the camera moved there, not proof of obstacle clearance, and the result must not be called physically safe without independent checks.

The first fixed-floor candidate was rejected (586 components, only 52 camera positions near the start component). A below-camera depth diagnostic found a broad height range. Test a separate local-height variant using per-frame below-camera depth observations, temporal filtering and explicit reporting; these observations are not independently verified floor measurements. Do not deploy the variant without route and image validation.

For a browser feasibility test, derive an experimental lightweight collision mesh from boundaries between the candidate's free cells and blocked/unknown cells, using the candidate's local floor heights. This is a conservative grid boundary, not a reconstruction of physical walls; it must not be substituted for independently validated collision geometry. Keep the live site unchanged and compare actual viewer routes and movements, including unconnected areas and sampled RGB, before deciding whether the candidate is useful.

The first local-height candidate allowed long paths on its grid but the actual viewer body collider blocked them. Adding the 0.3 m planner clearance caused almost all representative routes to disconnect. A diagnostic sweep found many cells with conflicting floor and obstacle votes; test a second, separate evidence-majority candidate where at least three obstacle-view votes must also exceed floor-view votes. This can miss real obstacles where floor is visible at the same coordinates, so compare against actual image/depth evidence and do not promote on connectivity alone.

The majority candidate passed selected software planner/collider tests but a visual review of twelve high-conflict RGB observations found several projected onto visible walls. Reject it. Experiment with distinguishing vertically persistent obstacle evidence from single-height floor/depth noise; do not erase multi-height walls solely because floor observations also occur in the same cell. Keep diagnostic outputs separate and validate candidate routes against source images.

The first multi-height candidate remains conflicted: RGB inspection of six highest-vote route cells found a staircase and a wall among apparent floor/depth noise. Evaluate a more conservative variant retaining four-view upper-body evidence and obstacle-majority cells even if that reduces connectivity. Neither candidate is approved for deployment without resolving image conflicts.

For another diagnostic only, retain cells whose projected depth observations visibly hit walls or a partition in the inspected capture frames, and record each source frame/cell; re-run the real planner and collider. This manual annotation can remove known false-free cells but cannot validate unreviewed geometry or fill missing observations. It is not a substitute for a verified collision map.

## 15-12-26 01:40 IST — SJT v2: loop-closed poses, longer training, navigation rebuild

The published SJT scene smears, has floor holes, drops and teleports the viewer. Measured causes:
(1) PocketTrack VIO drifts: epipolar error of verified matches is 1.3 px for frames <2 s apart but
16 px at 1–5 min and 112 px at >5 min (revisits), so revisited surfaces are trained twice in different
places; the floor height drifts ~1 m over the walk. (2) 30k steps over 2,472 views is ~12 visits per
view, far too few. (3) The viewer cannot load the 16M-triangle collider (V8 array limit), so it falls
back to a 39-component walk grid built against a single z=0 floor; the start pose is off the grid.
Decision: re-solve poses with a GTSAM pose graph (VIO odometry + PnP relative poses from verified
matches incl. loop closures, IMU gravity priors, GNC outlier rejection) followed by three rounds of
COLMAP triangulation + bundle adjustment with fixed intrinsics, aligned back to the metric PocketTrack
frame. Recompute only pose-dependent depth (MVSAnywhere + fusion); reuse DA2 and SILICA maps. Train a
single 9M-cap splat for more steps with optional per-camera pose and per-image affine colour
refinement (`training.pose_opt`, `training.appearance_opt`, off by default). Build navigation against
local floor heights with a walk grid that contains the whole capture path, a hole-free decimated
collider and an on-grid start pose; fix the viewer's large-collider loading. Output: `outputs/sjt_v2/`.

## 15-12-26 00:34 IST — SJT full-keyframe splat retraining

At the user's request, start a new single-scene splat training run from the SJT fixed-pose sparse points and all 2,472 selected keyframes, with the actual Gaussian densification cap set to 9,000,000. Reuse the original RGB, cameras and selected depth priors, the previous 30,000-step, SH-degree-3 and full-resolution settings, rather than reusing the previous splat as initialization. Write into a separate output scene and preserve the currently deployed scene. The cap is a maximum, not a promise of reaching 9M; the 16 GiB GPU may be insufficient and failures must be reported rather than silently lowering the cap. Existing pose and depth uncertainties remain uncorrected; validate held-out renders before considering deployment.

## 14-12-26 16:16 IST — Image-based semantic zones and configurable mesh guard

Set the labeling mesh triangle guard through `labeling.max_mesh_triangles`, preserving the 2M default. Derive semantic zone membership from sequential image-model zone predictions and capture order, not mesh navigation regions; unknown predictions remain unassigned. Approximate each zone's viewer polygon from its observed camera positions, not reconstructed walls, and preserve per-frame evidence. Mesh geometry remains responsible for the shared coordinate frame, collision and navigation grid; it does not determine which semantic zone an observation or POI belongs to. These camera-path polygons are approximate and can overlap or omit unobserved parts of a room. Restart the isolated SJT labeling continuation with the revised code after preserving its completed simplified mesh.

## 14-12-26 10:59 IST — Collision mesh alongside training

Construct a CPU-only collision mesh independently of splat training, using the selected RGB-D maps and PocketTrack cameras. The prior 2 cm global TSDF run disappeared during mesh extraction, so use a separately named, memory-bounded tiled/coarser reconstruction while preserving the complete input coverage and recorded metric transforms; assess seams and physical obstacle detail before treating it as production geometry. Test parallel block scheduling only with bounded resource use and without destroying the current in-progress block; record the actual concurrency and throughput.

## 14-12-26 10:21 IST — Parallel block training and visual fidelity review

The user requested GPU profiling, parallel block training when feasible, fixed-count joint refinement, and an independent qualitative review. Measure real per-process GPU use and throughput with the current model, preserve the exact input views, pose/depth, steps, block caps and joint policy, and limit concurrency based on observed growth and headroom. Preserve existing partial work and outputs. Compare rendered blocks and the true joined output to the original views and verify held-out views; document and deliver results rather than inferring fidelity from training success.

## 13-12-26 22:05 IST — Recover sparse depth failures without rerunning inference

The direct-pose capture's depth models completed but fusion failed on a view without usable aligned depth. Preserve the completed raw inference outputs and represent unsupported views explicitly as invalid, not fabricated depth. Geometry may skip such views and splat training may use their RGB without a depth term; record coverage and fail if the scene has insufficient supported depth. Validate cached inputs and provenance before resuming fusion, and keep the failed run and logs.

## 13-12-26 20:05 IST — Reuse completed fixed-pose triangulation

Allow an explicitly configured completed full-run binary model and matching database snapshot as SfM input, without recomputing triangulation. Validate the completion report, image identities, every fixed pose and calibration, reciprocal point tracks and color data before publishing the standard handoff. This is not an independent holdout validation; report it as not run. Preserve the existing ingest lineage and interrupted SfM cache before separately launching downstream stages.

## 13-12-26 19:44 IST — Direct triangulation with PocketTrack poses

On user request, stop the independently solved full visual SfM fallback. Reuse the ingested source frames, verified image correspondences and recorded calibrated PocketTrack camera poses to triangulate tracks directly. Apply robust per-observation outlier filtering and report the retained, rejected and held-out reprojection distributions, pose/tracking limitations and spatial coverage. Retain all good poses that have enough geometric support and do not require an independent whole-scene visual trajectory. Publish the existing COLMAP handoff for depth and splat training; use a new run directory and preserve prior logs, ingest and matching artifacts.

## 13-12-26 15:35 IST — PocketTrack pose-guided pipeline

On branch `pose-assisted-recon` (originally `no-sfm`), accept a PocketTrack capture directory, preserve image and pose provenance, select motion-aware keyframes, and retain original RGB alongside selectively enhanced feature images. Import metric camera poses with explicit coordinate conversion and validate image/pose correspondence. Derive sparse landmarks by visual matching and triangulation; reject inconsistent evidence rather than trusting arbitrary SfM registration. Retain the existing depth, geometry and viewer handoffs. Train spatial blocks with at most 500 images each and a per-block maximum of 1.5M Gaussians. Joint refinement has a 1.5M × block-count ceiling and optimizes existing merged parameters without densification, relocation, pruning or reallocation. Reprojection and visual checks gate downstream processing; unreliable tracking or unverified conventions must be reported, not silently promoted.
