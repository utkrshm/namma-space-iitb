# GaussWalk architecture

GaussWalk converts a video into portable scene data for a separately maintained private website. The final CLI is implemented in `src/cli.py`; `main.py`, `python -m src`, and the `make-twin` console command all call that implementation. A single grouped `config.toml` specifies scene identity, model locations, processing settings, and output locations. Website source and compiled frontend code are not included in this repository.

All stage modules live directly under `src/`: `ingest/`, `sfm/`, `depth/`, `geometry/`, `training/`, `labeling/`, and `bundle/`. Each exports `run(ctx)`. Shared configuration, contracts, pipeline execution, and model loading live alongside them. Backend asset-export helpers live in `src/bundle/`.

## Data flow

```mermaid
flowchart TD
    V[Video + config.toml] --> I[1. Ingest: decode and select RGB frames]
    I --> S[2. SfM: ALIKED / LightGlue / COLMAP-GLOMAP]
    S --> D[3. Shared camera-Z depth preparation]
    I --> D
    DA[Depth Anything V2 + sparse-track alignment] --> D
    MV[Niantic MVSAnywhere posed source views] --> D
    SI[SILICA masks and aligned reflective depth] --> D
    D --> G[4. Independent RGB-D TSDF mesh]
    D --> T[5. Depth-supervised normal 3DGS]
    I --> G
    I --> T
    S --> G
    S --> T
    G --> N[Shared scene frame and mesh-supported navigation]
    N --> L[6. Qwen3.5-4B NF4 contextual labels and room votes]
    D --> L
    I --> L
    T --> B[7. Website-compatible scene bundle]
    G --> B
    L --> B
    S --> B
    B --> W[Separate private website]
    W --> P[Static hosting / Cloudflare Pages + R2]
```

The diagram describes data dependencies; execution is sequential and subprocess-isolated to release model and GPU memory between stages. The geometry branch never consumes a trained splat.

## Stage descriptions

### 1. Ingest

PyAV decodes the input video. Optical flow, temporal spacing, and image sharpness select frames. Saved RGB images retain source frame indices, timestamps, dimensions, and selection metadata. Downstream stages consume the frame manifest rather than guessing ordering from filenames.

PocketTrack input is a directory with `track.json`, `meta.json`, and one referenced video. Its selected frames additionally record source frame ID, video PTS, raw pose and quaternion, tracking state, zoom, and transformed intrinsics. Frame-index pairing is provisional and is checked against visual reconstruction; weak tracking is retained by default and lost tracking excluded. Selective CLAHE writes feature-only images alongside unchanged RGB. PocketTrack selection has no capture-wide 500-frame limit; the training block limit is separate.

### 2. Camera reconstruction

ALIKED extracts features; LightGlue matches sequential and DINOv2-retrieved image pairs. COLMAP/GLOMAP reconstructs cameras and sparse tracks and produces undistorted RGB images. Registered finite cameras are retained without a minimum 30-linked-point admission rule. The trajectory-isolation filter remains active for timestamped video.

For PocketTrack, feature matching uses supplied pixel calibration and feature-only images. Tracks are triangulated directly from the imported fixed camera poses; no independently estimated visual camera trajectory is required. The handoff checks the image identities, camera matrices and point-track links and reports reprojection and support. A pre-triangulated model can be reused when explicitly configured and validated against the ingest and match database. The supplied pose convention, image/pose index pairing, unit zoom, and pinhole calibration remain assumptions. Low reprojection error on triangulated observations alone does not independently validate these assumptions.

### 3. Shared depth preparation

Depth Anything V2 predicts relative inverse depth, which is aligned to observed SfM tracks. MVSAnywhere predicts camera-Z depth using distinct posed source views. SILICA predicts reflective masks and disparity; its positive inverse-depth alignment uses nonreflective raw MVSA support.

Outside reflective masks, valid raw MVSA values are preserved and aligned DA2 fills invalid values. Inside masks, aligned SILICA provides surface depth; locally supported inverse-depth interpolation may fill remaining holes. Unsupported pixels remain invalid. Depth, confidence, source codes, reflective masks, and fallback masks are saved together. Original RGB is retained without gray replacement. Missing checkpoints fail explicitly.

### 4. Independent geometry

Open3D integrates original RGB and selected camera-Z depth into a TSDF using the same solved camera calibration. It extracts an independently reconstructed triangle mesh in SfM world coordinates and exports PLY and GLB products. Voxel size, truncation, confidence threshold, and depth limits are configurable. These distances are SfM units until an explicit scale is applied. A configurable triangle budget applies Open3D quadric decimation before downstream labeling and website export; the manifest records raw and exported triangle counts and whether decimation occurred.

### 5. Visual reconstruction

Normal 3DGS uses gsplat CUDA rasterization, unique sparse-point initialization, photometric L1/SSIM supervision, and confidence-weighted inverse camera-Z supervision. MCMC densification grows the model within the configured Gaussian cap; relocation is disabled by default. Training writes standard Gaussian PLY and camera metadata. The alternative training configuration is documented in `config.toml`.

Block mode partitions cameras into blocks of at most 500 views including overlap, with up to 1.5M Gaussians per block. The merge retains all trained Gaussians and writes `training/blocks/merged.ply`. Joint refinement uses a maximum of the per-block cap times the number of blocks and keeps the merged count fixed: no splitting, pruning, relocation, or reallocation. It checks estimated GPU memory against the available device capacity; it does not reduce the model to make it fit. Joint optimization is not yet resumable from the saved merge.

No plane-fitting, plane replacement, or plane-supervision stage is included. Unsupported nonzero normal-supervision settings are rejected rather than ignored.

### 6. Navigation and semantic labeling

Median camera up and a supported below-camera height distribution define one scene frame without plane fitting. Camera-height normalization is an approximate scale convention, not a metric survey. The independently reconstructed mesh supplies floor support and body-height obstacles, both measured from a local floor height per grid cell (`src/bundle/navigation.py`): up-facing mesh under each capture camera, the camera height where the mesh has none, smoothed over the grid and exported as `grid.floor`, so slow vertical drift does not break navigation. The walk grid adds the capture path widened by 0.4 m and keeps one connected component holding every capture camera (separate pieces joined by reported narrow bridges); `walkable.png` is that grid filled and grown by 1.2 m. The collider clears mesh at body height within 0.25 m of the path, is decimated to at most 2M triangles, and gets floor quads where the walk grid has no mesh floor; `meta.start` is the first well-cleared capture camera, facing along the path. Navigation uses walkable components and clearance; mesh partitions are not used for semantic room assignment.

A successful PocketTrack SfM manifest instead declares floor-anchor world coordinates in metres and +Y up; the floor height still comes from the geometry. The transform preserves metric scale rather than applying camera-height normalization. `depth.metres_per_unit` must be 1 for this mode. The declared metric scale is inherited from the scan, not independently surveyed.

Qwen3.5-4B loads the provisioned snapshot with NF4 double quantization. Neighboring capture frames provide context; consecutive matching image-predicted zones form semantic groups without mesh-based membership. Unknown zones remain unassigned. Viewer polygons are approximate camera-path bounding boxes, not measured room boundaries, and may overlap. Object boxes are lifted through selected depth and calibrated camera rays, then deduplicated spatially. Raw answers, observed evidence, thumbnails, unlocalized detections, and room votes remain inspectable. `labeling.special_instructions` is appended verbatim to the actual model prompt. `labeling.max_mesh_triangles` controls the separate mesh-navigation preparation guard (default 2M).

### 7. Website packaging

The packager converts the Gaussian PLY to SOG with PlayCanvas splat-transform and exports meshes, colliders, navigation, minimap imagery, camera poses, capture video, room labels, and `pois.json`. Every scene has a POI file, including scenes with zero detections. Assets are materialized files, not links into other worktrees.

The separate private website consumes the existing scene index, scene metadata, POI, and `spacegen.nav_bundle` data contracts. One saved world-to-floor-to-viewer transform is used for splats, meshes, cameras, and labels. This pipeline exports only scene data: `bundle/assets/` and a manifest. It does not build, copy, or distribute the frontend. The example under `results/output/` likewise contains scene data only.

## Handoffs and coordinates

Definitions and handoff comments live in `src/contracts.py` and the camera contracts in `src/camera_contracts.py`.

| Producer → consumers | Canonical product | Meaning |
| --- | --- | --- |
| Ingest → SfM | `ingest/frames.json`, `ingest/images/` | Source indices, timestamps, selected RGB |
| SfM → depth, geometry, training, labels, bundle | `sfm/` | Undistorted RGB, calibrated cameras, sparse points and tracks |
| Depth → geometry, training, labels | `depth/selected/<stem>.npz` | Float32 camera-Z, confidence, stereo/fallback/reflective masks, source code |
| Geometry → labels, bundle | `geometry/mesh.ply`, `geometry/mesh.glb` | Independent RGB-D mesh in SfM world units |
| Training → bundle | `training/scene.ply`, `training/cameras.json` | Standard 3D Gaussian appearance model |
| Labels → bundle | `labeling/pois.json`, `rooms.json`, `navigation.npz`, `scene_frame.json` | Semantic evidence and common geometry/navigation frame |
| Bundle → website | `bundle/assets/index.json`, `bundle/assets/<id>/` | Existing website scene schemas and all referenced local assets |

Camera axes are OpenCV: +x right, +y down, +z forward. Stored depth is axial camera-Z, not Euclidean range. Image resizing preserves the integer-centred principal-point convention through `Camera.resized()`. The floor frame is z-up in estimated metres; the viewer is y-up in camera-height units. Matrices declare their layouts in exported metadata.

## Runtime and setup

`setup.sh` installs the frozen Python requirements, the local console entry point, the pinned SOG converter, model code, and model weights. npm is used only for scene-format conversion. All Python dependencies are in the main project group. `requirements.txt` is generated from the installed uv-managed dependency closure through `uv pip freeze`; unrelated shared-environment packages are excluded. CUDA SDPA, Triton, bitsandbytes NF4, and gsplat provide optimized kernels. Setup validates actual gsplat rendering and backward execution before pipeline training.

The normal run has no stage time limit. The optional CLI `--timeout 300` imposes a five-minute limit per stage for a bounded live test. Timeout cancellation kills the stage process group and records failure; consumers do not receive fabricated outputs. Stages emit descriptive logs, tqdm progress, effective settings, elapsed timings, and artifact hashes under the configured scene output. Resume validates producer lineage and file hashes, rejecting stale intermediate data.

Model code and weights retain upstream provenance and licenses. In particular, SILICA's adaptation records its source revision and attribution in the module, and SILICA/MVSAnywhere weights are not unrestricted commercial-use assets.

## Initial end-to-end validation

A 30-second segment of `vyas-room.mp4` (source interval 60–90 seconds; exported duration 29.967 seconds) completed all seven stages with a 300-second timeout per stage. The ignored live-test config used 32 selected frames, reduced inference resolutions, a 0.12-unit voxel size, 150 training steps, a 10,000-Gaussian cap, and four labeling frames. These are bounded integration-test settings, not the production training defaults.

| Stage | Recorded execution time |
| --- | ---: |
| Ingest | 26.72 s |
| SfM | 89.03 s |
| Depth | 121.09 s |
| Geometry | 10.96 s |
| Training | 20.28 s |
| Labeling | 132.25 s |
| Bundle | 118.81 s |

The run registered all 32 cameras, exported a 443,816-triangle independent mesh and a 3,704-Gaussian splat, and localized eight POIs in one labeled room. These assets were also tested in the separate private Aholo website, which loaded the scene and planned a supported room route. The 150-step splat remains visibly blurry with gaps; this validates execution and consumer compatibility, not final reconstruction quality or complete navigation coverage. Only the scene-data products are retained in this repository.
# Pretriangulated PocketTrack handoff

An optional `[pockettrack].pretriangulated_model` config-relative path points to a completed fixed-pose binary COLMAP model, with its `report.json` in the parent directory and an explicit `matching_database` snapshot. SfM validates every ingest image, fixed pose, calibration, point tracks, colors and completion counts before copying the binary model and original ingested JPEGs into its standard handoff. No triangulation or independent holdout is performed on this path.
