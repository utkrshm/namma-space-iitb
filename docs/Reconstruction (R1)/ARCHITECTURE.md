# Round 1 reconstruction architecture

Round 1 converts a smartphone walkthrough video or ordered photos into a visually coherent Gaussian-splat scene for free exploration. This document describes the submitted implementation on branch `r1-submission`, commit `5814b19`. Module paths and commands below refer to that submission snapshot; this checkout also preserves earlier experimental implementations.

## Core pipeline

```text
Smartphone video / ordered photos
                |
                v
       1. Ingest and select frames
                |
                v
       2. SfM camera reconstruction
          cameras + sparse points
                |
                v
       3. Monocular depth priors
          aligned to SfM scene units
                |
                v
       4. Gaussian-splat training
          optional spatial blocks
          visibility merge + joint fine-tune
                |
                v
       splat/scene.ply + cameras + metrics
                |
                v
       Separately maintained web viewer
          free first-person exploration
```

`src.pipeline.run` coordinates reconstruction. `namma-reconstruct` calls `src.cli:main`; one root `pyproject.toml` and `uv.lock` define the submission environment. `--until splat` finishes after the trained scene is produced.

### Stage contracts

Paths in the table are relative to one run directory, normally `outputs/<run>/`.

| Stage | Submission module | Input | Output / handoff |
| --- | --- | --- | --- |
| Ingest | `src.ingest` | Smartphone video or ordered photo folder | Upright RGB images in `frames/images/`; `frames/frames.json` records source frame indices, capture order, timestamps, rotation and image sizes; `selection.png` records selection. |
| Camera reconstruction | `src.sfm` | Selected images and frame records | ALIKED features, LightGlue matches and DINOv2 retrieval pairs; verified SfM cameras and sparse points; largest model undistorted to PINHOLE cameras in `sfm/undistorted/{images,sparse}`; quality report in `sfm/report.json`. |
| Depth priors | `src.depth` | Registered, undistorted images and their SfM observations | Depth Anything V2 Small relative inverse-depth maps in `depth/*.npy`; robust per-image scale/shift fits to SfM observations in `depth/alignment.json`. Depth can be disabled through configuration. |
| Scene training | `src.splat`, `src.splat_stage`, `src.partition` | Registered RGB, cameras, sparse points and optional depth priors | Measured Gaussian model `splat/scene.ply`, refined camera records `splat/cameras.json`, held-out metrics `splat/metrics.json`, checkpoints and RGB comparisons; larger captures also retain `blocks/`. |

### Camera reconstruction

Sequential image pairs preserve continuity along the capture. DINOv2 retrieval proposes nonlocal pairs, and ALIKED/LightGlue supplies local correspondences. Geometric checks and a video sequential-reference solve screen loop candidates before mapping.

The default is an OPENCV lens model with global mapping. The solver can retry with incremental mapping and a fisheye lens model when registration or reprojection quality is inadequate. Video continuity checks also identify isolated cameras and trajectory jumps. The largest accepted model supplies undistorted images, cameras and sparse points to the following stages through `src.sfm.Solution`.

### Gaussian-splat training

Sparse SfM points initialize Gaussians. Training uses gsplat's MCMC strategy, spherical-harmonic view-dependent colour, coarse-to-fine image resolution, per-image pose corrections and affine appearance corrections. Aligned inverse-depth priors and normals on textureless regions constrain training with decaying weights; unreliable scale/shift fits use a correlation-based fallback.

Every eighth source-position frame is held out by default. Missing registrations do not shift the split. Held-out views are excluded from photometric training and directional-support estimation. Saved metrics and image comparisons evaluate appearance on those views.

Captures exceeding the configured training-image limit are divided into balanced spatial blocks with overlapping cameras. Each block trains in the same SfM coordinate frame. Visibility-weighted ownership merges the models, followed by joint fine-tuning. `src.support` adds a 64-direction observation mask in `support_0/1` PLY properties. The final scene retains the standard 3DGS PLY layout.

## Web exploration

The submission README points to the separately maintained [free-roaming web viewer](https://gausswalk.pages.dev). The reconstruction repository produces the scene and camera assets; the viewer application lives separately.

The documented viewer supports keyboard movement, mouse/touch look, following the capture trajectory and comparison with source footage. Round 1's user-facing result is an interactively explorable visual scene. Metric measurements, POI search, traversability and obstacle-aware destination routing remain outside this pipeline.

## Presentation only: tour and demo generation

**Tour and demo are just for show:** they generate submission demonstration videos from a completed reconstruction. They are outside the real reconstruction pipeline and are not required to produce or interactively explore the scene.

```text
Completed splat + saved cameras
                |
                +--> tour: overview, supported look-arounds, walkthrough video
                |
                +--> demo: scene build-up and selected highlight clips
```

| Presentation step | Submission module | Output |
| --- | --- | --- |
| Tour video | `src.tour` | `tour/tour.mp4` and `tour/tour.json`: cutaway overview, look-arounds limited to supported filmed arcs, smoothed walkthrough and view-quality checks. |
| Demo video | `src.demo` | `demo/demo.mp4` and `demo/demo.json`: camera-by-camera scene build-up, followed by highlight clips selected using view-quality scores. |

The submitted command's default orchestration continues into these presentation steps after reconstruction; its runtime stage list is `ingest → sfm → depth → splat → tour → demo`. This execution convenience does not make the two video generators part of the core pipeline. Their scripted camera paths serve the recorded demonstration; interactive exploration is provided by the web viewer.

## Coordinates, scale and provenance

- **World:** cameras and Gaussians use the SfM frame in arbitrary scene units.
- **Camera:** OpenCV axes, X right, Y down and Z forward; 4×4 `world_to_camera` transforms map homogeneous world coordinates into camera coordinates. Intrinsics refer to the camera's stated image dimensions.
- **Pixels:** integer coordinates denote pixel centres. COLMAP's half-integer convention is converted when reading models, and gsplat's convention is converted at the renderer boundary.
- **Display frame:** `src.scene_frame` estimates a reversible Z-up transform and floor, normalizing lengths by estimated camera height. This does not establish metric scale or validated navigation geometry. Area indices refer to the complete saved camera list.
- **Provenance:** ingestion retains source order, frame indices, timestamps, rotation and exported dimensions. The independent preprocessing tool additionally retains PTS and image-transformation records. Original captures remain unchanged; derived artifacts belong under `outputs/`.

## Run identity and resumption

Each stage owns its output folder. Identical runs reuse completed artifacts. `run.json` records the source path, input sizes/modification times and effective settings; changed inputs or configuration require a new output folder. `config.json` saves the effective configuration, `log.txt` records execution, and `report.json` persists stage summaries and timings, including early `--until` returns.

From the root of the `r1-submission` checkout, after setting up its documented environment, reconstruct through the core pipeline with:

```sh
uv run --locked namma-reconstruct run data/walkthrough.mp4 --out outputs/my_home --until splat
```

Omitting `--until splat` also runs the presentation-only tour and demo generators. This command belongs to `r1-submission`; `namma-reconstruct` in the experimental checkout has a different entry point.

## Independent preprocessing and earlier experiments

`src.preprocessing` is independently callable through `namma-preprocess`. Its model-independent frame package, covisibility graph and provenance contract are described in [PREPROCESSING.md](PREPROCESSING.md). The submission's core pipeline has its own ingestion stage and does not require this separate preprocessing command first.

The [VGGT/section reconstruction](RECONSTRUCTION.md), [section loop closure](LOOP_CLOSURE.md), [multi-view refinement](REFINEMENT.md), and earlier [dense SfM](SFM.md)/[splatting](SPLATTING.md) guides record development experiments. Those historical module contracts are distinct from the submitted stage contracts above. Their decisions and execution evidence remain in [PLANS.md](PLANS.md) and [STATE.md](STATE.md); source-availability limitations are recorded in the [preservation boundary](STATE.md#historical-experiment-preservation).

The submitted runtime does not include a VGGT inference stage, mesh/TSDF fusion, semantic mapping, a POI database or a navigation graph. The broader capture-to-navigation design remains in the top-level [project architecture](../ARCHITECTURE.md), and competition requirements are in [GOALS.md](../GOALS.md).

For the exact submission source and contracts, inspect:

```sh
git show r1-submission:src/pipeline.py
git show r1-submission:docs/PIPELINE_ARCHITECTURE.md
```
