# Planned architecture

The diagram outlines the components of the proposed capture-to-navigation pipeline. Their responsibilities are explained below; project scope and required outcomes are defined in [GOALS.md](GOALS.md).

```text
                        SMARTPHONE
                            │
                            │ RGB video
                            ▼
                  ┌─────────────────────┐
                  │ 1. CAPTURE / SOP    │
                  │                     │
                  │ Camera trajectory   │
                  │ Exposure / motion   │
                  │ Coverage            │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ 2. VIDEO INGESTION  │
                  │                     │
                  │ Decode video        │
                  │ Frame extraction    │
                  │ Quality filtering   │
                  │ Keyframe selection  │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ 3. 3D PERCEPTION    │
                  │                     │
                  │ VGGT / VGGT-Ω      │
                  │                     │
                  │ • camera poses     │
                  │ • intrinsics       │
                  │ • depth            │
                  │ • point maps       │
                  │ • tracks           │
                  └──────────┬──────────┘
                             │
              ┌──────────────┼────────────────┐
              │              │                │
              ▼              ▼                ▼
          Camera poses      Depth         Point cloud
              │              │                │
              │              │                │
              └──────────────┼────────────────┘
                             ▼
                  ┌─────────────────────┐
                  │ 4. GEOMETRIC        │
                  │    RECONSTRUCTION    │
                  │                     │
                  │ Point fusion        │
                  │ Outlier removal     │
                  │ Surface estimation  │
                  │ Mesh generation     │
                  └──────────┬──────────┘
                             │
                 ┌───────────┴───────────┐
                 │                       │
                 ▼                       ▼
          Dense visual geometry      Scene geometry
                 │                       │
                 ▼                       ▼
            3D Gaussian Splatting    Mesh / TSDF
                 │                       │
                 ▼                       │
          Photorealistic scene          │
                 │                       │
                 └───────────┬───────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ 5. SCENE            │
                  │    UNDERSTANDING     │
                  │                     │
                  │ Object detection   │
                  │ Instance masks     │
                  │ Semantic labels    │
                  │ Open-vocabulary    │
                  │ embeddings         │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ 6. 3D SEMANTIC MAP  │
                  │                     │
                  │ Objects ↔ 3D       │
                  │ geometry           │
                  │                     │
                  │ "chair_12"         │
                  │ position           │
                  │ extent             │
                  │ category           │
                  │ embedding          │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ 7. POI / SCENE      │
                  │    DATABASE          │
                  │                     │
                  │ Meeting Room 4     │
                  │ Sofa               │
                  │ Reception          │
                  │ Printer            │
                  │ Conference Room    │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ 8. NAVIGATION GRAPH │
                  │                     │
                  │ Walkable geometry  │
                  │ Obstacle geometry  │
                  │ NavMesh / graph    │
                  │                     │
                  │ A* / shortest path │
                  └──────────┬──────────┘
                             │
                    ┌────────┴────────┐
                    │                 │
                    ▼                 ▼
              WEB WALKTHROUGH    PHONE NAVIGATION
                    │                 │
                    ▼                 ▼
              3DGS renderer      Localization
                    │                 │
                    ▼                 ▼
              First-person       Destination
                roaming          guidance
```

## 1. Capture / SOP

The capture Standard Operating Procedure guides how a person records an indoor space with a smartphone. It covers camera movement, exposure, motion and spatial coverage so that the footage contains usable, overlapping observations of rooms and their connections.

## 2. Video ingestion and preprocessing

This stage decodes the video and extracts frames while preserving their source identity and timing. Quality filtering identifies unusable observations, such as severely blurred frames. Keyframe selection reduces redundant views while retaining useful coverage and connections between parts of the scene. This stage is the current implementation focus.

The stage is model-independent: it does not resize, reorder or group frames for a particular reconstruction model. The default input is one continuous video per venue with deliberate revisits; short patch clips may be added. The package is `src/preprocessing`, and its public entry point is `preprocess_capture(clips, output_dir, config=None, resume=True)`. Thresholds are in `configs/preprocessing.toml`.

It runs in five passes (probe plus four processing passes), each writing an artifact that later passes can resume from:

| Pass | Modules | Output |
| --- | --- | --- |
| 0. Probe | `probe.py` | `clips.json`: rotation, time base, frame-rate variation, colour/HDR, size, duration |
| 1. Score every frame (640 px greyscale) | `decode.py`, `scoring.py`, `tracking.py` | `all_frames.csv`: sharpness, exposure, timestamp gaps, motion, tracking reliability, flags |
| 2. Select | `selection.py`, `tracking.py` | `selection.json`: geometry keyframes, denser appearance frames, candidate pool |
| 3. Link | `revisits.py`, `graph.py`, `report.py` | `covisibility.json`, `report.json` |
| 4. Export (full resolution) | `storage.py`, `export.py`, `visualize.py` | frame images, `manifest.json`, `debug/` plots |

Shared record types and their JSON forms are defined in `contracts.py`; `config.py` loads the configuration.

### Output contract

```text
outputs/<capture_id>/preprocessing/
  run.json             config, input hashes, library versions, timings per pass
  clips.json           per-clip metadata
  all_frames.csv       one row per decoded frame: scores and flags
  selection.json       selection decisions, including the candidate pool
  manifest.json        selected frames: provenance, pool, keyframe link, reason, image path
  covisibility.json    nodes = geometry keyframes; sequential and revisit edges with measured weights
  report.json          low-quality intervals, tracking breaks, weak links, unlinked clips, loop links
  geometry_frames/     PNG, full resolution
  appearance_frames/   JPEG (quality configurable), full resolution
  debug/               timeline plot, contact sheets, revisit match images
```

Conventions:

- **Frame IDs:** `<clip_id>:<pts>`. The PTS is the stream's presentation timestamp in its time base; times are in seconds from the stream start.
- **Transform:** the only image transform applied is the clip's display rotation. Exported frames are upright, with the pixel origin at the top left, x pointing right and y pointing down. Analysis-resolution measurements record their scale relative to the exported frame.
- **Candidate pool:** unexported candidates are stored as IDs and can be decoded again from the unchanged source video.
- **Appearance frames:** these are linked to their geometry keyframe but have no camera poses; pose recovery happens downstream.
- **Consumers:** the reconstruction stage reads `manifest.json`, `covisibility.json` and the frame folders through `load_result(output_dir)`. Model-specific preparation happens in that stage's adapters.

Commands, Python usage, measurement semantics and current limitations are in
[Running preprocessing](PREPROCESSING.md). The implemented core handles SDR clips;
HDR is detected and requires an explicit SDR conversion before decoding. Revisit
matching is optional and reports “not run” when its dependencies are absent.

Schema 2 records per-frame edge fraction and re-blur loss in addition to sharpness.
Insufficient texture produces an informational annotation, not a quality failure.
Corner strength is screened against the whole frame before grid assignment;
reliability uses surviving track count and spatial coverage, not survival ratio.
Every accepted revisit has a debug match image and recorded timestamps/path.

Local revisit matches must also beat spatially distant same-image descriptor
alternatives on both sides (configured L2 distance ratio). Only unambiguous matches
enter geometric inlier and spread checks. `Edge.ambiguous_matches` counts discarded
raw local matches (zero for sequential edges); `revisits.rejected_repetitive` records
pairs that would pass without this guard. Pass-specific source fingerprints allow
link/export changes to reuse unchanged upstream artifacts.

## 3. 3D perception

The geometric front end estimates spatial information from the selected images. Camera poses describe camera position and orientation; intrinsics describe image projection; depth describes the distance to observed surfaces. Point maps associate image pixels with 3D positions, while tracks associate observations of the same point across views.

VGGT and VGGT-Ω are examples shown in the diagram. The available predictions, and whether point maps or tracks are produced directly or derived separately, depend on the selected method.

## 4. Geometric reconstruction

Reconstruction combines the estimated observations into a coherent scene representation. It aligns and fuses points, removes inconsistent observations, estimates surfaces and generates geometry suitable for downstream use. The visual representation and the geometry used for spatial reasoning serve different purposes.

### Photorealistic representation: 3D Gaussian splatting

Gaussian splatting represents the scene using 3D Gaussian primitives whose appearance is fitted to captured images using estimated cameras. Rendering these primitives supports views from positions other than the original capture viewpoints. Its role is to provide the visual appearance of the digital twin.

The follow-up adapters, checkpoint continuation and corrected navigation described
in this subsection are historical local experiments, not committed implementation;
see [source availability](STATE.md#historical-experiment-preservation).

The authored implementation is `src/splatting`. Its handoff is a schema-1 JSON
manifest referencing aligned RGB images, decoded camera-head intrinsics and
world-to-camera poses, aligned camera-Z depth and world-space point maps (refined
upstream when available). The `prepare_section_export` adapter also accepts saved
section-export NPZ observations, preserving their exact sparse point/pixel sampling,
owner-section RGB/padding masks, cameras and source pixel transforms. Missing geometry
is NaN; RGB supervision remains dense over valid pixels. The baseline and larger-budget
export therefore keep distinct geometry rather than sharing identical dense seeds.
`prepare_reconstruction` adapts a single joint VGGT prediction archive (as used by
Room M Block), retaining decoded cameras and depth-unprojected world points, with
per-view confidence filtering applied only to geometry, not RGB supervision.
It preserves source frame IDs, timestamps, image transforms and scene units.
Training-only point fusion initializes Gaussians; fixed-camera RGB/SSIM and depth
optimization uses gsplat with budgeted adaptive refinement. Checkpoints retain
optimizer/refinement/RNG state; standard Gaussian PLY retains all SH coefficients.
An explicit `continue_from` handoff can fork a completed checkpoint into a fresh
output with only its total step count increased. It retains the original schedule
horizon and terminal rates, optimizer/refinement/RNG state and input/runtime checks;
the original output remains available for quality comparison.

`src/rendering` supplies the shared differentiable RGB/alpha/camera-Z renderer.
The root scripts `train_gaussian_splat.py`, `render_gaussian_splat.py` and
`view_gaussian_splat.py` train, render posed views and launch a Python/Viser viewer.
The viewer derives movement speed, orbit targets and distance bounds from scene
scale. A per-client JavaScript keyboard bridge for pinned Viser 1.1.1 integrates
held-key time separately from render-frame deltas, preventing large idle/low-FPS
jumps, with speed/reset controls. Geometry stays in its original coordinate frame.
All execution targets the development server. Real CUDA tests, actual-capture runs,
preview review and real Chrome keyboard navigation are verified as recorded in
[STATE.md](STATE.md); held-out reconstruction artifacts remain. The exact schema, commands,
configuration and verification procedure are in [SPLATTING.md](SPLATTING.md).

### Scene geometry: mesh / TSDF

Explicit geometry represents surfaces and spatial boundaries for collision checking and navigation. A mesh describes surfaces with vertices and faces. A truncated signed distance field (TSDF) stores distances near observed surfaces and can support fusion and mesh extraction. This representation supplies geometric information that a photorealistic rendering alone does not establish.

## 5. Scene understanding

Scene understanding adds meaning to the reconstructed space. Object detections locate items, instance masks distinguish their visible regions, and semantic labels describe their categories. Open-vocabulary embeddings support matching user descriptions to scene content beyond a fixed list of labels.

## 6. 3D semantic map

The semantic map connects object and region descriptions to their spatial locations. It associates observations across views so that an item seen repeatedly can be represented as one scene instance, with a position, extent, category and searchable description or embedding.

## 7. POI / scene database

The scene database organises named destinations such as reception, meeting rooms and printers. It supports tagging, lookup and selection of those destinations in the viewer. Labels may be assigned by a person or assisted by scene understanding; a visual category alone does not establish a venue-specific name such as “Meeting Room 4”.

## 8. Navigation graph

Navigation represents where a visitor can walk and which areas are blocked by walls or furniture. A navigation mesh or graph connects traversable regions and destination locations. A pathfinding method, such as A*, searches this representation to produce a floor-constrained route to a selected POI.

## User-facing applications

### Web walkthrough

The web application presents the visual scene, POI interaction, search and route guidance. First-person exploration works independently of active navigation, using desktop keyboard/mouse controls and suitable mobile controls. Scene geometry supports movement constraints, while the visual representation provides the rendered environment.

### Phone navigation: optional AR

The phone-navigation branch represents the optional live-camera AR experience, distinct from mobile web exploration. Localisation connects the phone's current pose to the reconstructed scene so that destination guidance can be placed in the camera view and updated as the user moves.
