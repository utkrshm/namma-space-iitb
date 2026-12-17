# live_capture: smartphone video to navigable digital twin

This package turns one walk-through video of an indoor space into a web scene with a photoreal Gaussian
splat, a collision mesh, labelled places and obstacle-aware routing. Architecture diagrams:
[page 1](docs/flowchart_1.png) (video to camera poses), [page 2](docs/flowchart_2.png) (depth and the
splat), [page 3](docs/flowchart_3.png) (mesh, labels and the web scene); `docs/make_flowchart.py` redraws them.

## Inputs

| Input | Required | Contents |
|---|---|---|
| `video.mp4` | yes | one continuous walk through the space, any phone, portrait or landscape |
| `track.json` | no | per-frame device pose and gravity (ARCore / ARKit); used only as a local motion, gravity and scale prior |
| `config/spacegen_config.json` | yes | keyframe and matching settings |
| label category list | yes | the places to find, e.g. doors, fire exits, restrooms, lifts, extinguishers, stage, electrical shaft |
| door outlines | no | one JSON per closed door the walker must not pass (made with `mesh/edit/door.py`) |

Coordinates: COLMAP conventions (world-to-camera, OpenCV camera axes) up to the scene bundle, which is written
in a floor frame (floor at height 0, gravity down). Units are metres when a tracking log is present.

## Stages

### 1. Keyframes and features (`vendor/spacegen`)
`spacegen run video.mp4 --out RUN --until sfm` picks the sharpest frame per motion step (no gap over 0.75 s),
keeps frame ids and timestamps in `RUN/frames/frames.json`, matches ALIKED + LightGlue features between
temporal neighbours and finds revisits with DINOv2 retrieval. `poses/sfm_match.py` is the resumable GPU
matcher.

### 2. Camera poses (`poses/`)
| Step | Script | In -> out |
|---|---|---|
| pair check | `gpu_db.py` | matches -> COLMAP database with retrieval pairs that neighbouring frames also support |
| focal calibration | `calib.py`, `recal.py` | small solve on a well-textured run of keyframes -> calibrated intrinsics; weak retrieval pairs dropped, pairs re-verified |
| false loop closures | `rel_rot.py`, `rot_filter.py` | rotation chain from sequential pairs -> retrieval pairs that disagree removed |
| global solve | `gpu_solve.py` | database -> one connected sparse model (CUDA pycolmap, global positioning) |
| device motion prior (optional) | `probe.py`, `motion_prior.py` | tracking log -> relative-motion constraints between neighbouring frames |
| floor-level terms (optional) | `prep.py` | cameras grouped by floor -> shared-height constraints |
| joint refinement (optional) | `fit_height.cpp`, `fit_smooth.cpp`, `export_smooth.py` | Ceres: reprojection + device motion + level floors + smooth vertical speed -> refined model |
| install | `promote.py` | refined model (or the global-solve model without a tracking log) -> the run's SfM result, undistorted images |
| floor-consistent poses (optional) | `poses_corrected.py` | refined keyframes -> poses for every training frame |
| checks | `checks/` | reprojection error, floor levelness, gravity agreement, coverage over time |

Build the refinement programs against Ceres (environment prefix `E`):
`g++ -O3 -DNDEBUG -std=c++17 -I$E/include -I$E/include/eigen3 fit_smooth.cpp -o fit_smooth -L$E/lib -lceres -lglog -lgflags -Wl,--no-as-needed $(ls $E/lib/libabsl_*.so) -Wl,-rpath,$E/lib`

### 3. Extra keyframes (`keyframes/double.py`)
The middle video frame of every keyframe gap, posed by PnP against both neighbours -> `RUN/reslice/extra.json`.
This roughly doubles the training views without a new solve.

### 4. Depth (`depth/`)
`export.py` writes the poses for the depth models; `mvsa.py` runs MVSAnywhere (posed multi-view depth);
`silica.py` runs SILICA on every 4th frame for glass and reflective surfaces; `fuse_mvsa.py` fuses multi-view,
glass and scale-aligned single-image depth (Depth Anything V2) into one depth per pixel, keeps multi-view
consistent depth and records the source of every pixel. `check_mvsa.py` reports each source's share and
writes side-by-side images.

### 5. Gaussian splat (`splat/`, uses `vendor/r2`)
| Step | Script | Settings |
|---|---|---|
| inputs | `prepare.py`, `prepare_mvsa.py` | 720x1280 frames, poses, fused depth priors, initial Gaussians from SfM points |
| training | `train_fast.py` | single block, 12 epochs, batch 4, depth prior, Gaussian cap 8 M, MCMC relocation off |
| pose and exposure fix | `pose_refine.py` | each camera re-aligned against the frozen splat; per-frame exposure |
| fine-tune | `train_refine.py` | 4 epochs on the refined poses, warm-restart learning rate, needle penalty, more samples from high-error frames |

### 6. Collision mesh (`mesh/`)
| Step | Script | Settings |
|---|---|---|
| near and far TSDF | `mesh_mvsa_fx.py`, `mesh_mvsa.py` | 4 cm voxels; depth up to 3 m (near) and 6 m (far) |
| combine | `combine.py` | far triangles only where no near surface is within 0.35 m; at most 2 M triangles |
| carve double walls | `edit/carve.py` | triangles that fused-depth rays pass through are removed |
| clear the walking path | `edit/body_clear.py` | nothing within 0.30 m of any camera |
| door panels (optional) | `edit/door.py`, `edit/add_door.py` | one panel per door outline |

`walkpath_fx.py` reports double floors along the walked path and `coverage.py` compares near and far
surface coverage.

### 7. Labelled places (`labels/`)
`build_requests.py` -> `worker.py` (Qwen vision-language model through vLLM, on keyframes, with the category
list) -> `build_pois.py` (triangulate boxes across views, cluster per category) -> `verify_requests.py`
(second look on clear crops) -> `clean_pois.py` (sign text sets the category, duplicates merged, evidence
minimums, thumbnails).

### 8. Web scene (`viewer/`)
`streaks_all.py` removes needle Gaussians (longest axis > 20 cm and > 6x the middle one);
`export_scene_to.py <ckpt> <mesh> <labels> <out dir> [title]` writes the scene bundle (splat, floor-frame GLB
collider, navigation graph, walkable grid, minimap, labels, video) and `repack_glb.py` packs the collider;
`splat-transform -g 0 -H 3` compresses the splat to SOG; `upload.sh` and `finalize.py` publish the files
to object storage and then add the scene to the scene list. A browser walk test (route to a label planned,
walked and reached) checks the published scene.

## Requirements and assumptions

- One NVIDIA GPU with CUDA (matching, global solve, depth models, training).
- Metric scale and drift correction come from the tracking log; without one, the poses come from the
  image-only global solve.
- The floor-level terms assume level floors at discrete heights; leave them out for ramps or sloped floors.
- Python environments: spacegen, the r2 splat environment, a CUDA pycolmap build with Ceres, and vLLM for the
  labeller.
- Scripts name their run and output folders as constants near the top; set these for a new capture.

## Result on the competition capture

26.5 min corridor + auditorium walk with an ARCore track: 8,805 training views, 8.0 M Gaussians, 25.95 dB PSNR
(26.72 dB after per-frame colour fit) on 88 held-out frames, a 1.93 M-triangle collision mesh and 28 labelled
places.

## Vendored code
- `vendor/spacegen`: keyframe selection, features, retrieval and single-image depth.
- `vendor/r2/src`: splat training, depth and scene-bundle modules imported by `splat/`, `depth/` and `viewer/`.
