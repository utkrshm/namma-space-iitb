# spacegen architecture

```
video / images
   │ ingest      frames/{images, frames.json, selection.png}
   ▼
   │ sfm         sfm/{features, reference, sparse, undistorted, report.json}
   ▼
   │ depth       depth/<stem>.npy, alignment.json      (monocular inverse depth + fit to SfM)
   │ mvs         depth/mvs/<stem>.npy, mvs.json         (plane-sweep stereo, checked across views)
   ▼
   │ reslice     reslice/{preview, audit, images, extra.json}   (videos: extra frames where weak)
   ▼
   │ splat       splat/{scene.ply, cameras.json, metrics.json, checkpoint.pt}
   │             blocks/<k>/ + blocks/merged.ply         (large captures only)
   ├──────────► navmap + pois   nav/, pois/{pois.json, ...}   (scripts/navmap.py, scripts/pois.py;
   │                            rooms named from photos, room_names.py; runs after training,
   │                            next to the splat → mesh conversion, ~4 GB GPU)
   ▼
   │ audit       audit/{audit.json, sheet.jpg, timeline.png}
   ▼
   │ fill        scene_frame.json, fill/{scene.ply, fill.json, probes/}
   ▼
   │ tour        tour/{tour.mp4, tour.json}
   ▼
   │ demo        demo/{demo.mp4, demo.json}
   ▼
report.json, log.txt
```

`spacegen.pipeline.run` calls the stages in order. A stage whose output exists is
skipped, so runs resume. `audit.json` and `fill/fill.json` carry `made_from` (size and
mtime of `splat/scene.ply`, `contracts.file_stamp`): after a retrain they are redone, and
tour and demo render `fill/scene.ply` only when it matches the current splat.

## Conventions

These are also in `spacegen/contracts.py`.

- **World:** the SfM frame, in arbitrary units. `scene_frame.json` adds a rotation to a
  gravity-aligned frame (z up, floor at z = 0) and the length unit *camera height*. Its
  area camera indices count all cameras of `splat/cameras.json` (training and held-out),
  in order; `scene_frame.run_frame` reads it and remakes a file counted otherwise or
  made by the old floor rule (`version` < 2). The floor (`floor.py`) is the lowest real
  horizontal surface below the cameras: layers denser than the slabs beside them,
  reflections under a glossy floor rejected (mirror test, seen through a higher
  surface, short tracks), a higher surface kept only when the cameras over it are
  raised (a floor level, not furniture); tolerances in camera heights.
  `floor_confidence` and `floor_evidence` (every layer, its measures and verdict) say
  why. `scale` (`scale.py`) gives `metres_per_unit` with an error bar: the
  camera-height prior (1.5 ± 0.15 m, configurable) plus any extra `ScaleVote`; the
  metric-depth vote and a ceiling-height check (2.4–3.2 m) are reported, not used.
- **Camera:** OpenCV axes (x right, y down, z forward). `world_to_camera` is 4×4.
  Intrinsics refer to the stated width × height, with integer pixel centres.
- **COLMAP:** pixel centres at (0.5, 0.5); `sfm.solve.load_solution` converts them.
- **gsplat:** samples at (u + ½, v + ½); `splat.model.render` converts at the boundary.
  Every render goes through `splat.raster.rasterization`: gsplat for CUDA tensors, and
  for CPU tensors a PyTorch rasterizer with gsplat's rules (projection from
  `gsplat.cuda._torch_impl`, alpha ≤ 0.999, pairs below 1/255 skipped, stop before
  transmittance 1e-4). Tours, demos, support maps and audits therefore run on a CPU model,
  slowly (`scripts/cpu_preview.py`); training needs CUDA.
- **Files a resumed run reuses** (per-image caches, `frames.json`, `alignment.json`,
  reports, checkpoints) are written through a temporary file and renamed into place
  (`contracts.write_atomic`, `splat.model.write_json`), so a kill never leaves a
  truncated file that a later run trusts.

## Stage contracts

| Stage | Module | Input | Output |
| --- | --- | --- | --- |
| ingest | `ingest.py` | video file or image folder | `frames.json`: `name`, `index`, `position`, `timestamp_s`, `sharpness`, `width`, `height`. Images are upright, long side ≤ `ingest.max_long_side`. |
| sfm | `sfm/` | `frames/` | `undistorted/{images,sparse}`: COLMAP PINHOLE model of the largest reconstruction. `report.json` covers pairs, loop check, registration and reprojection error. `load_solution` returns `Solution` (cameras in capture order, image paths, points, colours, per-point views, frame records). |
| depth | `depth.py` | undistorted images, `Solution` | `depth/<stem>.npy`: float16 relative inverse depth at 1/`depth.downscale` resolution. `depth/alignment.json`: per image stem, `a`, `b` with inverse depth in SfM units = a · mono + b (fitted to the SfM points the image observes; images with fewer than 30 points or a median relative error above 15% have no entry). Since WP2 each entry also holds `tilt` (`a`, `b`, `c`, `d` with inverse depth = a · mono + b + c · u + d · v, u = x / width − 0.5 and v = y / height − 0.5 at integer pixel centres; null when the fit is rejected: a ≤ 0, error > 15% or > 0.5% of pixels at inverse depth ≤ 0), `heldout_error` (20% of the points left out) and `nonpositive`; older files load unchanged and get `tilt` added by the splat stage. `depth_fusion.py` (`fused_prior(depth_dir, stem, image)`) is the one entry point for a per-image depth target: `FusedDepth` with z-depth (SfM units) on the depth grid, confidence in [0, 1], the seam-free smooth map normals come from, a per-pixel source map and the kept stereo pixels (see its docstring). |
| mvs | `mvs.py` | undistorted images, `Solution`, `depth/` | `depth/mvs/<stem>.npy`: float16 z-depth in SfM units on the monocular depth grid, 0 where not measured. Plane sweep over the image's SfM depth range with window NCC against up to 6 source views (best half voting), kept where ≥ 2 source depth maps agree (1 px, 1%). `mvs.json`: per image, measured share, sources and the median difference to the fitted monocular depth. Runs inside the `depth` stage. |
| reslice | `reslice.py`, `audit.py` | `Solution`, depth, the video | Videos only. A `audit.preview_steps` splat in `reslice/preview/`, its audit in `reslice/audit/`. Weak segments get frames at `motion_step / audit.density` (not within half a step of a held-out frame), undistorted with an exact remap of the solved lens and registered by PnP (ALIKED + LightGlue to the segment's two training cameras, lifted with MVS or preview depth). `extra.json` lists each with `registered`, `inliers` and `camera`; `images/` holds the kept ones. Their monocular depth is fitted to the preview's depth and added to `depth/alignment.json`. `run_solution(run)` merges them into the `Solution` in capture order; they only ever train. |
| splat | `splat_stage.py`, `splat/`, `partition.py` | `Solution` (with extra frames), depth | `scene.ply` (3DGS layout, SH degree 3), `cameras.json` (refined train poses; `split` = train/val), `metrics.json` (held-out PSNR/SSIM/LPIPS, `psnr_cc` after an affine colour fit to the view itself, and `psnr_nb` after the colour map blended from the neighbouring training cameras, as tours render it), `checkpoint.pt` (including per-image `corrections`; mid-run checkpoints, every `checkpoint_every` steps, also hold the optimizer state, so a killed run of the same configuration continues from there). Training's depth target (`splat.depth_fusion`, default on) is the fused prior of `depth_fusion.fused_prior`: the monocular shape fitted to stereo (`splat.stereo_source`: `auto` = MVSAnywhere `depth/mvsa`, from `scripts/mvsanywhere_export.py` + `scripts/mvsanywhere_infer.py` in its own venv, non-commercial weights, where it has the image, else own MVS; `mvs`; `mvsanywhere`; `none`) in a sliding window, raw stereo on textured pixels, stereo dropped at depth edges, metric near depth feathered in. It is an L1 prior on alpha-weighted inverse depth weighted by the fusion's confidence, and a normal prior from the seam-free smooth map weighted by textureless × confidence (on stereo pixels too), both decaying over the whole run; Pearson correlation for images without a fit or stereo. With `splat.depth_fusion=false` the old prior: MVS depth where measured (full weight, no normal prior) and the fitted monocular depth elsewhere (metric depth, `depth/metric/`, swapped in for surfaces nearer than the image's SfM points), texture-weighted. 30% of the steps train the view with the largest recent error (`hard_view_share`), so surfaces seen in few frames fill in. Optional surface model (`splat/surface.py`, every switch off by default): flat Gaussians (`flatten_weight`), an extra pass rendering disc normals (shortest axis, facing the camera) and z² with the colour weights, depth–normal consistency (`depth_normal_weight`), depth spread along the ray (`depth_spread_weight`) and the normal prior on the disc normals (`normal_prior_target`); the PLY stays 3DGS. With `transient_views` > 0, `transients.find_transients` first writes `depth/transient/<stem>.npy` (uint8, depth-map grid) and `transient.json`. It flags pixels whose depth-target point at least that many training views see through, at least `transient_share` of those that see it (moving content such as a door that swings shut, or a wrong depth). Training gives flagged pixels the capture's own colour (no photometric loss or hard-view error) and no depth target, and seed points from them are dropped. Seeds: SfM points, stereo points (with fusion: the fused prior's kept stereo pixels at the fused depth; else raw own MVS) and *gap* seeds (fitted monocular depth confirmed by neighbouring frames, where MVS measured nothing: near blank surfaces such as door leaves). **Openings and reflections** (`reflectors.py`, `splat/reflect.py`): an ADE20K segmenter proposes windows, glass doors and mirrors; each opening's plane is fitted to one depth source around its region, and `reflectors.decide` labels it `mirror`, `glass`, `doorway` or `unknown` from the capture's geometry (mirror symmetry with a plane search and a control along the normal; doorway veto from walk-throughs and far-side views; glass needs a sill), with a `confidence` and the deciding `cues` (`depth/reflectors.json` version 4, `reflectors.jpg`; contract in the module docstring). Navigation reads all of them: mirror and glass are solid, a doorway must stay free, `unknown` follows the depth. Only a confirmed mirror is opaque (seed filter, carving, f0 0.8); doorways are left out of the reflection layer (`layer_planes`, at most 4 planes besides the floor and the mirrors). The floor is a reflector only when `floor_reflector` is on (off by default). The image is T + Σ S_k·Fresnel·R_k, with R_k the scene mirrored across plane k (half resolution) and S_k a learned per-Gaussian strength near the plane. `scene.ply` then carries `reflect_<k>` logits and `scene.reflectors.json` the planes; standard viewers ignore both and show the scene without reflections. Points and depth targets *seen through* a floor or mirror (the line of sight from a camera on its front side crosses the plane inside its bounds) are dropped as reflections; a real room behind a mirror's wall, filmed from its own side, keeps them. |
| audit | `audit.py` | `splat/` | `audit.json`: held-out views (PSNR after an affine colour fit), segments between consecutive training cameras (the interpolated in-between view's unrendered and unmeasured shares, turn, held-out views, dropped frames, `reasons`), and probe views (yaw ±30°, pitch ±15°, steps of 0.25 camera heights) with mean shares per kind. `sheet.jpg`: the worst views of each kind. `timeline.png`: checks along the video. |
| fill | `fill.py`, `support.py`, `scene_frame.py` | `splat/`, `sfm/` | `fill/scene.ply` adds `filled` (u1) and `support_0/1` (u32) properties. `fill.json` gives probes, hole shares before and after, generated share, and held-out scores after filling. |
| tour | `tour.py` | `fill/` or `splat/`, `scene_frame.json` | `tour.mp4` (H.264 yuv420p, `tour.width` × `tour.height`) and `tour.json` (sections; per section, the mean shares of unrendered (alpha < 0.5), unmeasured and near-camera pixels). Look-arounds sweep only the yaw range filmed by capture cameras within `tour.look_radius` of the standing point, at their median tilt; every 5° view is checked first (`tour.max_unmeasured`, `tour.max_unrendered`, and a median depth of at least `tour.min_view_depth` camera heights, so no close-up of a wall or shelf) and only the longest passing arc is shown; up to `tour.look_candidates` standing points (≥ 0.25 camera heights apart) are tried, else the area is skipped (`skipped` in `tour.json` lists each candidate's passing sweep and median shares). The overview (and the demo's build-up) is framed on what the cutaway keeps (`framing_distance`: 98% of its opaque Gaussians inside the frame from every orbit angle). The walkthrough (and the demo's highlight clips) follow `WalkPath`: walking pace, slowed to `max_turn_deg_per_s` where the capture turned on the spot, tilt at most 35° down, without a start or end looking more than 45° down. The walkthrough also leaves out a close-up at either end (`walk_span`: views nearer than `min_view_depth` or more than `walk_end_max_unmeasured` unmeasured, within the first and last quarter; `start_seconds`/`end_seconds` in `tour.json`). The overview keeps what lies under the floor (a glossy floor is half-transparent over a mirrored room). Look-arounds, the walkthrough and the demo's clips render with the capture's own exposure near each view (`exposure.CaptureExposure`): the training colour maps from `splat/checkpoint.pt`, blended by camera distance (`exposure_radius`, camera heights) and direction (`exposure_cone_deg`), smoothed over 0.25 s, and the identity map far from every capture camera. |
| demo | `demo.py` | as tour | `demo.mp4`: a top-down build-up in which each Gaussian appears at the first capture camera that sees it, with the path and current frustum drawn, then the highlight clips with the best min-over-clip score over 7 moments (sharpness × rendered⁴ × measured²). Generated Gaussians are left out of the build-up. `demo.turns` adds 360° turns for a filled model. `demo.json` lists the clips (`start_seconds` along the `WalkPath`) and scores. |
| pois | `pois.py`, `pois_rooms.py`, `room_names.py`, `pois_search.py`, `pois_export.py` | run folder (`sfm/` with undistorted frames, `frames/`, `depth/`), `nav/` grid, optional `pois_manual.json`; runs after splat training, alongside the splat → mesh conversion (never reads the splat) | `<out>/pois/pois.json` (contract below), `rooms.png`, `thumbs/<id>.jpg`, `search_demo.json`, `seg/` (label cache) and `<out>/nav_demo.html`. GPU: the ADE20K segmenter, then Qwen3.5-4B in 4-bit for room names (~4 GB; extra `rooms`). |

## Points of interest, rooms and search (`pois`)

CPU after the labels exist; labels come from the ADE20K segmenter (`segment_labels`, GPU, cached
as `<out>/pois/seg/<stem>.png` = class id + 1 on the depth grid). Everything is in the
navigation grid's floor frame (x, y metres on the floor, y up, z up, floor z = 0); world
coordinates are given next to it for the splat viewer.

- **Objects.** Labelled pixels lifted with the fused / MVSAnywhere depth (confident, off depth
  edges, not behind mirror or glass planes) → 8 cm voxels per class → connected clusters seen in
  `min_frames` frames from camera positions at least 0.3 m apart, with a class-plausible size.
  The ADE20K classes that become POIs, their words and size limits are `pois.CLASSES`.
- **Contract** (`pois.json`, `version` 1): `frame` (grid origin, cell, transform), `start_xy_m`,
  `pois[]` (`id`, `label`, `category`, `aliases`, `hints`, `kind` object | manual, `class`,
  `confidence`, `frames`, `box` {centre, size, yaw, corners in metres and world units, footprint},
  `centre_m`, `centre_world`, `standing_point` {xy_m, xy_world, distance_m, source},
  `view` {position, look_at in metres and world units}, `best_frame` {stem, index, bbox_norm},
  `thumbnail`, `room`, `route_from_start` {found, length_m}), `rooms[]` (`id`, `label`,
  `aliases`, `confidence`, `polygon_m`, `area_m2`, `centre_m`, `standing_point`,
  `route_from_start`, `pois`; with photo names also `category`, `confidence_level`, `sign`,
  `names_from`, `photo_evidence`), `search.docs[]` (tokenised documents for `pois_search`),
  `manual.unmatched`, `stats`, `provenance`.
- **Standing point:** a walkable cell 0.5–2.5 m from the object with a clear line to it; the
  cameras that saw it come first. Reachability is verified with `navmap.route` from the first
  camera position. A POI without one is exported with `standing_point: null` (no route offered).
- **Rooms:** watershed on the width of the walkable area, merged where the pass between two
  basins is not narrower than the rooms it joins by `room_peak_height`; doorway planes of
  `reflectors.json` are cut when present. A click resolves to the room whose polygon holds it.
- **Room names** (`room_names.py`, `PoiConfig.room_names` = "photos"): frames go to the room
  their SfM points land in (9-frame majority in capture order, runs under 6 frames join their
  neighbours); 6 frames spread over each room go one at a time to Qwen3.5-4B (4-bit NF4, thinking
  off), which picks one zone from fixed definitions (`ZONE_RULES`); `room_names.vote` names the
  room (a bed or toilet in ≥ 2 images and ≥ 20% wins; a corridor needs most images; else the
  commonest room zone, with zones in ≥ 2 images and ≥ 25% giving an open-plan label such as
  "living room + dining room"; confidence from the winner's share of all images). The doorway
  frames are asked for a door sign (`sign`, an alias only). Rooms also get `category`,
  `confidence_level`, `names_from` ("photos" | "objects") and `photo_evidence` (frames, zones,
  objects, counts). The object rule (bedroom, kitchen, living room, bathroom, dining area, study,
  corridor, else "room N") names rooms without frames, is kept as an alias, and is the fallback
  when the model cannot load (`stats.room_names.model_error`); "objects" uses only it. Venue
  names ("Meeting Room A") come from `pois_manual.json` and win over both.
- **Search:** `pois_search.search(index, query, k)`; the rules are in its docstring and are
  repeated in `nav_demo.html`; a test runs both on the same queries under Node.
- **Ids** are the class plus the centre on a 0.5 m grid, so manual edits survive re-runs.

## Viewer kit (`spacegen/viewer_kit/`, `viewer_export.py`)

CPU; takes the outputs of `navmap` and `pois` and gives the web viewer search, picking, routes and
walking without touching it. Guide and API: `spacegen/viewer_kit/README.md`.

- **Export:** `scripts/export_viewer_bundle.py RUN --nav DIR --pois DIR --out DIR` →
  `nav_bundle.json` (`spacegen.nav_bundle`, `version` 1) + `thumbs/`. Contents: the grid (clearance layer,
  run-length coded; walkable = clearance > 0), POIs with box footprint, standing point and camera view, rooms,
  search index, `transforms` (`world_to_floor` from `grid.json`, `viewer_from_world` 4x4 or null,
  `metres_per_unit`). All floor values are metres in the floor frame; the module converts to world units and
  to the viewer's space (y up, camera-height units): `viewer = viewer_from_world * world`.
- **Viewer space:** the matrix is the viewer's own (`meta.json`, from `web-viewer/tools/build_scene.py`: scene
  frame spun about up so the plan's long axis is x, axes swapped, divided by the camera height).
  `viewer_export.viewer_from_world_builder` repeats it from `scene_frame.json` + the splat when only a splat
  is at hand; `scripts/check_viewer_mapping.py` checks the chain on a capture (matrix identical to the viewer's
  code, cameras on the grid's path, density of Gaussians against the obstacle layer).
- **Module:** `navkit.js` (+ `.d.ts`, dependency-free ES module): search, pick, planner and turn steps (the
  algorithms of `pois_search` / `navmap`, equal to them on real grids), `clampMove` (slides along obstacles,
  never enters a blocked cell), guided walk (`walk(route).at(t)`: eased start/stop, rounded corners kept on
  walkable cells, rate-limited heading), coordinate conversions, `flyTo`. `navkit-three.js` builds route
  ribbons, POI markers, room outlines and a beacon from the viewer's own `THREE`.
- **Tests:** `tests/test_viewer_kit.py` runs the module under Node on a synthetic scene and on the real
  bundles against the Python implementations (routes, steps, search ranks, picks), checks collision and walks
  on the Python grid, the three.js helpers against a real three.js build, `.d.ts` against the exports and
  `tsc --strict` on a usage file.

## Held-out split

Every 8th chosen frame (`frames.json` `position % 8 == 0`) is held out and never trained
on. For image folders this is the standard 3DGS split. Unregistered frames do not shift
it.

## Large captures

When there are more training images than `partition.max_images_per_block`, cameras are
clustered by position (k-means). Each block trains on its own cameras plus cameras that
see at least `partition.overlap` of its points. Gaussians go to the block whose own
cameras see them best (Σ 1/depth²). The merged model is fine-tuned on every image at
full resolution.

## Marking generated content

`support` is a 64-bit mask over 64 Fibonacci directions: from which directions training
cameras saw each Gaussian with at least 0.5 px of weight. `filled` = 1 marks Gaussians
seeded from inpainted probe views. For any camera, `support.support_map` renders the
share of each pixel's weight that comes from Gaussians measured from a nearby direction.
`fill.measured_share` reports unrendered, measured and generated-or-unsupported shares.
