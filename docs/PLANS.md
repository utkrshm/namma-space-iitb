# Project plans

Record substantive decisions and their implementation steps here before execution. Timestamps use `DD-MM-YY HH:MM:SS IST`, with 24-hour time in Indian Standard Time (`Asia/Kolkata`, UTC+05:30). Latest entries get recoreded first, stale entries come later.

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

## 25-11-26 17:30:00 IST — Window and mirror planes as depth targets instead of carving (experiment)

- **Status:** tested at 10k on m-block (25-11-26); default stays off. `plane` is the candidate; `plane_unsupervised` not adopted (see Results).
- **Decision:** New `splat.reflector_depth` = `off` | `plane` | `plane_unsupervised`
  (`splat.train.reflector_depths`). For every non-floor plane of the reflection layer
  (WP4 planes, confirmed or undecided), each depth-grid ray is cut with the plane. Inside
  the frame's Mask2Former glass mask (cached in `depth/glass_masks/`) and within the
  plane's bounds grown by `reflector_depth_margin` camera heights, the depth target is the
  plane at full weight, unless the prior lies in front of it by more than `tau` (curtains,
  bars). `plane_unsupervised` also removes the target where the mask missed: outside the
  mask, inside the plane's own bounds, a prior behind the plane by more than `tau`.
- **Rationale and trade-offs:** raw MVSAnywhere sees through glass and into mirrors
  (multi-view consistent), so the frozen WP3 prior teaches the room outside or the
  reflected room. Carving (`splat.carve`) deletes Gaussians per step and depends on exact
  planes; a depth target only pulls geometry to the surface, and a wrong plane costs blur,
  not a hole. Leaving missed pixels unsupervised stops frames whose mask failed from
  voting for the room behind. Cost: the view through the glass is painted on the plane
  (no parallax). On m-block WP4 abstains on both window planes; their bounds may cover
  only part of a window, hence the margin for masked pixels. m-block has one small wall
  mirror (refs2 does not label it) and one window behind a curtain.
- **Affected components:** `config.SplatConfig`, `splat/train.py`, `reflectors.cached_glass_masks`;
  tests `tests/test_reflector_depth.py`.
- **Implementation steps:** 10k-step arms on `round2/m_block` with `--preset round2`
  (current pipeline): `rd_base`, `rd_plane`, `rd_plane_unsup`; WP0 scoreboard against
  `refs2` with the WP1 frame; a glass-region metric on held-out views (share of glass
  pixels rendered behind the plane, depth error to the plane); visual sheets.
- **Completion criteria:** held-out PSNR within 0.1 dB of `rd_base`; glass pixels behind
  the plane cut by ≥ 50%; flatness and depth columns not worse beyond repeat noise.
- **Results (10k, one seed each, 26 held-out views; `outputs/spacegen/r2/refldepth/`):**
  PSNR +0.11 (`plane`) and +0.15 (`plane_unsupervised`) dB, both within the bootstrap
  interval. Geometry against refs2 (world rms %H) 1.39 → 1.05 (`plane`) and 1.15
  (`plane_unsupervised`), both outside the interval. LPIPS +0.006 for `plane_unsupervised`
  (outside the interval), unchanged for `plane`. Mirror pixels on held-out views
  (~10.5k px): rendered behind the mirror 124 → 7 → 0. Window pixels (~8k px, the strip
  above the curtain): behind 1814 → 1973 → 1949, unchanged; Gaussians behind either plane
  78 / 83 / 91 of 1.5M. Only the mirror half of the criteria is met. `rd_base` already put
  the mirror at the surface on 98.8% of its pixels, so m-block is a weak test. Next: new_home
  (hand-labelled mirrors in refs2) and repeat seeds.

## 24-11-26 14:31:13 IST — Local Gaussian splat viewer

- **Status:** adopted; implemented and verified on the local M Block splat.
- **Decision:** Replace the Viser browser viewer with a Tk desktop window rendering
  the existing Gaussian model through the shared CUDA gsplat renderer. Accept the
  existing camera contract and SpaceGen camera lists, including adjacent camera files.
- **Rationale and trade-offs:** Local desktop controls avoid browser WebGPU and a
  server while preserving full spherical-harmonic rendering; CUDA and Tk are needed.
- **Affected components:** splat viewer, optional dependencies and viewer documentation.
- **Validation:** render a real SpaceGen PLY and camera to an image, exercise the local
  window when a graphical display is available, and run the relevant checks.

## 23-11-26 18:38:51 IST — WP3: raw MVSAnywhere with stereo-first gap filling

- **Status:** adopted; implementation and validation in progress on `r2/surface`.
- **Decision:** splat training uses raw MVSAnywhere camera-Z depth wherever it is
  finite and positive. Only missing or invalid pixels may be filled by the independent
  stereo-first, relative-monocular-guided method. A per-frame fallback flag records
  activation without emitting a warning; unresolved pixels stay invalid. Own MVS and
  mono-first fusion remain research experiments, not WP3 training alternatives.
- **Rationale and trade-offs:** Coffee Room reference-depth comparisons and visual
  inspection favour preserving raw MVSAnywhere depth; the guided fallback supplies
  missing values without changing valid stereo. Mirrors and reflections need further
  evaluation. Only WP3 integration changes now; other work packages retain their
  existing contracts until their own integration.
- **Affected components:** WP3 depth-prior loading, seed/normal handling and their
  diagnostics; `docs/ARCHITECTURE-R2.md` and `docs/DEPTH_EXPERIMENTS-R2.md`.
- **Validation:** check unchanged valid stereo, missing-frame and pixel fallbacks,
  invalid normals, silent per-frame reporting and real-capture compatibility.

## 18-11-26 02:00:46 IST — Repair experimental benchmark inputs and provenance

- **Status:** Adopted for the experimental DA3 branch after review; no production backend change.
- **Decision:** Restore the tracked VGGT submodule mapping. Remove the obsolete cached MVSAnywhere arm from the superseded initial evaluator while retaining own-MVS results needed by the corrected verifier. Resolve Torch Hub checkpoints using its environment precedence and require both historical auxiliary weights when generating a manifest.
- **Rationale:** Fresh inference must not depend on an unrelated old MVSAnywhere cache, and a provenance manifest must not silently omit the auxiliary model weights. The corrected three-way evaluator continues to use fresh MVSAnywhere outputs.

## 18-11-26 02:00:35 IST — Make experiment inputs portable

- Status: adopted. Allow the cached scene root and fresh MVSAnywhere artifact root to
  be set independently through environment variables, retaining legacy defaults.
- All three CPU runners share the scene root; the independent runner's fresh root
  defaults beneath the configured scene root. Document layouts, commands, and the
  no-metric-depth limitations. Keep generated and visual files outside version control.

## 18-11-26 01:58 IST — Validate DA3 inference and group isolation

- **Status:** Experimental; no production change. Keep the separate `da3` project.
- **Decision:** Record a real, single-reference historical-input replay and expose a nonvisual smoke script for repeatability. A root-level group with the historical requirements cannot coexist with unconditional production core dependencies in one uv lock, even if another group is declared conflicting; `--only-group` affects installation, not this resolution constraint.
- **Rationale:** Preserve the requested unified core and historical DA3 stack instead of silently changing production dependencies or presenting a root group that does not resolve.

## 18-11-26 01:48:29 IST — Isolate experimental DA3 benchmark dependencies

- **Status:** Experimental, at the user's request; no production backend change.
- **Decision:** Use a separate uv project with a `da3` dependency group for the historical NumPy 1 / CUDA 12.1 DA3 environment, while keeping the unified root and spacegen stacks intact. Use a pinned external official DA3 checkout, rather than installing its full upstream dependency list, which includes optional heavyweight components.
- **Rationale:** DA3's upstream NumPy <2 requirement conflicts with the root and spacegen core NumPy >=2.4.6; uv conflict groups cannot make incompatible core requirements optional. The original benchmark also used Torch 2.5.1, not the unified production version. Separation makes that difference explicit.
- **Verification:** Lock and sync the experimental group, import the real DA3 API, and retain the corrected benchmark methodology, its provenance and limitations without committing outputs or generated images.

## 18-11-26 01:44:17 IST — Retain monocular-guided fusion for exploration

- Status: working experimental preference, not a change to the production default or
  module contracts. Retain monocular-guided fusion with Niantic MVSAnywhere as the main
  backend rather than adopting the independent stereo-first alternative at this time.
- The user's visual preference on two frames favours the fused boundaries; it is not a
  validation of general accuracy. Do not add an edge-aware step now: it adds complexity
  and the existing fused boundaries are preferred. Revisit resizing later.
- The comparisons are exploratory: held-out points are not independent of SfM and
  precomputed stereo, cross-view and normal scores are proxies, and historical cached
  MVSAnywhere provenance is not cryptographically verifiable. More varied scenes and
  independent accuracy evidence are needed before a production decision.

## 18-11-26 01:16:32 IST — Promote shared ML stack to core dependencies

- **Status:** Adopted at the user's request.
- **Decision:** Make Torch, Torchvision, SciPy (`>=1.14,<2`), LightGlue, Kornia, Hugging Face Hub, Transformers and setuptools (`>=75,<81`) core dependencies. Remove optional groups whose only dependencies are promoted to core; retain feature-specific groups such as splatting, reconstruction, viewer and SfM.
- **Rationale:** Development groups should select feature-only packages, not create different versions or omit common ML/numerical libraries. A single core resolution removes conflicts between the former alignment, floor, revisits and refinement groups.
- **Affected components:** Root and `spacegen` project manifests and locks; setup commands in preprocessing, reconstruction, SfM, loop-closure and refinement documentation.
- **Verification:** Regenerate and check both uv locks, and resolve each project with all remaining extras plus the dev group. Runtime CUDA verification remains separate from dependency resolution.

## 17-11-26 18:16:08 IST — Deduplicate and feather stereo completion

- Status: adopted. Keep prior `independent/` artifacts as the flawed v1 baseline.
- Deduplicate each camera/point track membership before splitting or evaluation. Replace
  the hard 1% support switch with a continuous blend between the SfM-fitted fallback and
  local stereo-conditioned mono completion. Add regression tests for duplicates and
  support-transition continuity; rerun CPU comparisons in separate outputs.
- Additionally compare the 12 fresh, independently generated MVSAnywhere reference
  maps per scene on matched reference/target pairs at offset two, alongside own MVS and
  cached Niantic on the same references. Use fresh stereo for both cross-view endpoints.
  Fresh inference has no external metric-monocular input; its input-normalization SfM
  tracks may overlap the evaluation split and must be disclosed.

## 17-11-26 17:50:23 IST — Independent stereo-first experiment

- Status: adopted; prior "stereo-first" is a shared-WP2-guide detail ablation.
- Add a separate CPU-only experiment: start from raw stereo, build a locally fitted
  relative-mono guide from stable stereo, retain trusted textured stereo, and use the
  training-only SfM mono fit with low confidence when stereo support is inadequate.
  Never use WP2 fusion output in the experimental method. Evaluate raw, WP2 and the
  independent method using grouped-pixel held-out observations, dense, stereo-present,
  gap and textureless masks and cross-view / normal-smoothness proxies. Preserve prior
  artifacts; make their shared-guide dependency explicit. Keep metric monocular inputs
  excluded and accurately document the limits of Python file-access checks.

## 17-11-26 17:27:50 IST — Include cached MVSAnywhere and dense comparison

- Status: adopted.
- The earlier exclusion was overbroad: a camera-height prior is permitted by the user;
  metric monocular depth or its scale estimates are not. Audit the actual historical
  exporter, logs and scene-frame vote usage before accepting each cache. Keep experiment
  reads of metric depth, its scale, saved alignment and scene-frame files forbidden.
- Compare each backend separately with common support across its three methods and also
  compare the two fused methods on their own common dense and textureless supports.
  Preserve the original run, use more uniformly sampled adjacent pairs, and report that
  historical job/cache provenance cannot be cryptographically established.

## 17-11-26 — CPU-only stereo-first exploration (initial decision)

Keep this experiment outside production modules. Use existing relative monocular and
own-MVS maps in SfM units, fit the guide on a deterministic per-image subset of SfM
observations, and evaluate the remaining observations. Compare stereo-primary depth
against the existing mono-primary fusion and raw stereo, with common valid masks,
coverage, cross-view disagreement and local normal scatter. Do not load metric depth,
metric scale or the stored full-data monocular alignment. Existing MVSAnywhere exports
were initially excluded pending a provenance audit; superseded by the decision above.

## 14-11-26 19:30:00 IST — spacegen WP3a round 3: plane coverage

- **Status:** implemented (same switch).
- **Decision:** fused depth as plane evidence; agreement after one depth rescale per
  frame, 5 % for stereo-backed depth, 3 % + 5 % × textureless for monocular-only depth,
  depthless pixels filled next to agreeing ones; pixels may take another kind's plane
  under the strict test; candidate window 30 frames, label erosion 1 pixel.
- **Rationale:** training A/Bs showed the world planes helped only as far as they
  covered (52–63 % of wall/floor/ceiling pixels); MVSAnywhere depth is off by 2.8 %
  (median) per frame against the world planes, so an absolute 3 % test refused most.

## 14-11-26 00:40:00 IST — Round 2 production runs on branch `vyas-round-2-test`
- Status: adopted
- Decision:
  - The team's answers (14 Nov): MVSAnywhere's non-commercial licence is acceptable; all four
    captures are shown (coorg, new_home, vyas_room, room_m_block); a teammate deploys the web
    app on their Cloudflare account. This branch's job is the best splat and the best
    navigation output (walkable map, routes, POIs, viewer bundle) for every capture.
  - Work continues on the new branch `vyas-round-2-test` (from `feat/r2-glass-mirrors`, with
    `r2/stages` merged: `navmap → pois → viewer_bundle` stages, `--preset round2`,
    `depth.stereo`).
  - Production runs go to `outputs/spacegen/round2/<capture>/`: the frames and cameras of the
    earlier runs (symlinks), then the whole pipeline from the depth stage with
    `--preset round2 --set depth.stereo="mvsanywhere"` at full length (30k steps), from a
    frozen checkout (`/home/utkarsh/r2-wt/prod`) so later edits cannot change a running job.
    Order: room_m_block first as the end-to-end test of the new `run()`, then vyas_room,
    new_home (after its `p3_fd` comparison is read) and coorg.
  - Pipeline fix found while preparing them: MVSAnywhere ran before re-slicing, so re-sliced
    frames had no stereo depth; it is now refreshed after the reslice stage. Its export also
    estimated the floor without the dense depth evidence when the run had no scene frame yet.
  - In parallel: (a) coorg through floor, navigation map, rooms and POIs for the first time,
    with general fixes for big multi-room captures (`r2/coorg`); (b) diagnosis of the doubled
    walls on vyas_room, separating camera drift, depth priors, plane assignment, the mirror
    and training (`r2/walls`); (c) viewer integration continues in the clone (`r2/nav-poi`).
- Rationale and trade-offs: frames and cameras are reused because the A/B results were
  measured on them and SfM of the large captures takes hours; depth and everything after it
  is recomputed with the current code so the result is what the documented command gives.
  Held-out frames stay held out (1 in 8) so every shown model has honest metrics.
- Affected components: `spacegen.pipeline`, `scripts/mvsanywhere_export.py`, outputs only.

## 13-11-26 23:59:00 IST — Round 2 pipeline: navigation, POIs and viewer bundle as stages, presets, stereo option

- **Status:** adopted on `r2/stages` (from `feat/r2-glass-mirrors`).
- **Decision:** wire the Round 2 modules into `spacegen.pipeline`: stages `navmap`, `pois` and
  `viewer_bundle` after `splat` (`nav_stages.py`), `--from`/`--until`, a stage record `stage.json` per
  folder (hash of the stage's settings and input files; skipped while unchanged and the outputs exist;
  deleted before and written after the work), and they run when the splat is skipped or failed. The stereo
  source is `depth.stereo = mvs | mvsanywhere | auto` (`stereo.py`; MVSAnywhere runs as two scripts, the second
  in a configured interpreter; `auto` falls back to own MVS). Named setting sets (`presets.py`, `--preset`,
  also in `scripts/experiment.py`); `round2` = the validated geometry switches. Defaults are not changed.
- **Rationale and trade-offs:** judged on a live web app and on cloning the repository: one documented command
  must give video to twin, navigation, POIs and the viewer bundle. The nav stages need only cameras, depth and
  the scene frame, and cost minutes on the CPU, so a failed splat should not cost the web app's data. The
  stage key uses file names, sizes and mtimes (cheap, follows links) rather than content; a touched input
  redoes the stage, which is safe and slow only for `navmap` (minutes). `--preset` precedence is defaults <
  `--config` < preset < `--set`. MVSAnywhere stays optional (non-commercial weights, own environment); the
  unchanged default `depth.stereo = mvs` keeps old behaviour. The scripts `navmap.py`, `pois.py` and
  `export_viewer_bundle.py` stay as thin entry points of the same functions (the bundle logic moved to
  `viewer_export.export_bundle`).
- **Affected components:** new `nav_stages.py`, `presets.py`, `stereo.py`; `pipeline.py`, `cli.py`, `config.py`
  (`depth.stereo`, `depth.mvsanywhere_*`), `viewer_export.py`, `scripts/{export_viewer_bundle,experiment,
  mvsanywhere_infer}.py` (infer: atomic per-image writes and skip of images already written),
  `configs/default.toml`, `spacegen/README.md`, `spacegen/docs/ARCHITECTURE.md`, `docs/STATE.md`.
- **Implementation steps:** stages and records -> presets -> stereo option -> twin validation -> docs.
- **Completion criteria:** `tests/test_stages.py` passes; a twin of `vyas_room_r2` run from `navmap` to
  `viewer_bundle` equals the scripts' outputs on the same inputs and a rerun skips the three stages;
  MVSAnywhere stage wiring resumes after a kill. Not covered: sfm, depth and splat through the new
  `run()`; flipping defaults to `round2` (after the last A/B).

## 13-11-26 23:45:00 IST — spacegen Round 2: geometry configuration chosen; Round 2 critical path

- **Status:** adopted as preset `round2` (defaults flip after the new_home run).
- **Decision:** fused MVSAnywhere depth prior + round-3 world planes + flat Gaussians +
  depth–normal consistency (`splat.depth_fusion=true splat.stereo_source=mvsanywhere
  splat.planar_prior=true splat.flatten_weight=0.1 splat.depth_normal_weight=0.05`). The
  depth-spread term is left out: it lowers depth error further but costs PSNR and holes.
- **Evidence (10k steps, same held-out views, scoreboard v2 with world-level flatness;
  `r2/ab3`, `r2/ab4`; world rms = RMS distance of wall/floor/ceiling points from one
  plane per physical surface over all held-out views, % of camera height):**

  | capture | arm | PSNR | depth err | world rms | wall normals | cross-view p90 |
  |---|---|---|---|---|---|---|
  | m-block | old default (repeat) | 21.73 | 1.65% | 1.79 | 8.9° | 0.6% |
  | m-block | fused MVSAnywhere | 21.85 | 1.42% | 1.12 | 9.8° | 0.5% |
  | m-block | + planes r3 | 21.83 | 1.44% | 0.85 | 7.6° | 0.5% |
  | m-block | + planes r3 + flatten + depth–normal | 21.75 | 1.31% | **0.65** | 6.3° | 0.4% |
  | m-block | + spread 0.1 | 21.64 | 1.20% | 0.87 | 6.1° | 0.3% |
  | vyas_room | old default (repeat) | 22.98 | 1.28% | 2.36 | 9.1° | 0.9% |
  | vyas_room | fused MVSAnywhere | 23.27 | 1.15% | 2.36 | 8.9° | 0.9% |
  | vyas_room | + planes r3 | 23.07 | 1.13% | 2.13 | 8.0° | 0.8% |
  | vyas_room | + planes r3 + flatten + depth–normal | 22.74 | 0.98% | **1.82** | 6.5° | 0.6% |

  Against the old default: world-level wall error −64% (m-block) and −23% (vyas_room),
  depth error −21% and −23%, wall normals −29%, PSNR +0.02 and −0.24 dB (repeat-run
  noise 0.1–0.35 dB). Per-view flat rms hid this: the older raw-MVSAnywhere + per-frame
  planes arm leads per view (0.64%) but ties or loses in world space (1.06 / 2.40).
- **Round 2 critical path (due 30-11-26):** (1) viewer integration of POIs, search,
  routes and guided walk (clone of the viewer repository, branch `r2/nav-poi`, from the
  viewer kit); (2) pipeline stages `navmap → pois → viewer_bundle`, preset, quickstart
  and licence table (branch `r2/stages`); (3) full-length training of the showcase
  captures with the preset, scene + bundle from the same run; (4) deployment by the
  viewer's owner; (5) 3–5 minute demo video; (6) repository branch pushed and one master
  document with the links. Open with the team: which captures are shown; who deploys;
  merging `feat/r2-glass-mirrors` with the unified branch.

## 13-11-26 18:58:00 IST — Viewer kit: POIs, search and routes as a drop-in module for the web viewer

- **Status:** adopted on `r2/viewer-kit` (from `r2/integ`).
- **Decision:** deliver the navigation, POI and search features to the team's web viewer as a kit, not as edits
  to the viewer: `spacegen/viewer_kit/navkit.js` (+ `.d.ts`, no dependencies), optional `navkit-three.js`
  (takes the viewer's `THREE`), `scripts/export_viewer_bundle.py` (`nav_bundle.json` with grid, POIs, rooms,
  search index, transforms) and a README that names the file and function to change in the viewer.
- **Rationale and trade-offs:** others are working on the viewer; a copy-in module with types and a documented
  bundle can be adopted in an hour and tested here (Node, no npm). The planner and search are reused from
  `nav_demo.html`; making them equal to the Python versions on real grids needed three fixes (A* priority
  summed in the Python order, float32 clearance penalty, numpy-style `sqrt` and round-half-even in step
  text). Viewer space is not assumed: the kit takes `viewer_from_world` from the viewer's `meta.json`, since the
  viewer spins the plan about up using the splat. The viewer's scenes are not on this machine, so the chain
  is proven against the viewer's own builder code on `room_m_block_v4`, not against its assets.
- **Affected components:** new `spacegen/viewer_kit/`, `src/spacegen/viewer_export.py`, two scripts, one test
  file and its Node drivers, `spacegen/docs/ARCHITECTURE.md`. No change to `navmap`, `pois`, `nav_demo.html`.
- **Implementation steps:** module (search, pick, planner, frames, walk, collision) -> exporter -> tests against
  Python -> mapping check -> three.js helpers -> README -> demo page.
- **Completion criteria:** tests pass on the synthetic scene and the three real bundles; bundles for
  `new_home_r2`, `vyas_room_r2`, `room_m_block_v4` exported; README lists open questions. Not done: a run in the
  real viewer in a browser (open questions 1 to 8 in the README).

## 13-11-26 13:40:00 IST — spacegen Round 2: first A/B of the merged packages

- **Status:** recorded; defaults unchanged pending new_home and the surface model.
- **Arms** (10k steps, same held-out views, scoreboard with the corrected floor frame;
  tables in `outputs/spacegen/r2/ab1/<run>/scoreboard.md`). Repeat of the old default
  gives the noise: PSNR ±0.1 dB (vyas_room) to ±0.35 dB (m-block), flat rms ±0.0007,
  normals ±0.4°.

  | capture | arm | PSNR | depth err | flat rms | normals | holes |
  |---|---|---|---|---|---|---|
  | vyas_room | old default / repeat | 22.87 / 22.98 | 1.27% | 1.10 / 1.03% | 9.1° | 0.6% |
  | vyas_room | fused, own MVS | 23.09 | 1.13% | 1.14% | 10.4° | 0.6% |
  | vyas_room | fused, MVSAnywhere | 23.27 | 1.15% | 0.94% | 8.9° | 0.7% |
  | vyas_room | + world planes (round 1) | 23.22 | 1.16% | 0.95% | 9.2° | 0.7% |
  | vyas_room | + carving | 22.88 | 1.15% | 0.95% | 8.7° | 0.7% |
  | m-block | old default / repeat | 22.09 / 21.73 | 1.66% | 0.90 / 0.89% | 9.3 / 8.9° | 6.2% |
  | m-block | fused, own MVS | 22.12 | 1.53% | 0.88% | 9.7° | 6.2% |
  | m-block | fused, MVSAnywhere | 21.85 | 1.42% | 0.79% | 9.8° | 5.7% |
  | m-block | + world planes (round 2) | 21.96 | 1.42% | 0.82% | 7.5° | 5.7% |
  | m-block | + carving | 21.77 | 1.41% | 0.88% | 9.8° | 5.5% |

- **Reading:** fusion with MVSAnywhere lowers depth error by 10–14% and flat rms by
  9–12% at equal or better PSNR; gains are real but modest. The earlier arm with raw
  MVSAnywhere at full weight plus per-frame planes scored flatter per view (0.65% /
  5.9° on m-block, 0.80% / 6.5° on vyas_room): the fused prior's confidence weights and
  the lower plane coverage (53–63% of wall pixels vs 67–77%) regularise less. Flat rms
  and normals are per-view measures and do not see offsets between views; a world-level
  flatness check is needed before judging. Handed to the surface-model package (WP3b).
- **A/B 2 (13-11 18:05; `r2/ab2/`):** round-2 world planes on vyas_room: flat rms
  0.94% → 0.87%, normals 8.9° → 8.4°, PSNR 23.27 → 22.96. new_home (base → fused
  MVSAnywhere → + round-2 planes): PSNR 22.93 → 22.84 → 22.66; depth error 2.31% →
  2.12% → 2.24%; flat rms 1.01% → 0.97% → 0.88%; normals 9.5° → 7.7° → 7.4°. Raw
  MVSAnywhere at full weight (`mvsa_carve3`) had PSNR 23.32 but 25° normals: fusion
  removes its ripple at ~0.5 dB.
- **Probe study (WP3b, 3000 steps, m-block; `r2/wp3b/probe_table.md`):** the older arm
  is flatter because its per-frame planes cover 84% of wall pixels (world planes: 52%),
  not because of prior weights; the gain holds in world space (one plane per wall over
  all views: −20%). The three surface terms (flatten 0.1, depth–normal 0.05, depth
  spread 0.3) give world rms −13%, depth error −20%, PSNR −0.1 dB at 1.8–2.6× step
  time, and remove wood-grain ridges on the door. Next: surface terms at 10k steps
  (A/B 3), world planes with ≥ 80% coverage (WP3a round 3).
- **Mirrors:** the scoreboard reference for vyas_room was rebuilt from the hand labels
  and the new detector's planes (`r2/refs2/`): the share of mirror pixels showing a room
  behind the glass is 0–2.4% in every arm; "nearer" pixels are a wardrobe in front.
  The detector still splits the dressing mirror into three planes, one confirmed at a
  wrong orientation; carving costs ~0.4 dB on vyas_room. Carving stays off by default.

## 13-11-26 10:00:00 IST — spacegen WP3a round 2: one plane per wall face

- **Status:** implemented (same switch, `splat.planar_world`).
- **Decision:** walls clustered in (direction, offset) instead of by pairwise plane
  tests: Manhattan axes from anchored fits, offsets merged within their measurement
  noise, weak walls attach to strong overlapping ones, regularities gated against free
  fits; floor and up from the scene frame; extents from evidence occupancy.
- **Rationale:** round 1 left each wall as 2–4 planes a few degrees apart (seams inside
  walls, p90 cross-frame disagreement unchanged at ~6 %).

## 13-11-26 08:55:00 IST — WP6: points of interest, rooms and search (`pois*.py`)

- **Status:** adopted on `r2/pois`; steps 1–8 done, step 9 (open-vocabulary names) not started.
- **Decision:**
  - POIs come from what the pipeline already has: ADE20K segmenter labels (150 classes, local
    model) lifted with the fused depth and the camera poses, clustered per class on a voxel grid,
    kept when seen in several frames from different positions with a plausible size.
  - Each POI gets a *standing point* on the navigation grid (walkable, clear line to the object,
    camera positions that saw it first) and is exported only with a route when `navmap.route`
    finds one from the first camera position. No standing point means no route, not a guess.
  - Rooms are the walkable grid cut at doorway-like bottlenecks (watershed on clear width);
    names are proposed from contents and are low-confidence on purpose.
  - Venue names are manual (`pois_manual.json`), merged on every run; ids are class + centre on a
    0.5 m grid so edits stay attached.
  - Search is plain text (normalise, stem, typo tolerance, synonyms, "X in ROOM") with rules short
    enough to port: `nav_demo.html` repeats the search and the A* planner in JavaScript and a test
    compares both with Python's under Node.
- **Rationale and trade-offs:** no new model, no download, no cloud. `min_frames` 8 (not 3): with 3,
  one POI in three was wrong on the hostel capture. Objects the segmenter misses (or calls by
  another name) are missed; size words only when measured. Standing points need walkable cells
  near the object, so captures with a thin walkable strip give few reachable POIs.
- **Affected components:** new `pois.py`, `pois_rooms.py`, `pois_search.py`, `pois_export.py`,
  `templates/nav_demo.html`, `scripts/pois.py`, `config.PoiConfig`, `tests/test_pois.py`. No other
  module changed.
- **Completion criteria:** tests in `tests/test_pois.py` pass; `scripts/pois.py` on new_home,
  vyas_room and room_m_block runs with the checks recorded in the report.
## 13-11-26 08:45:52 IST — WP3b: a surface model for 3DGS training (`splat/surface.py`)

- **Status:** adopted on `r2/surface` as switches, all off by default; the recommended
  combination waits for the 10k-step A/B on three captures.
- **Decision:** stay on the 3DGS rasteriser and add 2DGS/PGSR-style terms, each behind
  its own switch: flat Gaussians (`flatten_weight`: mean shortest/middle axis, only the
  shortest axis gets a gradient), one extra rasterisation per step with per-Gaussian
  features (disc normal = shortest axis flipped to the camera, and z²) blended with the
  colour weights (`render_surface`), depth–normal consistency on every covered pixel
  (`depth_normal_weight`), depth spread std(z)/z along the ray (`depth_spread_weight`),
  and the normal prior compared with the rendered disc normals (`normal_prior_target`
  = gaussian | both | depth). Starts are shares of the run with a linear ramp. Smaller
  audit items as switches: `constant_trusted_prior` (#6), `textureless_relative` (#3,
  training's normal weight only; the fusion's own texture gate is unchanged),
  `scale_regularization_unit=camera_height` (#9), and `bilateral_gsplat` (#4).
- **Rationale:** the 12-11 splat audit (#2): depth is the mean of Gaussian centre depths,
  nothing makes Gaussians flat, and the normal prior acts only through finite differences
  of that depth, so it never turns Gaussians. `rasterization_2dgs` was not adopted: the
  reflection layer (`splat/reflect.py`), the CPU rasteriser (`splat/raster.py`), carving,
  the support/viewer code and the PLY readers all assume 3D Gaussians and gsplat's 3DGS
  `info`; the MCMC strategy would need its own 2DGS checks. The extra pass reuses all of
  them and also runs on the CPU.
- **Probe findings (13-11, 3000 steps on room_m_block_v4, `outputs/spacegen/r2/wp3b/`):**
  the variance form of the depth spread ran away (PSNR 22.0 → 12.7 dB), so the term is
  now the relative standard deviation. Disc normals supervised by the prior without
  flattening and consistency make walls bumpier (normal noise 11.7° → 26.2°, "both"
  14.7°). Depth–normal consistency alone leaves per-view flatness unchanged but lowers
  the world-space RMS of walls (one plane fitted over all held-out views) by 9% and the
  offsets between views by 27%. The older, flatter arm (`mvsa_planar`) owes its walls
  to per-frame planes fitted to MVSAnywhere depth: they cover 84% of wall, floor and
  ceiling pixels against 52% for world planes, and give 20% lower world-space RMS with
  the fused prior too; the fused prior's own weights there (depth 0.94, normal 0.80)
  are not lower than the old prior's.
  The old arm's door is ridged with wood grain in its normal map (door pixels are not in
  the flatness regions); with flattening, consistency and depth spread the door and
  walls are smooth and disc normals agree with depth normals. Flattening + consistency
  0.05 + spread 0.3 lowers the SfM depth error 20%, the cross-view p90 from 0.5% to
  0.3% and world-space wall RMS 13%, with held-out PSNR within noise; holes in stepped
  views rise from 6.3% to 6.8%. Together with per-frame planes on MVSAnywhere depth:
  world RMS −22%, per-view flatness 0.0081, normal noise 10.4° (old arm 8.5°), PSNR
  −0.5 dB. The extra pass costs ×1.8–2.6 per render step (480–1920 px). gsplat's
  `rasterization_2dgs` on the same model: ×7–9 per step.
- **Recommendation for the 10k A/B:** `flatten_weight=0.1`, `depth_normal_weight=0.05`,
  `depth_spread_weight=0.3`, `normal_prior_target=depth`; per-frame planes need the
  plane fit to use the same stereo as the fusion (a `planar.py` change, not made here).
- **Affected components:** `splat/surface.py` (new), `splat/train.py`, `config.py`.
- **Completion criteria:** GPU tests on synthetic walls (`tests/test_surface.py`);
  3000-step probes on room_m_block_v4 scored with `scripts/scoreboard.py`
  (`outputs/spacegen/r2/wp3b/`); then the user's 10k A/B.
## 12-11-26 19:00:00 IST — spacegen WP1: floor = lowest real surface; scale with evidence

- **Status:** adopted on branch `r2/floor-scale`; A/B (retrain on the new frame) pending.
- **Decision:** `spacegen.floor` replaces "the horizontal plane with most SfM points".
  Sequential RANSAC finds horizontal layers below the cameras (tolerances in camera
  heights, re-estimated until the camera height settles). A layer counts as a surface
  only if it is ≥ 2× denser than parallel slabs 3–4 inlier widths away. Reflections are
  rejected by three cues: mirror image of real points across a higher surface (vs a
  shifted control), ≥ 80% of its plan cells under a higher surface (seen "through" an
  opaque floor), or tracks < half the capture median below another surface. The floor
  is the lowest surface; a higher one wins only when more cameras stand directly over
  it *and* those cameras are raised above the lower one by ≥ half the gap (a floor
  level; over a bed people do not raise the phone), or when it has ≥ 2× the lower one's
  area and more cameras over it (furniture is smaller than its floor; coorg's mat
  corridor, sunk 0.38 camera heights by the solve, otherwise won). Dense depth (MVSAnywhere, else own
  MVS + fitted mono) is optional extra evidence. `scene_frame.json` v2 adds
  `floor_confidence`, `floor_evidence`, `scale`. `spacegen.scale`: metres per unit from
  the camera-height prior (1.5 ± 0.15 m) and pluggable `ScaleVote`s; DAV2-Metric is
  reported but not used.
- **Rationale and trade-offs:** physical cues (nothing is seen below a floor; people hold
  the phone at their height above what they stand on) do not depend on texture.
  Evidence on 12-11: vyas_room camera height 1.720 → 2.795 (×1.62, up 2.2°), m-block
  8.060 → 13.368 (×1.66, up 3.3°), new_home unchanged (×1.002, 0.02°); overlays in
  `outputs/spacegen/r2/wp1/`. Risk: a lower level visible only through an opening with
  no camera over it would be taken as the floor.
- **Affected components:** `floor.py`, `scale.py`, `scene_frame.py`,
  `scripts/mvsanywhere_export.py`; every length in camera heights downstream grows ×1.6
  on vyas_room and m-block (thresholds to re-check listed in the WP1 report).
- **Completion criteria:** floor on the real floor in all captures (overlays), up within
  0.5° of the hand refit; tests for bed, glossy floor, sparse floor, two levels, pitched
  phone; A/B on the same cameras and held-out views before merging.

## 12-11-26 18:37:32 IST — WP2: one fused depth prior per image (`depth_fusion.py`)

- **Status:** adopted on `r2/depth-fusion`; default on (`splat.depth_fusion=true`,
  `splat.stereo_source="auto"`), old prior one switch away (`splat.depth_fusion=false`).
  Merge only after the training A/B.
- **Decision:**
  - `depth.align_depth_maps` adds a tilted fit (`a·mono + b + c·u + d·v`, robust as
    before) with held-out errors, and rejects fits that put > 0.5% of pixels at
    inverse depth ≤ 0. `alignment.json` keeps `a`, `b` unchanged (old files load and are
    upgraded in place by the splat stage, nothing else changes).
  - `depth_fusion.fused_prior` is the one entry point for depth targets: guide = SfM
    fit; stereo (MVSAnywhere `depth/mvsa` or own MVS) dropped at depth edges; guided
    filter with Gaussian windows (σ 15 grid px, regularization 1e-3) fits the guide to
    stereo; raw stereo only on textured pixels; metric near depth as a weak target
    (feathered, no swap); confidence for the loss weights; normals from the smooth map.
  - Training (`Priors`, `prior_weights`) and seeds (`splat/init.py`) consume it; the
    normal prior stays on over stereo pixels.
- **Rationale:** the 12-11 depth audit (findings 2–5). Box windows and fitting the
  guide to stereo were tried and lost: box windows left 1.7–1.9° blank-wall normal
  spread, a stereo-fitted guide raised own-MVS blank-wall disagreement from 1.4% to
  2.3% (vyas, 50 images).
- **CPU validation** (held-out SfM split 50/50, every 8th image; evidence and scripts
  in `outputs/spacegen/r2/wp2/`): seams in the normal-prior weight 5–10% → 0, >20°
  normal spikes 8–12% → 3–5.5%, held-out median error lower in every arm except
  MVSAnywhere on new_home (1.10% → 1.18%). Own MVS also drops stereo more than 10%
  from the rescaled guide (domes on new_home blank walls otherwise).
- **Known weakness:** with own MVS, blank-wall disagreement between frames at p90 is
  worse than the old prior on m-block (12.1% vs 7.1%) and new_home (11.8% vs 10.3%);
  a few frames whose tilted fit extrapolates over blank areas dominate it.
  MVSAnywhere's blank-wall normal spread on vyas is 1.66° against the old 1.55°.
  To be weighed in the A/B.
- **Affected components:** `depth.py`, `depth_fusion.py`, `mvs.py` (gap seeds),
  `splat/train.py` (prior loading and weights only), `splat/init.py`, `splat_stage.py`,
  `config.py`.
## 12-11-26 13:30:00 IST — spacegen WP3a: world-space wall, floor and ceiling planes

- **Status:** implemented behind `splat.planar_world` (default true, used only with
  `splat.planar_prior=true`); A/B pending.
- **Decision:** replace the per-frame RANSAC planes with one plane per physical surface
  in world space (`spacegen.planar`): per-frame hypotheses → up by voting among floor
  and ceiling hypotheses → hypotheses facing against their label dropped → clustering
  (same side, 8°, 2 % trusted / 5 % mono offset, touching extents) → robust refit
  (stereo + SfM first) → gated regularities (level, one level, vertical, Manhattan) →
  rendered per frame where the pixel's own depth agrees; float32 targets; `planes.json`
  for navigation and openings.
- **Rationale:** per-frame planes of one wall disagree by ~2 % of depth (audit_splat §1)
  and float16 storage adds 2.6° normal noise (§5).
- **Affected components:** `planar.py`, `config.py` (`planar_world`,
  `planar_keep_stereo`), `splat_stage.py`; `splat/train.py` unchanged.

## 12-11-26 12:14:48 IST — spacegen WP4: openings decided from geometry (mirror / glass / doorway / unknown)

- **Status:** adopted (branch `r2/openings`); steps 1 and 2 done; step 3 (openings from SfM rays on wall planes, B2 of the audit) not started.
- **Decision:** the segmenter only proposes openings; `reflectors.decide` labels each one
  `mirror`, `glass`, `doorway` or `unknown` from the capture's own geometry, may abstain,
  and only a confirmed mirror is opaque. Step 1 (removes every wrong opaque decision seen):
  - mirror check (`mirror_symmetry`): the control moves the reflection ±0.25 camera heights
    along the plane normal (keeps floor, ceiling and side walls, as a doorway does);
    score (raw − control) / (1 − control); only points ≥ 0.3 camera heights behind the
    plane; the front cloud is SfM points, never depth seeds (the window matched its own
    surface at 0.48);
  - doorway veto first: consecutive cameras crossing the plane inside the opening, or
    ≥ 5 and ≥ 10% of the SfM points behind it also observed from the far side;
  - glass only with no mirror image *and* a sill (lower edge < 0.8 camera heights below
    the median camera), otherwise `unknown`;
  - Fresnel f0 0.8 only for confirmed mirrors (`carve.start_mirror_f0`); the viewer bake
    applies f0 once and makes the surface's stack of overlapping Gaussians let
    strength · f0 through (one Gaussian at α(1 − s·f0) left ~0.3 instead of 0.5 at f0 0.5);
  - deterministic majority label; the 4-plane cap moves to `layer_planes` (after the
    decision; every confirmed mirror kept; doorways never in the reflection layer, but in
    `reflectors.json` for navigation). `VERSION` 4; `read_reflectors` reads older files.
- **Step 2 (done):** ring planes from one depth source, facing the camera, no region
  touching the image border; merge per wall, split where ≥ 0.2 camera heights of wall lie
  between regions; every training frame segmented; C1 searches the plane (yaw ±12°,
  offset ±0.3) and a mirror needs ≥ 0.25 at the match distance and at twice it, ≥ 200
  points behind, and the segmenter's `mirror` label or ≥ 0.15 at its fitted plane (the
  search alone found floor-to-ceiling glass doors at 0.57–0.73). Not used: C3 (the
  segmenter labels the photographer seen in a mirror as `mirror`).
- **Results (12-11, `outputs/spacegen/r2/wp4/`, hand labels `labels_<run>.json`,
  `detection_table.txt`):** zero wrong opaque planes on vyas_room, new_home, m-block and
  coorg, with own MVS and MVSAnywhere depth, at the estimated and the corrected camera
  height (the old check made ≥ 5: vyas window, m-block transom and window, new_home
  smoked-glass cabinet). Mirrors confirmed: own MVS 4 of 5 hand-labelled (vyas 2/2,
  m-block 1/1, new_home 1/2); MVSAnywhere 0 of 5 at the estimated height, 1 (vyas
  dressing mirror) at the corrected one: its depth through mirrors gives few points
  behind. One doorway (new_home archways, walk-through) found; the archways are mostly not
  proposed by the segmenter. The bed-top floor changes vyas decisions (corrected height:
  a fragment of the wardrobe mirror becomes `glass`, the MVSAnywhere dressing mirror is
  confirmed).
- **Rationale:** an opaque plane drops seeds and carves Gaussians behind it; a wrong one
  deletes real rooms (new_home −1.4 dB). Abstaining costs only a missed mirror.
- **Affected components:** `reflectors.py`, `splat_stage.py` (SfM count, `layer_planes`),
  `splat/carve.py`, the reflection hook in `splat/train.py`, tests.
- **Completion criteria:** synthetic regression tests per observed failure; on the hand
  labels of vyas_room, new_home, m-block (and coorg), zero wrong opaque planes with both
  depth sources.
## 12-11-26 07:15:00 IST — spacegen Round 2: geometry-first architecture

- **Status:** adopted; built in work packages on branches off `feat/r2-glass-mirrors`,
  merged only after an A/B on the same cameras and held-out views.
- **What Round 2 asks (problem statement p.3–4):** a live web app where judges click
  POIs, run spatial searches and follow walkable floor paths that avoid obstacles; a
  3–5 minute video; the repository branch. Criteria: spatial indexing and POI tagging,
  pathfinding accuracy, search UI and transition, code cleanliness. Finals add
  reconstruction quality (20%). Metric scale is our own reading, not a stated rule.
- **Findings (12-11 audits; evidence in `outputs/spacegen/r2/audits/`):**
  1. *Floor:* `scene_frame` keeps the horizontal plane with most SfM points. In
     vyas_room and m-block that is the bed top: camera height ×1.6 too small, up tilted
     2–3°. Every threshold in camera heights and the MVSAnywhere scale inherit it.
  2. *Depth:* a stereo value is trusted at full weight wherever present, so dense
     MVSAnywhere switches the normal prior off and its 6–7° normal noise ripples blank
     walls (mono: 1.6°). One scale + shift per image is too rigid (a tilt term cuts
     held-out error from ~3% to ~2%); fits that go negative pass; 7% of the
     normal-prior weight lies on mono/stereo seams and is ~48° wrong there; own MVS
     fattens foreground edges.
  3. *Mirrors and glass:* the mirror check's diagonal control lets an open doorway
     score 0.49; points just behind a window match the window itself (0.48); ring
     plane fits mix depth sources and flip with the RANSAC seed; real mirrors are
     missed because the plane is fixed; `_merge` chains a mirror with archways and
     keeps only 4 planes; the viewer bake applies f0 twice.
  4. *No navigation geometry:* nothing turns the reconstruction into a floor map,
     obstacles, doorways or POIs.
- **Decision — pipeline after this change:**
  `ingest → sfm → depth (mono + stereo → fused prior with confidence) → structure
  (floor, scale, wall planes, openings: mirror / glass / doorway) → reslice → splat
  (geometry-first losses; only confirmed mirrors carved) → navmap (occupancy grid,
  doorways, rooms) → pois (objects and rooms with standing points) → viewer export`.
  - **WP1 floor and scale** (`scene_frame.py`): the lowest well-supported horizontal
    plane, tolerances in camera heights; a metric-scale estimate with its evidence
    (camera height prior, door height, metric-depth vote) and an error bar.
  - **WP2 depth fusion** (`depth.py`, `mvs.py`, new `depth_fusion.py`, the depth use in
    `splat/train.py`): tilt-term fit with rejection of bad fits; mono fitted to stereo
    in a sliding window (stereo accuracy, mono smoothness); texture-gated trust;
    normals from one seam-free map; no stereo pixels at depth edges. MVSAnywhere
    becomes a normal stereo source of the depth stage, not a twin run.
  - **WP3 training geometry** (`splat/train.py`, `planar.py`): from the training audit
    (flat Gaussians, depth-normal consistency, plane masks, block seams).
  - **WP3 training geometry** (training audit, 12-11): (a) `planar.py`: one plane per
    wall / floor / ceiling in world space, rendered into each frame (per-frame planes
    disagree by 2–3% between frames; own stereo by 0.5%), stereo kept where it agrees,
    float32 targets; (b) `splat/train.py`, `splat/model.py`: a surface model — flat
    Gaussians, normals from their orientation, depth–normal consistency, a distortion
    term (gsplat's 2DGS rasteriser or the PGSR terms on 3DGS); (c) bilateral grid: its
    smoothness term is 10³–10⁴× weaker than gsplat's and has no warm-up (cause of the
    2–4 dB loss); (d) texture weight by relative contrast (wood-grain ridges on doors);
    (e) captures up to ~1000 frames as one model, seed repeats.
  - **WP4 openings** (`reflectors.py`, `splat/carve.py`, `splat/reflect.py`): fair
    control (shift along the normal), only points well behind the plane, doorway veto
    (cameras walk through, or the far side sees the same points), plane search for
    mirror symmetry, single-source ring fits, deterministic merge, bake fix. The rules
    may abstain; only confident mirrors are opaque.
  - **WP5 navigation map** (new `navmap.py`): a 5 cm occupancy grid in the scene frame
    from fused depth by ray casting (free / occupied / unknown), obstacles between 0.1
    and 1.8 m above the floor, the filmed camera trail always free, confirmed mirrors
    and glass solid, doorways open; routes by A* with clearance.
  - **WP6 POIs and search** (new `pois.py`): objects and room names lifted from frames
    to 3D, each with a reachable standing point; a manual editor as fallback.
  - **WP0 scoreboard** (`scripts/scoreboard.py`): one command, one JSON per run and
    arm, scored against fixed per-capture references (hand-checked mirrors, windows,
    doorways, floor), so arms are comparable.
- **Rationale and trade-offs:** navigation is built on the floor, walls and openings, so
  those must come from multi-view evidence, with the splat kept for appearance. The
  occupancy grid is built from fused depth, not from the splat, so a weak splat cannot
  break routing; routing along the filmed trail is the fallback. MVSAnywhere is
  non-commercial; the own MVS stays as the open-licence path.
- **Completion criteria (against the 12-11 baseline scoreboard):** floor on the real
  floor in all captures (overlay inspected), up within 0.5°; wall bumpiness ≤ 0.25% (from
  0.48–0.65%); blank-wall normal noise ≤ 2°; depth error at SfM points ≤ 1.2% median
  (from 1.3–1.7%); holes in stepped views ≤ 3% on m-block (from 6.3%); held-out PSNR
  not below baseline by more than 0.1 dB on any capture; no wrong opaque plane on the
  hand-labelled captures and confirmed mirrors ≥ 70% at the glass with ≤ 2% behind;
  camera trail 100% free in the grid, 1000 random routes valid, grids from odd and even
  frames agree (IoU ≥ 0.8); scale within 10% of a known dimension.

## 11-11-26 16:55:00 IST — spacegen: mirrors and glass as real surfaces (any video)

- **Status:** adopted for testing (branch `feat/r2-glass-mirrors`, a worktree kept apart
  from the branch-unification work); defaults switch only after the A/B tests below.
- **Finding (11-11 reflector sheets, all homes):** renders with and without the
  reflection layer look the same. Every mirror is a second copy of the room *behind*
  the glass (rendered depth runs far past the wall), so the mirror is a hole in the wall
  for meshing and navigation. The ADE20K segmenter mislabels reflectors (a dressing
  mirror in new_home as "windowpane"; a vyas_room window learned f0 0.90). The seed
  filter only removes SfM points; densification regrows the virtual room, and the layer
  (logit −2, f0 0.1) never takes the image over.
- **Decision:**
  1. *Mirror check* (`reflectors.mirror_match`): depth seen through a candidate region,
     reflected across its plane, must land on real surfaces in front of it (share of
     reflected points within 0.05 camera heights of a front point). Above
     `MIRROR_MATCH` the plane is a mirror (opaque) whatever the segmenter said. Works for
     any video: it uses only the capture's own geometry.
  2. *Carving* (`splat.carve_reflections`): during training, Gaussians that training
     cameras see through an opaque reflector (mirror, or the floor when
     `floor_reflector` is on) are handed to MCMC relocation every `refine_every` steps,
     and removed at the end. Gaussians that a camera on the plane's far side sees (a
     real room behind the wall) are kept.
  3. *Mirror surface*: flat Gaussians seeded on each mirror's rectangle, reflection
     logit +2, mirror f0 starting at 0.8, so the reflection layer explains the image.
  4. *Viewer export* (`scene_viewer.ply`): standard viewers ignore the layer, so the
     reflection is baked back as mirrored copies of the front Gaussians, marked in a
     `virtual` field so geometry consumers can drop them; `scene.ply` stays the
     physically correct model.
  5. LPIPS network follows the input's device (the GPU test failed after a CPU test).
- **Rationale and trade-offs:** a hole in every mirror breaks Round 2 navigation and any
  mesh. Physically, a reflection rendered from mirrored real geometry moves correctly
  for any viewpoint. Risk: content only seen in the mirror (the person filming) cannot
  be explained by the front geometry, so mirror PSNR may drop.
- **Completion criteria:** on vyas_room and new_home (mirrors), coorg (windows only) and
  room_m_block (none), 10k-step A/B against the current default: held-out PSNR within
  0.3 dB overall; mirror pixels render at the mirror's depth (share within 5% of the
  plane); stepped views show the reflection moving; mirror check matches the hand labels.
  Also A/B the existing off-by-default options: floor reflector + carving, bilateral
  grid, free-space check (transients).
- **Results so far (11-11 21:50, vyas_room_r2, 10k steps, same cameras and held-out
  views; run-to-run noise ≈ ±0.1 dB mean, ±2 dB on single frames):**

  | arm | held-out PSNR | mirror pixels at the mirror / behind it |
  |---|---|---|
  | current default | 22.87 | 33% / 56% |
  | carving, first version | 22.95 | 46% / 44% |
  | carving, fixed protection (`0fbe5ce`) | 22.82 | wardrobe 68% / 0%, dressing 80% / 0% |
  | MVSAnywhere depth + fixed carving | **23.16** | dressing 76% / 0%, wardrobe 33% / 1% |
  | carving + floor reflector | 22.52 | floor turns to smear: keep off |

  - First version: a door mirror whose plane cuts the room put 135 of 344 cameras
    "behind" it; their frusta protected the room seen through every mirror. Fixed: far
    cameras count per plane and only where their rendered depth shows the Gaussian.
  - The mirror check's one label flip (a vyas_room "windowpane" → mirror, 0.48) is
    wrong: frames 00221–00242 show a window. Its plane, fitted from monocular depth,
    is 57° off the wall, so carving behind it removes real room content. With
    MVSAnywhere depth the same frames join the window's plane (match −0.01). SfM
    support around the plane separates the two only weakly (3% vs 7–10%); not used.
  - Direction: MVSAnywhere depth + fixed carving as the default once new_home confirms.
  - Other switches (held-out PSNR vs current default; vyas_room / m-block): bilateral grid
    −3.9 / −2.3 dB (renders wash out and blur; even colour-corrected PSNR falls ~7 dB):
    keep off. Free-space check (transients) −0.04 dB / not run: neutral. Plane prior
    +0.11 / −0.16 dB: neutral for images; judged on geometry (queue 3).
  - Geometry (12-11; depth error at SfM points / wall bumpiness / holes in stepped
    views): MVSAnywhere + plane prior is best on both rooms. m-block: 1.66% / 0.48% /
    6.3% → 1.49% / 0.30% / 4.3%, PSNR +0.03 dB; vyas_room: bumpiness 0.65% → 0.42%,
    PSNR +0.22 dB (with carving v1). MVSAnywhere alone ripples blank walls (normal
    maps); the plane prior removes it. Wooden doors still show grain-like ridges.
  - new_home (12-11): the seed filter crashed on SfM points without views (fixed,
    `2afa93b`). Carving −0.40 dB; MVSAnywhere + carving −1.44 dB with smeared rooms:
    a segmenter "mirror" with an ambiguous match (0.13) merged a corridor mirror with
    two open archways, and as an opaque plane it dropped 21k seed points and carved the
    next room. Fixed (`52fd25f`): only a confirmed mirror (match ≥ 0.25) is opaque.
  - Reflector detection is the weak link: 3–5 sampled frames per mirror, plane fits
    that change with the depth source, archways and windows mixed with mirrors.
    Carving stays opt-in until detection is reliable.

## 11-11-26 16:49:26 IST — Preserve splatting experiment records and configuration

- **Status:** Adopted at the user's request.
- **Decision:** Commit the historical documentation, the three capture/training configurations and `pyproject.toml` changes. Leave the follow-up implementation, tests and `uv.lock` changes uncommitted.
- **Rationale:** Preserve the experiment settings, outcomes and lessons without incorporating the experimental adapters, navigation correction or checkpoint-continuation implementation into repository history.
- **Handoff:** `STATE.md` explicitly records that the supporting follow-up code is absent from the committed repository. Commands and verification reports in these documents describe the historical local worktree, not the capabilities of this revision.

## 11-11-26 16:49:26 IST — Reject premature geometric-fidelity follow-up

- **Status:** Rejected at the user's request; supersedes the two local geometry/fusion plans below.
- **Decision:** Retain only this plan record of the fixed-reference visibility, bounded local geometry and TSDF follow-up. Its supporting implementation and tests are not included in the committed repository; the local worktree changes remain uncommitted. This archival commit does not include the follow-up changes in `REFINEMENT.md`.
- **Rejection rationale:** This was a flawed concept for Round 1: the pipeline was rushed into enforcing geometric fidelity when that was not required for the Round 1 submission. It introduced premature geometry correction and fusion work instead of serving the submission's actual scope. This is a rejection of the approach for that scope, not merely a request for more optimization.
- **Recorded outcome:** The initial local-geometry run was invalidated by a double-applied reference correction. Corrected pose-only and joint results were subsequently rejected by the user; localized appearance or consistency metrics did not justify adopting the approach. Scale-only was not user-rated, and TSDF visual acceptance was pending in the historical record.
- **Preservation boundary:** Earlier committed multi-view refinement code remains in history. The additional local-controls optimizer changes, visibility/geometry runner, fusion implementation and follow-up tests described by these plans are absent from this committed revision.

## 04-11-26 05:39:03 IST — spacegen: no close-ups in look-arounds or at the ends of the walk

- **Status:** adopted (CPU-checked).
- **Finding (CPU tour of coorg):** with five candidates per area, coorg's area 2 now got a
  look-around. It was camera 980, the video's last seconds, tilted 32° down at a
  wooden shelf 0.36 camera heights away. The views were measured, so the shares
  passed, but they show nothing of the room. The walkthrough ends at the same shelf
  (tilt −35°, so the 45° trim does not apply). m-block's walk starts beside a hanging
  cloth. Middle view distance of the candidates' passing views (160 × 90, camera
  heights):
  - look-arounds that were good: vyas_room 1.54–1.83, m-block 1.97, coorg area 1 1.34;
  - coorg area 2's candidates: 0.36 (980, chosen), 0.61, 0.68 and 0.82.
- **Decision:** `TourConfig.min_view_depth` = 0.75 camera heights. A look-around view
  also fails its check when the median rendered depth of its pixels is nearer (coorg's
  area 2 is then skipped, as it was before). The walkthrough starts at the first and
  ends at the last time whose view (160 × 90, every 0.25 s) is at least that deep and at
  most 25% unmeasured (`walk_end_max_unmeasured`). Coorg's last views looked deep again,
  into a shelf niche at 1.5 camera heights, but were 35–38% unmeasured and smeared. The
  search covers at most the first and last quarter of the walk, so a narrow stretch
  in the middle stays. `tour.json` records the walk's `start_seconds` and `end_seconds`.
  The walks lose 3.3 s at coorg's end, 0.75 s at m-block's start (a hanging cloth beside
  the lens), and at most 0.25 s elsewhere.
- **Rationale and trade-offs:** a look-around or a last shot that fills the frame with a
  wall says nothing about the space, and close surfaces are where off-path views
  smear. 0.75 camera heights (about 1.1 m) is half the nearest good look-around. A
  small bathroom may lose its look-around. The cost is a few dozen low-resolution renders.
- **Affected components:** `spacegen.tour` (`_checked_arc`, `walk_span`, `render_tour`),
  `TourConfig`, tests.
- **Completion criteria:** CPU test (a walk ending 0.3 from a wall is trimmed before it);
  coorg and m-block tours re-rendered on the CPU and checked by eye.

## 04-11-26 04:59:55 IST — spacegen: walks leave out a start or end that looks at the floor

- **Status:** adopted (CPU preview of m-block).
- **Finding:** the m-block CPU tour's walkthrough ended in a smear. The video ends with
  the phone held over a bed looking down at a bag, tilting from −31° to −62° over the
  last 30 frames. The walk keeps the heading and only 40% of the tilt, so it looked
  across the bed from above it, at what was only filmed from straight above. The
  support check missed it (unmeasured 5–9% there).
- **Decision:** `tour.WalkPath` (walkthrough and demo clips) starts at the first and ends
  at the last capture camera that looks no steeper than 45° down (`STEEP_END_DEG`).
  Steep stretches in the middle stay, as before (heading kept, tilt at most 35° down).
- **Rationale and trade-offs:** phone videos often start or end pointing at the floor,
  and the end is the tour's last impression. Only the ends can be cut without a jump.
  On m-block this removes the last 2.9 s of a 14.6 s walk; on vyas_room, new_home and
  coorg nothing.
- **Affected components:** `spacegen.tour.WalkPath`, tests.
- **Completion criteria:** CPU test; m-block's walkthrough end re-rendered on the CPU.

## 04-11-26 04:52:49 IST — spacegen: the overview keeps what lies under a glossy floor

- **Status:** adopted (CPU renders of three runs).
- **Finding:** in the CPU tour preview of vyas_room, the overview showed a ring of
  furniture and no floor. The floor Gaussians are there (297k within 0.1 camera heights,
  small), but with the floor reflector off, the glossy tiles are learned as a
  half-transparent surface over a mirrored room. 90k opaque Gaussians lie down to 0.6
  camera heights below the floor, and the mirrored ceiling lies further down. The
  cutaway dropped everything below −0.3, so from above the floor was a hole: 80% of the
  frame with alpha < 0.5, against 71% keeping all. m-block's wooden floor is the same:
  dark holes between the furniture, 66% against 58%. new_home's marble floor is opaque,
  with 458 Gaussians below; nothing changes there.
- **Decision:** `tour.cutaway` keeps Gaussians below the floor. Still dropped: those above
  1.15 camera heights, those farther than 1.6 from the path, and those larger than 0.5.
  From above, the floor then shows what the half-transparent tiles let through, mostly the
  mirrored ceiling: pale on vyas_room, the wood on m-block. The demo's build-up uses the
  same cutaway.
- **Rationale and trade-offs:** a floor that reads as a floor matters more in a dollhouse
  view than whether its colour comes from the surface or from what shows through it. An
  opaque floor would need the floor reflector, which cost 1.2 dB held-out on vyas-room
  (31 Oct). A capture with a real lower level now keeps it in the overview too.
- **Affected components:** `spacegen.tour.cutaway`, its docstring, tests.
- **Completion criteria:** CPU test of the cut; CPU overview renders of vyas_room,
  m-block and new_home checked by eye (done).
- **Alternative tested (04-11 06:25):** drop what lies under the floor and make the
  floor's own Gaussians (|z| < 0.05 camera heights) opaque in the dollhouse views. From
  the demo build-up's 70° the floor stayed as dark as with the old cut on both vyas_room
  and m-block: the surface Gaussians alone do not cover it. Keeping what is under it
  shows a pale floor on vyas_room (its tiles are beige) and the wood on m-block.

## 04-11-26 04:47:45 IST — spacegen: held-out PSNR with the neighbours' exposure (`psnr_nb`)

- **Status:** adopted.
- **Decision:** `splat.train.evaluate` adds `psnr_nb` for held-out views: PSNR after the
  colour map that `spacegen.exposure.CaptureExposure` blends from the training cameras
  near the view (radius 0.15 camera heights, cone 10°, as the tour renders). Camera
  heights come from `scene_frame.estimate_frame` on the training cameras and points.
  If that fails, the metric is left out. `psnr` (identity map) and `psnr_cc` (affine
  fit to the view itself) stay as they are, so earlier runs remain comparable on them.
  `scripts/experiment.py compare` prints the metrics both runs have.
- **Rationale and trade-offs:** `psnr` scores renders at the video's average exposure,
  which tours no longer show. `psnr_cc` fits each held-out image itself, an upper bound
  no render can reach. `psnr_nb` uses only training cameras, so it is a fair held-out
  score of what the videos show: on the CPU check, vyas_room 26.15 against `psnr` 22.06.
  An A/B change that only shifts exposure handling can still move it, so compare
  geometry changes on all three.
- **Affected components:** `splat.train` (`evaluate`, `train_splat`), `scripts/experiment.py`,
  ARCHITECTURE.
- **Completion criteria:** CPU test of the metric on a scene with a darkened training
  view; the GPU runs report it.

## 04-11-26 03:22:34 IST — spacegen: tours and demos render with the capture's own exposure near each view

- **Status:** adopted (render-only; CPU-checked on held-out views and by eye).
- **Finding (CPU renders):** the white haze around vyas_room's window in the area-2
  look-around is exposure, not geometry. Training absorbs the phone's auto-exposure and
  white balance in one colour map per training image (`splat.train.Corrections`, zero
  mean over the images). The splat's own colours therefore sit at the video's average
  exposure. The phone exposed down whenever the window was in view, so a render at the
  average exposure is far brighter there, and the window and the curtain next to it pass
  white. Training view 00219 with its own colour map scores 27.45 dB against the frame,
  grille visible; without it, as tours and held-out scores render it, 12.43 dB. The
  reflection layer adds at most 0.006 there.
- **Decision:** `spacegen.exposure.CaptureExposure` blends the colour maps of the
  training cameras near a view:
  - weights exp(−½ (distance / `exposure_radius`)²) · exp(−½ (angle / `exposure_cone_deg`)²),
    over camera position (camera heights) and viewing direction;
  - a weight of 0.05 on the identity map, so a view far from every capture camera
    (the overview, the build-up) keeps the average exposure;
  - in a video, the blended map follows an exponential moving average with a 0.25 s time
    constant, like a camera's auto-exposure, and restarts with each section.

  The tour (look-arounds, walkthrough) and the demo's highlight reel apply it before
  clipping. It is on by default (`tour.capture_exposure`, `demo.capture_exposure`;
  radius 0.15, cone 10°) and reads the maps from `splat/checkpoint.pt`. It falls back to
  the average exposure without them. Training and the held-out scores are unchanged.
- **Rationale and trade-offs:** held-out views are the test: their own maps never enter.
  Their neighbours' blend against identity, at 160 px wide:

  | Run | Radius, cone | Identity | Blended | Views > 0.5 dB worse |
  | --- | --- | --- | --- | --- |
  | vyas_room_v4 | 1.0, 45° | 22.06 | 23.69 | 12 of 49 |
  | vyas_room_v4 | 0.5, 30° | 22.06 | 24.36 | 9 of 49 (mirror frames 00312, 00320, −3 to −4 dB) |
  | vyas_room_v4 | 0.25, 15° | 22.06 | 25.54 | 5 of 49 |
  | vyas_room_v4 | 0.15, 10° | 22.06 | 26.15 | 4 of 49 (worst 00192, −3.1) |
  | room_m_block_v4 | 0.15, 10° | 20.71 | 26.75 | 1 of 26 (−1.3) |
  | new_home_v2 | 0.15, 10° | 22.33 | 24.85 | 8 of 124 (worst 00040, −1.7) |

  At 0.15, 10° the blown-window frames recover: 00208 goes from 12.1 to 28.2 dB, 00216 from
  12.4 to 28.5. A tight kernel follows the phone's exposure, which changes quickly as
  it turns. Tour poses lie on or near the capture path, so there are enough neighbours.
  The cost is that the video's brightness now varies with the view direction, as in
  the capture, instead of staying constant. The trade: a constant exposure blows out
  every bright window.
- **Affected components:** new `spacegen.exposure`; `tour.Renderer`, `render_tour`,
  `render_demo`; `TourConfig`, `DemoConfig` (`capture_exposure`, `exposure_radius`,
  `exposure_cone_deg`); tests; ARCHITECTURE.
- **Completion criteria:** CPU tests (a view at a training camera takes its map, a far view
  keeps identity, the smoothing converges); the vyas_room area-2 look-around re-rendered
  on the CPU with the grille visible and no haze; new_home's held-out views checked like
  the table (done: +2.5 dB); the GPU re-renders (on_gpu.sh) then use it.

## 04-11-26 03:08:22 IST — spacegen: leave out pixels that most other views see straight through (moving doors, wrong depth)

- **Status:** adopted, off by default (`splat.transient_views = 0`) until its A/B test
  (`outputs/spacegen/ab_queue4.sh`, vyas_room_v4 at 10k steps against ab_queue's `base`).
- **Finding (CPU renders, `spacegen.splat.raster`):** the vyas_room v4 door haze is moving
  content, not a missing surface. In 00030–00036 a hand pushes the door open, and in
  00038–00044 the open leaf passes beside the lens. A door closer shuts it, and
  00422–00430 film it closed; the model renders the closed door well, including the
  held-out 00424. In the 30k model no Gaussian centre lies nearer than 1.5 units in the
  door region of 00038–00041, where the depth target says 0.96–1.02 units. The region shows
  the room behind (rendered 3.9–4.6 units) under a dark haze of Gaussians at 1.5–3 units
  with median opacity 0.03. Gap seeds do put ~1,600 points on the open leaf. But 45
  training views (00055–00086, 00422–00430) have those points in view at 1.0–1.9 units,
  and in every one of them the depth target lies beyond the point: they look through
  where the open door was. Training votes the leaf out, and hard-view sampling keeps
  picking the door frames, whose error never falls, so the fight leaves the haze.
- **Decision:** `spacegen.transients.find_transients` (in `build_splat`, after the metric
  and plane depths, before the seeds), for every training image:
  - takes points on a 4-pixel grid of its depth target (`splat.train.Priors`), away from
    depth edges, and projects them into every other training image;
  - a view *sees through* a point when its own target there is beyond 1.5 × the
    point's depth;
  - flags a pixel when at least `transient_views` (8) views see through its point, and
    they are at least `transient_share` (80%) of the views that see it;
  - opens the flags with a 3 × 3 kernel on the grid, so thin structures, which monocular
    depth often misses in some views, are not flagged.

  The output is `depth/transient/<stem>.npy` plus `transient.json` (parameters,
  per-image shares). Training leaves flagged pixels out of the photometric loss (they show
  the capture's own colour) and out of the depth loss. They no longer count towards a
  view's hard-view error, and seed points from them are dropped. Held-out frames are
  neither flagged nor used as evidence.
- **Rationale and trade-offs:** this is a visibility (free-space) check, as in depth-map
  fusion (Merrell et al. 2007; COLMAP's fusion), applied to the depth targets that
  training already trusts. RobustNeRF-style residual masking would also catch the door.
  But it masks whatever fits badly early on (windows, mirrors, fine texture) and needs a
  warm-up, whereas this check needs no training.
  - Prototype counts: on vyas_room it flags 17 of 389 views. Most flags are the open
    door: 19–34% of 00038–00042 and 9% of 00044. There is also a 1–4% wall strip left of
    the closed door in 00422–00430, which is a wrong monocular depth. Views 00057–00075
    see 1.9× beyond it. Dropping that target is right; the strip's photometric loss is
    lost in 6 frames. m-block: 19 of 224 views, at most 1.1% each, specks at frame
    edges; the filmer's moving feet agree across neighbouring frames and are not
    flagged. new_home: none of 1,048.
  - Cost: 14 s (vyas_room) to 2.5 min (new_home) on the CPU, one pass.
  - Not handled: moving content seen consistently by most views that see its place
    (someone walking alongside the camera).
- **Affected components:** new `spacegen.transients`; `splat.train` (`Priors` masks,
  photometric and depth losses), `splat_stage` (stage call, seed filter), `SplatConfig`
  (`transient_views`, `transient_share`, `transient_ratio`), tests, ARCHITECTURE.
- **Completion criteria:** CPU tests: a synthetic room with a "door" in a few views is
  flagged and a static room is not, and the photometric mask removes the gradient. The
  vyas_room flags match the prototype. On the GPU, the A/B test: held-out PSNR no worse
  (00040 itself shows the open door and stays low), and no dark haze in 00038–00044 or
  in the walkthrough there. Then switch it on by default.

## 04-11-26 02:49:57 IST — spacegen: a CPU rasterizer behind the same render call

- **Status:** adopted.
- **Decision:** `spacegen.splat.raster.rasterization` takes gsplat's `rasterization`
  arguments as the pipeline uses them (one camera, unpacked, RGB or RGB+ED,
  classic or antialiased) and calls gsplat for CUDA tensors. For CPU tensors it runs a
  PyTorch rasterizer with the same rules. It uses gsplat's own PyTorch projection
  (`gsplat.cuda._torch_impl`, pinned at 1.5.3): the same 2D filter, compensation and
  3.33σ radii. It adds per-pixel front-to-back blending: pixel centres at +½, alpha ≤ 0.999,
  pairs below 1/255 skipped, and a pixel stops before the Gaussian that would take its
  transmittance to 1e-4 or below. Pairs are processed in depth-ordered chunks under a
  memory budget. The render calls in `splat.model` and `splat.reflect` (and the SH
  colours there) go through it, so tours, demos, support maps and audits run on a CPU
  model, slowly.
- **Rationale and trade-offs:** the GPU has been down since 03-11 ~18:50. Every
  tour/demo change since (pacing, framing, look-around candidates) was checked only by
  point projections, and the open problems (door haze, mirror layer, skipped
  look-arounds) need renders to judge. A CPU render at 480 × 270 of a 1.5M-Gaussian room
  takes tens of seconds, which is enough for contact sheets and threshold checks but
  not for training. Training stays CUDA-only: no gradients through densification,
  and it would take days. It also gives the CPU test suite render tests. The cost is a
  second implementation to keep in step with gsplat's rules. A CUDA test compares the
  two on a real model when the GPU returns.
- **Affected components:** new `spacegen.splat.raster`; `splat.model.render`,
  `splat.reflect` (rasterization, `sh_colours`); `scripts/cpu_preview.py` (frames of a
  run's tour poses on the CPU).
- **Completion criteria:** CPU tests: a single Gaussian's alpha profile and radius, depth
  order of two overlapping Gaussians, the 1e-4 stop, and gradients through unit colours
  (`support.blending_weight`). Low-resolution CPU frames of real runs checked by eye.
  CUDA test (queued): mean absolute RGB difference from gsplat below 0.01 on a real
  model.

## 04-11-26 01:12:46 IST — spacegen: look-arounds try several standing points before skipping an area

- **Status:** adopted (selection CPU-tested; renders checked when the GPU is back).
- **Decision:** per area, `tour.filmed_standing_points` ranks training-camera positions
  by filmed arc (as before) and keeps up to `tour.look_candidates` (5) that lie at least
  0.25 camera heights apart. The tour takes the first whose arc passes the existing
  checks (`max_unmeasured` 5%, `max_unrendered` 1%, ≥ 30°). A skipped area records each
  candidate's longest passing sweep and median shares in `tour.json`.
- **Rationale and trade-offs:** only one point was tried, and the look-around was
  skipped in 6 of 9 areas (vyas_room v3 and v4 both areas, m-block, coorg area 2; only
  new_home passed): the widest arc is not the best-rendered spot, and fill content (20–40%
  of Gaussians) counts as unmeasured. The thresholds stay, since full turns over
  generated content smeared (30 Oct). Neighbouring frames see nearly the same views, hence
  the spacing. Cost: up to 5× the 320 × 180 check renders for a failing area.
- **Affected components:** `spacegen.tour` (`filmed_standing_points`, `_checked_arc`,
  `render_tour`), `TourConfig.look_candidates`.
- **Completion criteria:** CPU test of the candidate ranking and spacing; on the GPU, the
  m-block and vyas_room tours re-rendered and checked by eye.

## 04-11-26 01:06:08 IST — spacegen: atomic writes for every file a resumed run trusts

- **Status:** adopted (CPU-tested).
- **Decision:** `contracts.write_atomic(path, write)` writes through a hidden temporary
  file in the same folder and renames it into place. Every output that a later run
  reuses because it exists goes through it: per-image features, global descriptors,
  matches, monocular and metric depth, plane priors, `frames.json`, `measures.npz`,
  `alignment.json`, `metric/scale.json`, `mvs.json`, `scene_frame.json`, the reflector
  cache, `reslice/extra.json`, the SfM report and stamp, block `metrics.json` and
  `report.json`.
- **Rationale and trade-offs:** these were written in place, and each stage skips
  inputs whose file exists. A kill mid-write (systemd-oomd has killed runs here) would
  leave a truncated file that every resume trusts and then crashes on, or reads as a
  corrupt map. A rename within one folder is atomic on Linux; the cost is one rename per
  file.
- **Affected components:** `spacegen.contracts`, `ingest`, `sfm.features`,
  `sfm.mapping`, `sfm.solve`, `depth`, `mvs`, `planar`, `reflectors`, `scene_frame`,
  `reslice`, `partition`, `pipeline`.
- **Completion criteria:** CPU test (a failed write leaves the old file intact and no
  temporary behind); CPU suite passes.

## 04-11-26 01:02:32 IST — spacegen: frame the overview on the kept geometry, not the camera path

- **Status:** adopted (checked on CPU point projections of three runs; tour and demo
  re-render when the GPU is back).
- **Decision:** the tour's overview orbit and the demo's build-up view are framed on the
  Gaussians the cutaway keeps (opaque ones, opacity > 0.3): centred on the middle of
  their 2nd–98th percentile box, at the smallest distance at which 98% of them project
  inside 94% of the frame from every orbit angle (`tour.framing_distance`, bisection).
- **Rationale and trade-offs:** the framing used the camera path plus a fixed margin,
  but the cutaway keeps walls up to 1.6 camera heights from the path. Where the phone
  stayed in the middle of a room (m-block), the orbit camera sat just above the far walls,
  which filled the frame as blurry foreground; on vyas_room the room ran off the bottom
  edge at some angles (seen in the 01 Nov tour). One distance for the whole orbit
  avoids zoom breathing; the cost is spare margin when the long side faces the camera.
- **Affected components:** `spacegen.tour` (`framing_distance`, overview), `spacegen.demo`
  (build-up view).
- **Completion criteria:** CPU test (a long synthetic room fits at every angle and does
  not at 90% of the distance); m-block and vyas_room projections show the whole room.

## 04-11-26 00:53:13 IST — spacegen: cached audit and fill outputs remember which splat they came from

- **Status:** adopted (CPU-tested).
- **Decision:** `audit.json` and `fill/fill.json` record `made_from` (size and
  modification time of `splat/scene.ply`). The pipeline reuses them only when the splat
  still matches; tour and demo render `fill/scene.ply` only then, else the splat itself
  (with a log line). Outputs written before this change count as current when they are
  newer than the splat.
- **Rationale and trade-offs:** each stage was skipped whenever its output existed, so
  after a retrain the old audit and the old filled model were reused and the tour showed
  the previous model; the retrain scripts had to move those folders aside by hand
  (`outputs/spacegen/on_gpu.sh`). Size + mtime is cheap and survives `mv`; a plain copy
  changes the mtime and only costs a redo.
- **Affected components:** `spacegen.contracts` (`file_stamp`, `made_from`),
  `spacegen.audit`, `spacegen.fill`, `spacegen.tour` (`scene_model`), `spacegen.demo`.
- **Completion criteria:** CPU test: a changed splat invalidates the record, an
  unchanged or moved one does not, a legacy record follows the mtime rule.

## 04-11-26 00:52:00 IST — spacegen: walkthrough and highlight paths paced by turning, not only distance

- **Status:** adopted (CPU-tested; videos to be re-rendered when the GPU is back).
- **Decision:** the tour walkthrough and the demo highlight reel follow one `WalkPath`
  (`spacegen.tour`): the smoothed capture path as a function of time, where each step
  takes the longer of its walking time and its turning time at `max_turn_deg_per_s`
  (45°/s). The view keeps the phone's heading and 40% of its tilt (as before), now
  clamped to 35° down and 15° up.
- **Rationale and trade-offs:** stations were spaced by distance alone, so wherever the
  capture turned on the spot the view whipped round in a frame or two. Measured on the
  real camera paths: 4–15% of walkthrough frames turned faster than 90°/s, up to 700°/s
  (coorg, new_home), which reads as a glitch and shows unrendered edges mid-pan. And the
  m-block video looks steeply down for long stretches (16% of cameras below −60°), so
  8% of its walkthrough stared at the floor below −45°. Cost: walkthroughs get 4–18 s
  longer (vyas_room 25→29 s, coorg 34→42 s, new_home 78→96 s).
- **Affected components:** `spacegen.tour` (`WalkPath`, walkthrough), `spacegen.demo`
  (highlight windows are now in seconds of the path, `demo.json` clips carry
  `start_seconds`), `TourConfig`/`DemoConfig.max_turn_deg_per_s`.
- **Implementation steps:** `WalkPath` class; tour and demo use it; config field; CPU
  test with a capture that turns 180° on the spot and one that looks straight down.
- **Completion criteria:** test passes; turn rate ≤ 45°/s and pitch ≥ −35° on the real
  m-block, vyas_room, coorg and new_home camera paths.

## 03-11-26 23:36:05 IST — spacegen: occlusion-aware block merge, reflection alignment, bilateral grid

- **Status:** occlusion-aware merge and reflection alignment adopted (CPU-tested; GPU
  not run). Bilateral grid behind `splat.bilateral_grid` (off); A/B queued
  (`outputs/spacegen/ab_queue2.sh`). Amended 04-11-26 01:11: `partition.occlusion_merge`
  (default on) keeps the old rule reachable; `ab_queue3.sh` merges the same new_home
  blocks (10k steps) both ways and compares, including frames 00280, 00096, 00160.
- **Decision:**
  1. Block merge: a camera votes for a Gaussian's owner only if the Gaussian is not
     behind the surface that camera's depth prior shows (5% margin). Before, a camera
     in the next room, close to the other side of a shared wall, outvoted the block
     that trained the wall. A candidate cause of the block-border losses on new_home
     (frames 00280, 00096, 00160 lose ~6 dB); to be checked when the GPU is back.
  2. Reflections: the half-resolution mirror pass is placed on an exact ⌈W/2⌉ × ⌈H/2⌉
     canvas; on odd image sizes it was stretched by a pixel, shifting reflections.
  3. Per-image bilateral grid of affine colour maps (Wang et al. 2024's bilateral-guided
     radiance fields; gsplat's example settings: 8×16×16 cells, lr 2e-3, TV weight 10),
     indexed by position and brightness, instead of one affine map per image: it can
     absorb local tone mapping and vignetting, which otherwise turn into blotches.
- **Rationale and trade-offs:** (1) and (2) fix wrong results. (3) adds 25k parameters
  per image; held-out views still render without correction, so the gain should show in
  colour-corrected PSNR and in cleaner tour colours, not in raw PSNR.
- **Affected components:** `partition.py`, `splat/reflect.py`, `splat/train.py`
  (`Corrections`, `bilateral_slice`), `fill.py`, `config.py`.
- **Completion criteria:** GPU tests pass; bilateral A/B on vyas_room_v4 and
  room_m_block_v4 better in colour-corrected PSNR with no raw-PSNR loss before it is
  switched on.

## 03-11-26 23:31:00 IST — spacegen: plane prior for walls, floors and ceilings (experiment)

- **Status:** implemented behind `splat.planar_prior` (off); A/B queued
  (`outputs/spacegen/ab_queue.sh`, after the GPU tests and the m block retrain).
  Amended 04-11-26 01:09: `scripts/experiment.py` scales `refine_stop` with `--steps` (8333 at
  10k, as 25k of 30k); before, a 10k-step arm would have densified until its last step.
- **Decision:** per training frame, segment `wall`, `floor` and `ceiling` (Mask2Former,
  ADE20K, the segmenter already used for windows and mirrors), fit up to two planes per
  large region to the frame's depth target (RANSAC in camera space, inliers within 1.5% of
  their distance), and use the plane depth there as trusted depth: full depth weight and
  a normal target on every plane pixel (`spacegen.planar`, `depth/planar/<stem>.npz`). A
  region whose planes do not explain 60% of its depth keeps its depth.
- **Rationale and trade-offs:** blank walls still carry floaters that smear off the
  filmed path (m block, Coorg), and monocular depth bends on them. PlanarGS, AtlasGS and
  3D Gaussian Flats report that plane constraints fix low-texture indoor geometry where
  flattened Gaussians alone do not. Risks: a wrong segmentation flattening furniture
  (guarded by the inlier share), and plane pixels outvoting texture on posters (wanted).
- **Affected components:** new `spacegen/planar.py`; `splat/train.py` (`Priors` returns
  a 4th element `planar`, `prior_losses`, `drop_mirror_depths`); `splat_stage.py`;
  `config.py`; new `scripts/experiment.py` (10k-step A/B runs and per-frame comparison).
- **Completion criteria:** on vyas_room_v4 and room_m_block_v4 at 10k steps, held-out
  PSNR within 0.1 dB of the default or better, fewer frames losing > 1 dB, and visibly
  flatter walls off the path; only then switch it on by default.

## 03-11-26 23:25:00 IST — spacegen: fixes from the code review of `spacegen/src`

- **Status:** adopted; CPU tests pass. GPU tests are written but not run: the GPU has been
  down since 03-11-26 ~18:50 IST (`outputs/automation/GPU_DOWN.md`).
- **Decision:** fix what the review (`/code-review high`) found:
  1. Area camera indices in `scene_frame.json` count all cameras of `splat/cameras.json`.
     Fill counted training cameras only; tour counted all, and demo training only, so
     standing points came from the wrong cameras, increasingly so later in a capture. One
     helper (`scene_frame.run_frame`) now makes and reads the file, and stores
     `camera_count`, so a file counted otherwise is remade.
  2. Frame selection on videos longer than `max_frames × max_gap_s` (15 min) looped
     forever: the time gap now widens so that time cuts alone fit in `max_frames`.
  3. Mirrors: only points and depths *seen through* a mirror (the line of sight from a
     camera in front crosses the mirror rectangle) count as reflections. Before,
     everything behind the plane did, which in a house deletes the real room behind a
     bathroom mirror's wall. Seed points are dropped when most of their views see them
     through the plane.
  4. Reflector planes count distinct frames (a window split by mullions in one frame
     counted as 3); the reflector cache is reused only for the same solution size and
     glass setting; mirrors and windows are still searched when no floor is found.
  5. Training resumes mid-run: checkpoints every `checkpoint_every` steps also hold the
     optimizer states, view order and random state, keyed by the run's configuration and
     split. Before, an oomd kill at step 29,000 restarted from 0.
  6. Smaller fixes: gap seeds run on the pipeline's device; fill no longer divides
     gsplat's expected depth by alpha a second time (it inflated fill depth by up to 11%);
     support weights use `autograd.grad` instead of `backward()`, which left gradients on
     the model's parameters; images are loaded only for the cameras a run uses.
- **Rationale and trade-offs:** each was a silent wrong result or a lost run. Mid-run
  checkpoints are 3× larger (Adam moments); the final checkpoint keeps its size.
- **Affected components:** `scene_frame.py`, `fill.py`, `tour.py`, `demo.py`,
  `ingest.py`, `splat/reflect.py`, `splat/train.py`, `splat/init.py`, `splat_stage.py`,
  `reflectors.py`, `support.py`; `spacegen/docs/ARCHITECTURE.md`.
- **Completion criteria:** CPU tests for 1–4 pass; the GPU resume test
  (`test_training_killed_mid_run_resumes_from_its_checkpoint`) and the existing GPU tests
  pass once the GPU is back.

## 02-11-26 00:50:00 IST — spacegen: find the floor when the video looks straight down

- **Status:** adopted.
- **Decision:** `estimate_frame` searches for the floor plane around two guesses of up:
  the cameras' mean image-up (−y, as before) and the direction most perpendicular to all
  camera x axes (people rarely roll the phone). It keeps the plane with more inliers. A
  floor is accepted at 3% of the low points (was 5%), still with at least 200 inliers.
- **Rationale and trade-offs:** `room_m_block` films the floor and beds from above for
  its second half. A camera looking down has a horizontal image-up, so the mean image-up
  leaned 68° from vertical and the floor (outside the 30° search window) was not found:
  the tour orbit and walkthrough came out tilted, and the fill and reflector stages lost
  their floor. The x-axis guess was 22° off, and the plane found from it was within 5° of
  the up of the upright early frames. The beds hide most of the floor, so it holds only
  5% of the low points; vyas_room, new_home and Coorg hold 26–93%, and both guesses give
  the same plane there (within 0.2°). Keeping the mean image-up as a second guess covers
  captures that switch between portrait and landscape, where x axes are not horizontal.
- **Affected components:** `spacegen/src/spacegen/scene_frame.py`; runs re-do audit,
  fill, tour and demo (the splat is unchanged, but its reflector search also needs the floor).
- **Completion criteria:** a synthetic test with half the cameras looking straight down
  recovers up within 1°; `room_m_block_v4` finds its floor and its tour is level.

## 01-11-26 14:45:00 IST — spacegen: why `new_home_v2` scores below `new_home` (v1)

- **Status:** tested, 01-11-26 18:10 IST. 2 blocks of 524 (`new_home_v3`, finished from
  its final checkpoint after a systemd-oomd kill; the reflector f0 is from before the
  joint fine-tune) score 22.97 / 26.79 / 0.876 / 0.412, against 22.50 / 26.55 for 3 blocks
  and 23.30 / 26.93 for v1: the block count explains about 60% of the loss. Per frame
  (mean over the 124 held-out frames: v1 23.73, 3 blocks 22.86, 2 blocks 23.37) frames
  00280, 00096 and 00160 still lose about 6 dB, while the 10k-step single model renders
  00280 at 23.4 dB. So splitting into blocks costs quality on the frames near block
  borders. The joint fine-tune of the 2.59M-Gaussian merged model trained in 6.4 GB of
  GPU memory, so `new home` fits one model. Next: train captures up to a few thousand
  frames as a single model (`max_images_per_block` well above the frame count, a larger
  `max_gaussians`), keeping blocks for larger captures. The systemd-oomd kills (07:06
  and 17:52) led to training resuming from a final checkpoint, which now also stores
  the reflectors' f0.
- **Finding:** the full `new_home_v2` build (v4 settings, 30k steps) scores 22.50 / 26.55
  dB held-out (PSNR / colour-corrected) against 23.30 / 26.93 for v1, on the same
  cameras and 124 held-out frames. v1 predates two groups of settings: G1, the 3f7310e
  priors (depth prior 0.3 → 0.03 instead of 0.1, normal prior, saturation); and G2, the
  31-10-26 changes (MVS and gap seeds, needle penalty, pruning guard, reflections, hard
  views). 10k-step single-model runs on the v2 cameras (`outputs/spacegen/new_home_v2/exp`),
  held-out PSNR / colour-corrected / SSIM / LPIPS:
  - all v4 settings: 22.28 / 26.52 / 0.870 / 0.410;
  - G1 off: 22.53 / 26.81 / 0.872 / 0.406;
  - G2 off: 21.91 / 25.96 / 0.861 / 0.430;
  - both off (v1 settings): 21.95 / 26.17 / 0.864 / 0.428;
  - no metric near depth: 22.07 / 26.54 / 0.869 / 0.412;
  - with the re-sliced extra frames: 22.46 / 26.61 / 0.871 / 0.419.
  So G2 helps `new home` (+0.37 dB), G1 costs it about 0.25 dB (it was added for the
  blank walls of `vyas-room`), and metric near depth and the extra frames are neutral to
  slightly positive. None of the settings explains the 0.8 dB. Per frame, the 10k run
  with v4 settings beats the full v2 build on the frames that regressed (00280: 23.4 vs
  18.2 dB; 00160: 27.1 vs 24.2), so the loss comes from how the full build trained.
  The clearest difference: the extra frames raised the training set from 868 to 1048
  images, so the partition (`max_images_per_block = 450`) made 3 blocks of about 350
  instead of v1's 2 blocks of about 434.
- **Test:** rebuild the splat with `partition.max_images_per_block = 600` (2 blocks of
  524) into `outputs/spacegen/new_home_v3`, otherwise the v4 settings.
- **Completion criteria:** if 2 blocks recover v1's held-out score, raise the block
  size default (GPU memory permitting) or make the partition count blocks before adding
  the extra frames; otherwise look at the merge and the joint fine-tune.

## 31-10-26 20:34:02 IST — spacegen: near doors (gap seeds, guarded screen-size pruning) and planar reflections (floor, windows, mirrors)

- **Status:** Adopted with changes, 01-11-26 00:05 IST (branch `feat/spacegen`): gap
  seeds, guarded pruning, metric near depth (below), and reflections for mirrors and
  windows only (`floor_reflector = false`). 10k-step `vyas-room` results (held-out PSNR /
  colour-corrected PSNR / SSIM / LPIPS; training time). The times of `fix1`, `door2` and
  `mirrors` are inflated: a `new home` splat was training on the same GPU (it had not
  stopped). Timed alone, one render took 0.063 s plain, 0.15 s with the floor reflector
  and 0.21 s with all five planes.
  - needle baseline: 23.32 / 28.91 / 0.888 / 0.298; 934 s;
  - everything, floor included (`fix1`): 22.89 / 27.74 / 0.879 / 0.322; 3404 s. Training
    views also fell (29.85 → 28.82 colour-corrected), so the fit itself was worse. Shoes
    and chair legs on the floor smeared. Gaussians under the floor fell from 318k to 119k.
    The floor is in nearly every frame, so its reflection pass ran on almost every step;
  - door fixes, no reflections (`norefl`): 23.44 / 29.07 / 0.889 / 0.292;
  - plus metric near depth (`door2`): 23.64 / 29.04 / 0.891 / 0.293; 1756 s;
  - plus mirror and window reflections (`mirrors`): 23.31 / 29.13 / 0.889 / 0.292;
    2402 s. The mirror views gained 0.9–1.8 dB (00312, 00320), and the person filming
    now shows in the mirror. 00128 lost 2 dB.
  - The door leaf was still mostly missing: a dark haze in 00038, nothing in 00040–00041.
    Trained on frames 00038–00063 alone (3k steps), the door formed: it is seen in 3 of
    344 training frames, so it got 1% of the steps. Hence *hard views*
    (`hard_view_share = 0.3`): 30% of the steps train a view drawn ∝ its last L1².
  - plus hard views (`hard`, the adopted setting): 23.14 / 29.04 / 0.889 / 0.296; 1193 s
    alone on the GPU (needle: 934 s). The door is back, wood grain included, though
    still patchy at 10k steps: held-out 00040 +3.7 dB, training 00041 +8 dB.
- **Metric near depth (added 31-10-26 22:40 IST).** The gap seeds alone did not bring the
  door back: each image's affine depth fit only holds between its SfM points, all far
  away, and put the door at 5.3, 1.0, 1.0 and 1.7 units in 00038–00041, so the
  neighbour check rejected it and the depth prior pulled it away. Depth Anything V2
  Metric Indoor (Base) said 0.84, 0.67, 0.77 and 0.65 m. Each image's metric depth gets a
  scale from its SfM points (`depth.align_metric_depth`, ``depth/metric/``), and pixels
  nearer than the image's nearest SfM points take it (`depth.near_inverse_depth`) in the
  depth prior, the gap seeds and the reflector fit. The door then sat at 0.97, 0.97 and
  1.01 units.
- **Original proposal.** The user asked to remake all three captures with door and
  glass-reflection fixes, and to upload the new splats and videos to Drive.
- **Decision:**
  - **Doors.** On `vyas-room` the door leaf next to the lens (frames 00038–00041) is
    missing even in its own *training* frames. The fitted depth shows it, but nothing
    seeds it: no SfM points (no texture), no MVS depth (the sweep range starts at
    0.7 × the nearest SfM depth), and the monocular seeds keep to the SfM depth range.
    MCMC only adds Gaussians next to existing ones. Two changes:
    - *gap seeds* (`mvs.gap_seeds`, 100k points): fitted monocular depth where MVS
      measured nothing, away from depth edges, kept only where 2 of the 4 neighbouring
      frames' fitted depths agree (2 px, 3%);
    - screen-size pruning (`max_screen_fraction`) no longer removes a large Gaussian whose
      centre lies on the depth prior's surface (within 10%). A near door needs large
      splats; a floater in front of the camera is still removed.
  - **Planar reflections** (`splat/reflect.py`, `reflectors.py`), after MirrorGaussian
    (ECCV 2024) and TR-Gaussians (2025). The image is T + Σ_k S_k · F_k(θ) · R_k:
    - T is the ordinary render;
    - S_k is each Gaussian's learned strength, gated to Gaussians within 0.03 camera
      heights of plane k and inside its extent;
    - F_k is Schlick Fresnel with a learned f0 per plane;
    - R_k is the scene mirrored across plane k, rendered at half resolution.
    - Depth comes from T, so the priors keep the surface on its plane.
    - The planes are the floor (from `scene_frame`) plus windows, glass doors and mirrors
      from an ADE20K segmenter (Mask2Former). Each of these is a vertical plane fitted to
      the depth *around* the region, merged across ≥ 3 frames, with an extent.
    - Floors and mirrors are *opaque*: SfM, MVS and gap seeds behind them, and depth
      targets behind them, are dropped as reflections. Windows are not opaque, since what
      is seen through them is real.
- **Rationale and trade-offs:**
  - The needle model of `vyas-room` had 318k of 1.5M Gaussians (21%) under the tiled
    floor, a mirrored room imitating the reflections; there were more behind both mirrors.
    That geometry fights the depth prior, and it is why reflections looked painted on.
  - Costs:
    - one extra half-resolution render per visible reflector per step;
    - a 0.9 GB segmenter download;
    - standard 3DGS viewers ignore the `reflect_<k>` properties and show the scene
      without reflections. Our renders (tour and demo videos) include them.
  - Not handled: curved or non-planar glass, and moving people in mirrors.
- **Affected components:** `mvs.py`, `reflectors.py`, `splat/reflect.py`,
  `splat/model.py` (optional `reflect` parameter, `<ply stem>.reflectors.json`),
  `splat/train.py`, `splat_stage.py`, `partition.py`, `config.py`, tests.
- **Implementation steps:**
  1. Code, a GPU test (a mirror floor matches the explicitly mirrored scene) and a PLY
     round trip.
  2. A 10k-step `vyas-room` comparison against the needle run: held-out metrics, audit,
     renders of the door, the mirrors and the floor.
  3. Full runs of `vyas-room`, `new home` and `coorg_bnb`; tour and demo videos; upload to
     Drive under new names.
- **Completion criteria:**
  - held-out PSNR no worse;
  - the door present in its training frames;
  - Gaussians under the floor mostly gone;
  - reflections in the mirrors and on the floor moving with the viewpoint in off-path
    renders.

## 31-10-26 18:32:39 IST — spacegen: depth prior in the joint fine-tune of large captures; needle penalty

- **Status:** Needle penalty adopted 31-10-26 19:58 IST (branch `feat/spacegen`). On
  `vyas-room` at 10k steps (MVS on in both runs), it changed held-out PSNR from 23.38 to
  23.32, colour-corrected PSNR from 28.91 to 28.91, SSIM from 0.889 to 0.888 and LPIPS
  from 0.301 to 0.298. Weak audit segments fell from 14 to 12, and probe-view
  unrendered/unmeasured shares were within ±0.005. Splats with axis ratio above 4 fell
  from 31% to 3.2%, and the 99th-percentile ratio from 19.7 to 4.3. The block
  fine-tune fix waits on the `new home` re-run.
- **Decision:**
  - The joint fine-tune after merging spatial blocks (`partition.train_in_blocks`) keeps
    the depth prior at `depth_prior_weight_final`. It used to set the weight to 0, so on
    `new home` (and on any capture above `max_images_per_block`) the final 10k steps over
    all frames ran without depth.
  - Add a needle penalty: `needle_weight` · mean(max(0, log(largest axis / second
    largest) − log(`needle_ratio`))), with weight 0.01 and ratio 4. Splats stretched
    along one axis streak in off-path views. Flat discs on walls are unaffected, unlike
    PhysGaussian's max/min ratio, which would fight surfaces.
- **Rationale and trade-offs:** Depth is what holds surfaces in place between
  viewpoints. Both changes keep the model grounded in the video, with no generated
  content, and they cost nothing at render time. The penalty could blur thin real
  structures (cables, grille bars); check held-out views and off-path probe views.
- **Affected components:** `spacegen/src/spacegen/partition.py`, `splat/train.py`,
  `config.py`, tests.
- **Implementation steps:**
  1. Code and a unit test.
  2. A 10k-step `vyas-room` comparison: held-out views plus audit probes.
  3. Re-run `new home` with the full pipeline (MVS, re-slicing, blocks with the prior).
  4. Zip the results and upload them to Drive.
- **Completion criteria:** held-out PSNR no worse, fewer unrendered or unmeasured pixels
  in probe views, and `new home` off-path renders visibly steadier.

## 31-10-26 17:44:06 IST — spacegen: multi-view stereo, a self-audit from many viewpoints, and denser frames where the audit finds gaps

- **Status:** Adopted 31-10-26 19:58 IST (branch `feat/spacegen`). On the full `vyas-room` run (30k
  steps), held-out PSNR went from 21.91 to 22.30, colour-corrected PSNR from 27.82 to
  28.06, SSIM from 0.864 to 0.867 and LPIPS from 0.311 to 0.307. Weak audit segments fell
  from 17 to 9. Re-slicing added 50 frames, all of which registered (median 1641
  inliers). The near door edge and the bright window are still weak.
- **Decision:**
  - **MVS stage** (`spacegen.mvs`, after `depth`). This is our own GPU plane sweep in
    PyTorch, because the installed pycolmap has no CUDA and COLMAP's patch-match needs it.
    - For each image, take up to 6 source views with the most shared SfM points and a
      useful triangulation angle.
    - Sweep inverse-depth planes over the image's SfM depth range. Cost is window NCC,
      averaged over the best half of the sources so occluded views do not vote.
    - Refine the winner to sub-plane precision.
    - Keep only depths confirmed by at least 2 source views' depth maps: reprojection
      within 1 px and depth within 1%.
    - Output: per image, metric depth on the depth-map grid (0 = none) and `mvs/mvs.json`.
    - Uses: on textured pixels, the depth prior trains against MVS depth instead of the
      fitted monocular depth. Fused MVS points join the seeds of the initial model.
  - **Self-audit** (`spacegen.audit`). Render a model from:
    - the held-out views (PSNR, SSIM, error map);
    - probe views around sampled training cameras (yaw ±30°, pitch ±15°, steps of 0.25
      camera heights), counting unrendered and unsupported pixels.

    Each problem is pinned to the video time of the nearest training cameras. Output:
    `audit.json` (per-view scores, weak time segments with the reason) and a contact sheet
    of the worst views.
  - **Re-slice stage** (`spacegen.reslice`, video captures only, before `splat`).
    1. Train a short preview splat (5k steps) and audit it.
    2. For the weak segments, decode the video again and choose extra frames at a
       third of the motion step.
    3. Undistort them with the solved lens: an exact remap built from COLMAP's camera
       model.
    4. Register each by PnP. ALIKED + LightGlue matches to the two nearest registered
       frames, lifted to 3D with the MVS depth, or else with the preview's rendered depth.
    5. Accept a frame only with enough inliers and a pose between its neighbours.
    6. Compute depth and MVS for the accepted frames too. They join training only, never
       the held-out set.
  - **Final audit stage** after `splat`, for the report. The new stage order is ingest, sfm,
    depth, mvs, reslice, splat, audit, fill, tour, demo.
- **Rationale and trade-offs:**
  - Monocular depth is a learned guess fitted with two numbers per image. MVS measures
    depth from parallax, so it is right on textured surfaces (furniture, floor patterns,
    window frames), where the fitted monocular depth bends.
  - The audit answers "what is missing where" from the model itself, rather than only
    from the training views, which the model can memorise.
  - Re-slicing spends frames only where the reconstruction is weak, instead of halving the
    motion step for the whole video, which doubles SfM time (Coorg took 3 h).
  - Extra frames sit between training frames, so they are closer to some held-out frames
    than the regular training frames are. Held-out metrics with and without re-slicing are
    not strictly comparable. Report both, plus the probe checks, which have no held-out
    leak. Keep extra frames at least half a motion step away from any held-out frame.
- **Affected components:**
  - new `spacegen/src/spacegen/{mvs,audit,reslice}.py`;
  - `pipeline.py` (stages);
  - `splat/train.py` (`Priors` uses MVS);
  - `splat/init.py` (MVS seeds);
  - `splat_stage.py` (extra frames are train-only);
  - `config.py`;
  - tests, ARCHITECTURE, STATE.
- **Implementation steps:**
  1. MVS module, with a GPU test on a synthetic textured scene with known depth.
  2. Use MVS in training and seeding.
  3. Audit module and test.
  4. Re-slice module and test (PnP recovers a known pose).
  5. Pipeline wiring.
  6. Run on `vyas-room`: compare MVS depth with the fitted monocular depth, inspect audit
     sheets, and compare probe checks and held-out metrics against the current model.
- **Completion criteria:**
  - Tests pass.
  - On `vyas-room`, MVS covers most textured pixels with error below the monocular fit.
  - The audit flags the regions seen as poor in renders.
  - The re-sliced run is no worse on held-out views and better on probe checks.

## 31-10-26 13:04:01 IST — spacegen: metric depth and normal priors for blank walls and glass; tours that only show what was filmed

- **Status:** Adopted 31-10-26 15:20 (branch `feat/spacegen`). On `vyas-room` at 10k steps,
  against the old prior:
  - blank-wall normal error 37.5° → 17.9°;
  - held-out depth error 6.8% → 3.5%;
  - held-out PSNR 23.06 → 22.86 dB (colour-corrected 28.06 → 28.22), SSIM 0.876 → 0.877.

  Two corrections came out of validation:
  - The depth prior compares *alpha-weighted* inverse depth on every pixel. With
    normalized depth on opaque pixels only, floaters could turn transparent and leave dark
    smudges. These were seen in runs that also had the frozen learning rate below, so that
    fix is not measured on its own.
  - Holes are alpha < 0.5, not < 0.9, because dark objects legitimately sit at 0.6–0.9.

  A loop-variable clash (`decay`) froze the position learning rate in the first four
  runs. It is now logged (`means_lr`) and tested.
- **Decision:**
  - Fit each image's monocular inverse depth to the SfM points that image sees (inverse
    depth = a · mono + b, trimmed refit) in the depth stage, and write the fits next to
    the depth maps.
  - Train against that *metric* inverse depth (L1, relative to the image's median) for
    the whole run, decaying exponentially instead of fading to zero. Pearson stays as the
    fallback for images without a usable fit.
  - Add a normal prior: normals of the rendered depth should match normals of the fitted
    prior depth, weighted towards textureless pixels, where the photometric loss cannot
    place a surface.
  - Do not let saturated pixels (blown-out windows) pull renders darker than the clipped
    capture.
  - Tours and demos show only what was filmed from near each standing point: look-arounds
    sweep the yaw range of nearby capture cameras at their tilt, never a full 360° turn
    over generated content. A section whose checks fail is shortened or dropped instead
    of published.
- **Rationale and trade-offs:**
  - Rendered depth and normals of the `vyas-room` splat show blank walls and the floor as
    bumpy surfaces with blobs in front of them. They look right from the filmed views and
    smear as soon as the viewer moves.
  - A Pearson correlation per 4 × 4 patch cannot see this. It ignores scale and offset,
    so a blob uniformly in front of a whole patch scores as well as the wall itself. It
    also fades to zero at step 15k, while MCMC keeps moving Gaussians until step 25k.
  - The tour's first sections were 360° turns on the filled model. In `vyas-room`, Area 2
    had 37% unmeasured pixels, which were reported in `tour.json` and published anyway.
    These are the "first rooms" that looked poor.
  - Cost: a metric prior inherits the monocular network's errors. Mirrors and glass are
    painted onto their surface instead of showing parallax. The held-out score must not
    drop by more than 0.3 dB.
- **Affected components:** `spacegen.depth`, `spacegen.splat.train`, `spacegen.splat.init`,
  `spacegen.tour`, `spacegen.config`, `spacegen/docs/LEARNINGS.md`, `spacegen/docs/ARCHITECTURE.md`.
- **Implementation steps:**
  1. Run a 10k-step baseline and a 10k-step version with the priors on `vyas-room`.
  2. Compare held-out PSNR, SSIM and LPIPS; rendered depth and normals; and off-path
     views.
  3. Gate tour sections with their checks.
  4. Run the full pipeline again on `vyas-room` and Coorg.
- **Completion criteria:**
  - Walls and floors are flat in rendered normals.
  - The held-out score holds.
  - No tour section exceeds 5% unmeasured or 1% unrendered pixels.

## 31-10-26 00:25:16 IST — spacegen: estimate the focal length before mapping; check video solves for continuity

- **Status:** Adopted (branch `feat/spacegen`).
- **Decision:**
  - Before mapping, estimate each camera's focal from the verified fundamental matrices
    (Mendonça–Cipolla: E = KᵀFK should have two equal singular values). If COLMAP's guess
    (1.2 × the long side) is more than 15% off, replace it and verify the pairs again.
  - For video, measure the solve's continuity along capture order. Isolated cameras (far
    from all temporal neighbours) and jumps (a step more than 12× the median) count
    against a mapper attempt, and isolated cameras are left out of training.
- **Rationale and trade-offs:** The 991-frame portrait phone video `new home.mp4`
  registered every frame at 1.28 px with GLOMAP. Even so:
  - its first 28 cameras were scattered hundreds of units away;
  - the second half of the walk sat four units below the first, in a single-floor
    apartment;
  - the splat trained on it was fog (12.7 dB held-out).

  The database held the 2,304 px guess as a *prior* focal, but the lens is 1,050 px.
  Verification therefore labelled 29% of the sequential pairs "uncalibrated", and every
  relative pose was decomposed with a focal more than 2× too long. The incremental mapper
  (2.7 h) did not fix it either. The estimator gives 1,051 px here, 1,046 px on playroom
  (dataset: 1,040 px) and 780 px on a distorted action cam (bundle adjustment: about
  1,005 px; the guess was 2,304 px). It costs a second verification pass, minutes on
  CPU.
- **Affected components:** `spacegen/src/spacegen/sfm/{mapping,solve}.py`,
  `SfmConfig.estimate_focal`, `spacegen/docs/LEARNINGS.md`, a CPU test.
- **Completion criteria:** `new home.mp4` solves with no isolated cameras and no height
  steps, and its splat gives held-out PSNR comparable to the benchmark scenes.

## 30-10-26 16:31:31 IST — `spacegen/`: a general video-to-3D-space pipeline

- **Status:** Adopted (branch `feat/spacegen`).
- **Decision:** Build a standalone project in `spacegen/`, with its own `pyproject.toml`,
  `src/spacegen/`, tests, configs and docs. One command, `spacegen run <video or image
  folder> --out <dir>`, runs every stage and resumes. It ends in a splat, a report and a
  tour mp4. Proven parts of `src/` are copied and cleaned up, not imported, so the folder
  can become its own project.

  These Coorg lessons are built in:
  - ALIKED + LightGlue matching, with a planar gate on retrieval pairs;
  - loops checked by rotation against a sequential solve;
  - the OPENCV lens model;
  - MCMC noise normalized by scene radius, plus screen-size pruning;
  - per-image colour and pose correction;
  - a depth prior;
  - visibility-weighted block merge with a joint fine-tune;
  - supersampled renders;
  - a look-around that turns only through supported directions.

  New in spacegen:
  - automatic blocks by camera position, sized to GPU memory, instead of typed-in times;
  - automatic room finding and floor alignment;
  - per-Gaussian *view-direction support*, which records from which directions the
    capture saw each Gaussian;
  - a **fill-and-mark** stage. Holes and unsupported pixels in probe views at room
    centres are inpainted by a diffusion model and distilled into the splat. Filled
    Gaussians are flagged in the PLY, and the report gives the share of filled pixels.
- **Rationale and trade-offs:**
  - **Typed-in times:** Coorg needed time ranges, room names and a hand-run chain of
    about ten steps. A general pipeline must decide these from the data.
  - **Why fill and mark:** smears and black gaps come from directions the camera never
    saw (see the 30-10-26 10:30 entry). Training cannot recover them. The user chose to
    fill them with generated content and mark it, rather than show only filmed views.
    Filled content is plausible, not measured. It must never be reported as measured.
  - **Scoring:** benchmarks give honest numbers. Mip-NeRF 360 indoor scenes and Deep
    Blending use the standard every-8th-image held-out split and are compared with the
    published 3DGS scores. YouTube walkthroughs test real phone video and are kept local.
  - **Cost:** a standalone environment costs some disk for its own venv; uv hard-links
    from its cache.
- **Affected components:** new `spacegen/` only. Nothing in `src/` changes. This entry,
  `docs/STATE.md` and `docs/ARCHITECTURE.md` point to `spacegen/docs/`.
- **Implementation steps:**
  1. Scaffold, contracts and ingest: video or images to frames, with sharpness and
     motion-adaptive selection.
  2. SfM.
  3. Monocular depth.
  4. Single-block trainer with LPIPS/PSNR/SSIM evaluation, benchmarked on Deep Blending
     and Mip-NeRF 360 indoor.
  5. Partition and merge, tested on Coorg.
  6. Floor, rooms and tour.
  7. Support and fill-and-mark.
  8. YouTube walkthroughs.
  9. Fix what the checks find and repeat.
- **Completion criteria:**
  - Held-out PSNR within about 0.5 dB of published 3DGS, or better, on the benchmark
    scenes.
  - Coorg at least as good as `opencv/finetune_2` without hand settings.
  - Every tour frame has no unrendered (alpha < 0.5) pixels.
  - Filled share is reported.
  - The mp4s are inspected visually.

## 30-10-26 10:30:00 IST — Free-viewpoint quality: solid surfaces and an in-room look-around

- **Status:** Partly adopted (30-10-26 11:10 IST). The look-around, supersampled tour
  renders and `prune_invisible.py` are adopted. The training terms remain options; the
  final model is unchanged.
- **Outcome:**
  - *Training terms:* the fine-tune (`configs/coorg_solid/solid.toml`) held the held-out
    score: 25.46 / 27.22 dB against 25.39 / 27.37. It was better on only 7 of 20 views,
    and in-room views were nearly unchanged.
  - *Regrowth:* MCMC regrowth from the visible Gaussians lost 2–3 dB with or without
    the new terms. Relocating all dead Gaussians at once gave NaN.
  - *Why:* this capture's unfilmed directions cannot be recovered by training.
  - *The fix:* the look-around now turns only through directions filmed from where it
    stands, and follows the phone's tilt, as the problem statement below required.
- **Problem:** Eye-level renders along the capture path match the video, but views from
  the middle of a room, turned away from where the phone pointed, show smeared walls and
  furniture and dark holes near the ceiling. Two findings:
  - 88% of the 4.04M Gaussians never contribute even 1 px in any training view, but
    removing them leaves these views unchanged.
  - Rendering without view-dependent colour also leaves them unchanged.

  So the smears are visible Gaussians that sit in the wrong place: semi-transparent,
  thick layers that only reproduce the filmed angles.
- **Decision:** Add three optional training terms and compare fine-tunes of
  `opencv/finetune_2` on held-out views and on fixed in-room look-around views:
  1. A random background colour per step (`training.random_background`), as in
     Instant-NGP and Nerfstudio. Any see-through region then shows a different colour each
     step, so training must make surfaces opaque instead of fog over black.
  2. A flatness term (`training.flatten_regularization`): the mean ratio of each
     Gaussian's smallest to largest scale. Thin, disc-like Gaussians lie on surfaces, as
     in 2DGS, Gaussian Surfels and PGSR.
  3. A stronger monocular depth prior (0.05 → 0.2), since free roaming now matters more
     than the last few tenths of a dB near the path.

  The tour gains an in-room look-around before the walkthrough. For each room it stands
  at the eye-level point whose surroundings were filmed from the widest range of
  directions, then turns through the headings that were actually filmed from nearby.
- **Completion criteria:** held-out PSNR within about 0.5 dB of the current final model;
  visibly cleaner look-around views; the new tour checked frame by frame.

## 29-10-26 17:20:00 IST — Flat-floor check, corrected cameras for the entrance, and a robust tour video

- **Status:** Adopted. The tour's floor handling is in place. The cameras are now solved
  with the OPENCV lens model (amended 29-10-26 21:50 IST; see below).
- **Amendment (21:50 IST):**
  - *Approaches that failed:*
    - The incremental mapper split into three models.
    - `floor_bundle_adjust.py` flattened the floor only at 2–3 px reprojection error, and
      plain bundle adjustment returned to the step.
    - A piecewise shrink of the entrance, followed by bundle adjustment, also returned to
      the step.
    - A separate focal length for 0–96 s found the same focal and left the step.
  - *The approach that worked:* the same GLOMAP pass with `--camera-model OPENCV`. The
    floor spread falls from 0.144 to 0.059 camera heights. The camera height above the
    floor at 24–60 s and 96–110 s falls to 1.05× and 1.01× the hall value. Reprojection
    improves from 1.31 to 1.27 px. The fitted lens has k1 0.082 and k2 −0.216, so the
    single radial term was the cause.
  - *Adopted pipeline:*
    1. `sfm_opencv`.
    2. `densify_sfm.py --holdout-every 8 --holdout-exclusion-s 0.13`, giving
       `sfm_opencv_dense8`.
    3. `transfer_splat.py`: point-based local similarities move the final splat.
    4. A 12k-step fine-tune with the depth prior
       (`configs/coorg_opencv/finetune.toml`).
  - `floor_bundle_adjust.py` stays as a diagnostic: it measures how much reprojection
    error flattening a floor costs.
- **Decision:**
  - The tour's cut-away measures the floor locally on a plan grid instead of using one
    floor height.
  - Re-solve the cameras with COLMAP's incremental mapper, on the same verified matches as
    `sfm_loops2`.
  - If its floor is flat, move the trained splat onto the new cameras
    (`src/splatting/transfer.py`) and fine-tune, instead of retraining from scratch.
- **Rationale and trade-offs:**
  - *Symptom:* the user saw a black hole in the tour's plan at the entrance (1:09), where
    the eye-level view shows the mat and crocs.
  - *Measured cause:* the rendered floor of the bay-window foyer and the mat corridor
    (24–72 s) lies about 0.4 units (≈0.3 camera heights) below the rest of the house. The
    global floor cut removed it.
  - *Why it is a solve error:* the video shows one flat floor. The main door's bottom
    sits at hall level, and the same mat runs on continuously. Two door heights agree to
    5% (2.13 vs 2.02 units).
  - *Size of the error:* camera height above the local sparse floor is 1.2–1.36× the
    hall value in GLOMAP pass 3, against 2.4× in pass 2 and 3× sequential-only. VGGT shows
    1.09–1.22×.
  - *Why the incremental mapper:* it triangulates and bundle-adjusts as it registers each
    frame, so scale passes through 3D points rather than only through translation
    directions. That is the usual cure for sag along a weakly looped stretch.
  - *Why transfer instead of retraining:* retraining the three blocks would take about 6
    hours. Transfer uses the shared keypoints of both solves: blended per-camera
    similarities plus point residuals, then a fine-tune.
- **Affected components:** `src/splatting/tour.py` (`local_floor`, reflection and floater
  filters), new `src/splatting/transfer.py` and `transfer_splat.py`, and the
  `outputs/coorg_bnb/sfm_inc` run.
- **Completion criteria:**
  - The sparse floor-height ratio is ≈1 in every time window.
  - Held-out PSNR is not worse than `merged_dense8_depth`.
  - The tour plan shows the entrance floor.

## 27-10-26 15:28:36 IST — Dense full-resolution SfM cameras and quality-focused splat training

- **Status:** Adopted (on `feat/dense-sfm-splat`, which merges `feat/LoopClosure` and the
  committed `origin/feat/splatting`).
- **Decision:** Add `src/sfm/`. It selects ~4 sharp frames per second from the source
  video (always including the 161 geometry frames) and exports them at full 1080×1920
  resolution. It matches them with ALIKED/LightGlue on sequential pairs and on verified
  DINOv2 retrieval pairs, then solves one shared camera with pycolmap (global mapper,
  incremental mapper as an alternative) and undistorts to a pinhole COLMAP model.
  Add a COLMAP-input trainer to `src/splatting` (new modules only). It uses gsplat MCMC
  densification, per-image camera refinement, per-image colour (exposure/white-balance)
  compensation and progressive resolution. It writes the existing PLY/checkpoint
  layout, so `view_gaussian_splat.py` and `render_gaussian_splat.py` keep working.
- **Rationale and trade-offs:** The existing Coorg splat (161 VGGT views at 294×518) scores
  30.6 dB on training views but 17.0 dB / SSIM 0.59 on held-out views, and its held-out
  renders are smeared and offset. That gap points to too few views (0.75 per second) and
  VGGT cameras that are only accurate to about one 518-grid pixel (≈4 px at full
  resolution), not to the trainer. Dense video frames give the overlap that SfM and 3DGS
  need. Learned features on dense sequential pairs avoid the failure of the earlier
  SIFT/exhaustive COLMAP test on 36 sparse room views. VGGT cameras stay the independent
  check: SfM cameras on the shared geometry frames are compared with them after a Sim(3).
  Phone video has auto-exposure, so per-image colour compensation stops exposure changes
  from turning into floaters. Camera refinement absorbs remaining sub-pixel pose error.
  The new trainer does not edit utkarsh's in-progress `src/splatting` files; it adds
  modules beside them.
- **Affected components:** new `src/sfm/`; new `src/splatting/sfm_*` modules; root scripts
  `build_sfm.py` and `train_sfm_splat.py`; `sfm` extra (`pycolmap`); tests; SFM/SPLATTING/
  ARCHITECTURE/STATE docs.
- **Implementation steps:**
  1. Select and export frames, extract features, match pairs, map, undistort.
  2. Write a report and inspection plots, and compare with VGGT cameras on shared frames.
  3. Train with held-out views that are exactly utkarsh's 20 validation frames, for a
     like-for-like comparison.
  4. Inspect renders visually.
  5. Iterate on the dominant error, e.g. a depth prior for plain walls, or more frames.
- **Amendments (28-10-26):** Retrieval loops are checked against a sequential-only
  trajectory (rotation), then against the loop-closed model (epipolar fit). The whole
  house is trained as three time blocks, merged by visibility-weighted ownership and
  jointly fine-tuned, because a single model was capacity-limited and became unstable
  with larger budgets. MCMC noise is scale-normalized; screen-size pruning was added.
- **Completed `28-10-26 21:13:39 IST`:** 927/927 frames registered. The final splat scores
  23.9 dB raw / 27.0 dB colour-corrected, SSIM 0.91, on the shared held-out frames
  (VGGT splat: 17.07 dB / SSIM 0.59 at 518). Details are in STATE.md, SFM.md and
  SPLATTING.md.
- **Completion criteria:** Most frames are registered in one model with sub-pixel reprojection
  error. Held-out PSNR/SSIM on the shared validation frames is clearly above 17.0 dB /
  0.59. Held-out renders and novel views are inspected visually. Tests on real data pass.

## 27-10-26 02:30:17 IST — Geometry-initialized Gaussian splatting

- **Status:** Adopted; code authoring only, runtime verification deferred to the development server.
- **Decision:** Implement `src/splatting` on `feat/splatting`, consuming a versioned JSON manifest of RGB images, decoded VGGT camera-head extrinsics/intrinsics, refined camera-Z depth and refined world-space point maps. Use PyTorch and gsplat 1.5.3 for geometry-initialized, RGB/depth-supervised 3D Gaussian optimization. Keep cameras fixed. Provide `src/rendering`, offline rendering, and a Python-launched Viser viewer using the same full spherical-harmonic renderer.
- **Rationale and trade-offs:** The upstream files are on an inaccessible development server, so define the handoff explicitly rather than guessing its filenames. Preserve source identities, image transforms, world coordinates and arbitrary reconstruction scale. Initialization uses training views only, confidence/validity filtering, reprojection and multiview depth checks, bounded sampling, voxel fusion and nearest-neighbor scales. A temporal holdout measures novel-view appearance without feeding its geometry into initialization. CUDA execution belongs exclusively to the development server; no third-party compute is involved.
- **Affected components:** `src/splatting/`, `src/rendering/`, root training/rendering/viewing scripts, `configs/gaussian_splatting.toml`, optional dependencies, tests, and splatting/architecture/state documentation.
- **Implementation steps:** Define strict contracts/configuration; implement memory-bounded geometry loading and initialization; add RGB/SSIM and decaying relative depth losses, capped adaptive refinement, resumable checkpoints and standard SH PLY; share differentiable rendering with the viewer; write real-implementation tests and server commands.
- **Completion criteria:** Code and tests are written, statically reviewed, and documented. Dependency resolution, lint, tests, CUDA compilation, actual VGGT integration, reconstruction quality and visual inspection remain explicitly unverified until run on the development server. Do not execute project code, install dependencies, train or render on the authoring machine.

## 26-10-26 19:11:38 IST — Loop closure for global camera drift (two compared methods)

- **Status:** Adopted for implementation on `feat/LoopClosure` (based on `fix/recon-section-alignment`).
- **Evidence motivating the change:** Camera-relative and top-down slices of the actual
  `section_alignment/point_cloud.ply` (Coorg) colored by source time show that the late
  dining sections (≈180–215 s) are rotated by roughly 30° relative to the living room and
  pass through the TV wall. Plain walls appear twice (≈170 s vs ≈200 s copies), and the
  wood pillar appears in three to four places. The four preprocessing revisits connect only
  entrance/luggage views, so nothing constrains the end of the capture. The video does
  look back from the dining area into the living room (≈207–211 s), and from the living
  room into the dining area (≈88–113 s).
- **Decision:** Add a separate `src/loop_closure/` stage that reads the cached section
  predictions **read-only** and writes only to a new output directory. It shares one
  loop-detection step and offers two methods for comparison:
  - **A — VGGT-Long-style loop chunks.** Retrieve far-apart frame pairs with DINOv2 and
    verify them with ALIKED/LightGlue. Jointly infer a new VGGT "loop chunk" built from
    the frames around both ends. Register the chunk to each owner section using exact
    shared pixels (the same contract as adjacent overlaps), then derive a section-to-section
    Sim(3) loop edge. Add it to the existing global section graph. Held-out whole frames
    and cross-side feature agreement inside the chunk gate every loop edge. This follows
    the algorithm of the vendored `deps/VGGT-Long` (chunk → loop chunk → Sim(3) graph),
    but stays inside our VGGT wrapper, preprocessing contract and validation gates. It
    avoids VGGT-Long's separate image-directory pipeline and its extra dependencies
    (faiss, numba, pytorch-lightning, SALAD weights).
  - **B — Bundle adjustment.** Start from a section-graph export (baseline or A).
    Refine one camera pose and one depth scale per frame, plus 3D track points, using
    ALIKED/LightGlue tracks over sequential neighbours and verified loop pairs.
    Reprojection residuals are robust (Huber), and a weak log-depth prior ties each track
    to its VGGT depth. This prior fixes scale and keeps dense depth exportable. Intrinsics
    stay at the owner-section VGGT values. Some loop pairs are held out of the solve
    entirely for evaluation.
- **Rationale and trade-offs:** One Sim(3) per section cannot remove drift *inside* a
  section, so A alone may leave bends; B can bend every frame but depends on sparse
  feature coverage (weak on blank walls). Comparing both on identical held-out evidence
  shows which actually closes the loop. Neither method fuses observations, edits source
  inputs, or overwrites `section_alignment/`.
- **Affected components:** new `src/loop_closure/` package (contracts, detection, loop
  chunks, graph export, bundle adjustment, evaluation, CLI), a keyword-only `export_dir` /
  `strict_post_graph` option on `run_section_alignment` (defaults unchanged), root
  script `close_loops.py`, `[project.scripts] namma-loop-closure`, `tests/loop_closure/`,
  `docs/LOOP_CLOSURE.md`, `docs/ARCHITECTURE.md`, `docs/STATE.md`, `README.md`.
- **Completion criteria:** Real Coorg run of both methods. The same held-out loop-pair
  feature correspondences are evaluated for baseline, A and B (normalized 3D disagreement),
  along with adjacent-pair consistency and top-down/camera-slice renders of the actual
  exported clouds. The adopted method is recorded with its failures; no gate is loosened
  to make a result pass.
- **Amendments during execution (`26-10-26 20:25:16 IST`):** (1) the retrieval threshold
  dropped to 0.40/top-8, because at 0.70 the repeated entrance grilles monopolised
  candidates. (2) A non-planar override admits repetition-flagged pairs whose epipolar
  inliers are not explained by one or two homographies; this was measured on real true
  and false pairs before adoption. (3) Bundle adjustment uses explicit parameter scales
  plus a 30 px initial gate; with Jacobian-based scaling the cameras did not move.
  (4) An optional square-walls arm (M) was added to test the ≈30° dining yaw. It had no
  effect because image evidence supports the 162 s turn.
- **Completed:** B (from baseline) is adopted as the camera solution. A and M are retained
  as compared, documented arms. Results and limitations are in
  [LOOP_CLOSURE.md](LOOP_CLOSURE.md) and [STATE.md](STATE.md).

## 26-10-26 18:08:11 IST — Use bounded UniformTSDF for local ROI fusion

- **Status:** Historical plan; rejected by the 11-11-26 scope review above. At adoption, the real backend smoke test was reported and the full C comparison had not run.
- **Evidence:** Open3D 0.20 `ScalableTSDFVolume` produced zero active voxels for a real uniform-plane probe across sampling strides 1/4, resolutions 8/16/32 and RGB8/NoColor. `UniformTSDFVolume` integrated the same real RGB-D input, producing 21,504 active points. The saved probe is `outputs/coorg_bnb/geometry_experiments_20261026/tsdf_smoke_debug/tsdf_backend_probe/probe.json`. The analytic-corner test now checks mesh world coordinates.
- **Decision:** For C use the genuine `UniformTSDFVolume` backend in bounded local cubes of resolution 128 and 192, over a fixed-reference ROI covering active source intervals 90–120 s and 155–176 s. Geometry remains in arbitrary scene units; use a four-voxel truncation distance. Apply explicit q25 eligibility identically to reference-control and local-joint inputs; do not clamp far depth. Save outside-ROI unfused context separately. Describe the backend as bounded UniformTSDF, not as a successful/complete `ScalableTSDFVolume` implementation or whole-scene fusion result.
- **Rationale and trade-offs:** The scalable backend did not integrate even controlled real plane evidence in this environment, while UniformTSDF integrated the same data. Bounded local ROIs permit a real TSDF experiment without pretending scalable whole-scene fusion works. Keep fusion separate from geometry correction and compare equal eligible evidence.
- **Affected components:** C-arm implementation/tests and catalog under the shared geometry experiment root; no original input or other-agent checkout changes.
- **Implementation steps:** Confirm analytic corner world-coordinate behavior; integrate reference control and B local-joint inputs at both resolutions with identical eligibility; save ROI and outside context distinctly; report actual meshes, support and holdout metrics.
- **Completion criteria:** Both resolutions export real outputs for both conditions, eligibility/provenance match, analytic mesh-coordinate test passes, and limitations plus independent holdout outcomes are reported. No metric-ground-truth claim.

## 26-10-26 15:45:22 IST — Controlled geometry and fusion experiments

- **Status:** Historical plan; rejected by the 11-11-26 scope review above. Implementation and runs were pending when this entry was first recorded.
- **Decision:** In this experimental `fix/recon-mv-refinement` worktree, conduct A: fixed dense-reference poses/depths with visibility/support diagnostics only (no optimization); B: bounded local pose-only, scale-only and joint arms, warm-started from reference geometry with inactive frames frozen; C: TSDF fusion comparing reference control and local-joint geometry under identical eligibility at two resolutions. Use fresh outputs `00_integration/`, `01_fixed_visibility/`, `02_local_geometry/` and `03_tsdf/` under the shared geometry experiment root. The preferred reference is `dense_links_v2/geometry_after.ply`; its single-layer dining wall and improved wall behind the person are promising localized gains, not whole-scene acceptance. `dense/point_cloud.ply` and `constrained_pose` (selected identity) are not preferred.
- **Rationale and trade-offs:** Separate integration, fixed-geometry visibility, local correction and fusion effects. Do not force loops; preserve good entrance/dining geometry; compare identical source pixels and eligibility; do not claim metric ground truth. The 160–162 s raw decode/rotation/model pixels were verified correct, but selection/model conditioning remains a possible, unproven factor; do not claim established causation.
- **Affected components:** Experimental geometry implementation/tests and catalog only in this worktree. Never edit the original checkout or other-agent code/config/docs. No GPU inference while another agent is using the GPU.
- **Implementation steps:** Implement and test fixed-reference diagnostics, bounded local pose/scale/joint refinements, then reference-vs-candidate TSDF at two resolutions. Use fresh independent holdouts; record exact inputs/hashes, commands, changed variables, outputs and acceptance metrics. C follows B. A/B may run in parallel on CPU.
- **Completion criteria:** All arms have reproducible real results, independent holdout gates, same-pixel comparisons, unchanged frozen inputs and explicit limitations. No candidate is called accepted solely from localized visual gain.

## 25-10-26 18:53:36 IST — Failed COLMAP reconstruction experiment on the M Block room

- **Status:** Failed experiment; further work in this direction discontinued.
- **Plan tried:** Evaluate COLMAP-based reconstruction as an alternative to VGGT, using real CPU SIFT extraction, exhaustive feature matching and incremental sparse Structure-from-Motion through `pycolmap`. Implementation and tests were carried out on the separate `feat/colmap-reconstruction` branch; this entry records the outcome on the current `fix/recon-section-alignment` branch.
- **Evaluation:** Tested on `videos/room_m_block.mp4` (the M Block room), using its existing 36 geometry keyframes with shared per-clip `SIMPLE_RADIAL` intrinsics, a 1600-pixel maximum feature-extraction image size, an 8192-feature setting and four CPU threads. The completed run took 259.761 seconds and registered 27/36 distinct images across three overlapping, independently framed submodels. Their image/point counts were 2/479, 21/7,329 and 26/11,970; mean reprojection errors were approximately 0.345, 0.992 and 0.696 pixels respectively. Submodel coverage overlaps and must not be summed.
- **Qualitative findings:** Personally inspected multiple orthogonal and perspective views of every submodel, compared them with chronological source frames, and rendered the largest exported PLY directly in Open3D. The largest model recovered recognizable bedding colors, bed-frame edges and furniture fragments, but most geometry remained thin, disconnected patches. Blank walls and broad floor regions had large holes, some structures were stretched or poorly aligned, and camera positions clustered tightly relative to the reconstructed scene extent. The smaller 21-image model was less coherent; the two-image model was an almost planar patch rather than a room. Nine keyframes remained unregistered, and the low reprojection errors did not establish convincing room shape or metric accuracy.
- **Decision and rationale:** The constructed point cloud was not convincing enough to warrant further work in this direction. Discontinue this COLMAP-based sparse reconstruction approach for the project based on the incomplete, geometrically unreliable M Block room result. This experiment did not evaluate dense stereo or meshing.
- **Evidence retained:** Native sparse models, colored `model_0.ply` / `model_1.ply` / `model_2.ply`, `report.json` and inspection screenshots remain under `outputs/room_m_block/colmap_geometry/`. The separate COLMAP branch retains its implementation and evaluation documentation.

## 25-10-26 14:12:41 IST — Depth-scaled fitting and independent interior handoff validation

- **Status:** Adopted after real overlap investigations; supersedes the tail configuration and endpoint-based primary validation in the preceding execution entry.
- **Evidence:** Retrying only the last window, including an earlier 24-view bridge, did not repair distortion already present at the end of original section 4. Replacing the last two original sections with four 24-view windows gives strong adjacent support. A separate probe showed the generic cloud-extent RANSAC threshold was too tight on wall patches: one overlap's target extent was 0.166 while camera distance was 0.514. Whole-section endpoints also contain per-view pose/depth outliers and are not the views chosen at the owner handoff. The failed original connection remained bad even after excluding endpoints; it was not rescued by relabeling validation.
- **Decision:** Keep four initial 36-view windows (`0,25,50,75`) and reconstruct four 24-view tail windows (`100,113,126,137`) at 518 resolution. Use `--tail-section-size 24 --tail-start-section 4`; preserve all superseded artifacts. Scale section-fitting tolerance by target median camera-to-observation distance (`0.03 × distance`), consistent with depth-dependent errors, rather than visible patch extent.
- **Validation contract:** For sufficiently large overlaps, hold out three whole interior frames near overlap quartiles (positions 2/5/8 of 11) and reserve the first/last shared views as separate endpoint stress observations. Neither primary validation nor stress observations enter fitting. For five shared frames, use three training/two validation frames without a separate stress split. Preserve the existing primary absolute limits and minimum three-frame/two-cell training consensus. Save all stress points/errors, including after optimization; do not remove observations or disguise within-section outliers as registration success.
- **Probe outcome:** All seven candidate boundaries pass independently held-out interior checks. Normalized median/p90 pairs are approximately `0.023/0.067`, `0.045/0.098`, `0.033/0.079`, `0.013/0.029`, `0.050/0.093`, `0.011/0.020`, `0.008/0.014`; training consensus spans 4–8 frames. Full independent feature benchmarking, actual-PLY inspection and final state recording follow the joint graph solve.
- **Completed `25-10-26 14:23:56 IST`:** Exported 999,971 RGB observations from all 161 frames with a connected eight-node/13-edge graph. All seven post-graph primary checks pass; all seven ICP candidates were rejected. On 6,937 identical eligible image-feature observations, normalized median/p90 disagreement improves from `0.23158/0.81667` to `0.01435/0.06162` (93.8% median reduction). Actual-PLY inspection finds markedly improved recognizable structure, with residual wall distortion, endpoint stress and imperfect loop agreement explicitly retained. Full results, limitations and viewing commands are recorded in [STATE.md](STATE.md) and [RECONSTRUCTION.md](RECONSTRUCTION.md#high-resolution-section-alignment). Observation fusion remains deferred.

## 25-10-26 13:45:47 IST — Repair unsupported dining-section overlap

- **Status:** Adopted during real execution of the section-alignment experiment.
- **Evidence:** All six original 36-view sections ran successfully at 518 resolution, peaking at approximately 9.96 GiB allocated / 12.21 GiB reserved. The last overlap had consensus in only one training frame; all three held-out frame medians exceeded 0.10 of camera-to-scene distance. Its ICP candidate reduced the median only from 0.218 to 0.207 and left p90 near 2.96, so that connection is unsupported. Replacing only the last window with two 24-view windows did not establish sufficient shared-frame consensus.
- **Decision:** Preserve failed section artifacts and retain the first five 36-view windows. Add earlier context to the smaller tail windows: zero-based starts 114, 127 and 137, each with 24 frames at unchanged 518 resolution. The active candidate graph therefore has eight nodes and full 161-frame coverage. Expose this explicitly as `--tail-section-size 24 --tail-context-frames 11`, never as an automatic resolution or frame-count fallback.
- **Gate clarification:** Section alignment must have consensus across at least three training frames and two spatial cells, a pooled held-out normalized median at most 0.10, and at least two held-out frames with median at most 0.10. Report upper tails and failing individual views without deleting their observations. Boundary 2–3's large p90 is concentrated in one inconsistent held-out camera/depth view; two independent held-out frames agree closely. A p90 above 0.35 is a diagnostic warning rather than a replacement for frame-level support. ICP must pass these absolute gates in addition to relative improvement. Recheck the same gates after global optimization.
- **Additional verification:** Reverified image revisits must retain broad image and 3D support after depth/confidence filtering and within both training consensus and held-out subsets. Independent benchmarking uses the same source features eligible at both resolutions, one characteristic camera-to-point distance per method, and separately reported owner-boundary pairs. Original clouds and all source observations remain unchanged; no observation fusion is performed.

## 25-10-26 12:41:11 IST — Coorg high-resolution section alignment

- **Status:** Adopted at the user's request; work on the already-created `fix/recon-section-alignment` branch.
- **Motivation:** Inspection of the initial Coorg BnB 161-view, 252-square reconstruction and source frames found ghosted/curved surfaces, detached dining-area geometry, and inconsistent camera/depth estimates. Floor leveling did not repair registration. The immediate benchmark is a demonstrable improvement over that vanilla reconstruction.
- **Scope:** Process only Coorg BnB's existing 161 geometry frames, preserving the complete image field of view, source identities, timestamps and frozen preprocessing. All new generated artifacts, including section PLYs, intermediate transforms, diagnostics and final PLYs, belong under `outputs/coorg_bnb/section_alignment/`. Multi-view observation filtering/fusion, surface reconstruction and further floor correction are deferred until the user requests them.
- **Section inference:** Six chronological 36-frame sections start at zero-based positions 0, 25, 50, 75, 100 and 125, giving 11 shared frames at every adjacent boundary and complete coverage. Infer at padded 518×518 (portrait content approximately 294×518), bfloat16, sequentially on the 16 GB A4000. Record elapsed time and actual CUDA peak allocation/reservation. Persist resumable section predictions and provenance; never silently lower resolution or drop frames on OOM.
- **Registration contract:** A section-to-global similarity acts as `X_global = s * R @ X_section + t`, with proper rotation, positive scale, and arbitrary scene units. The first section fixes the global gauge. Transform camera centers with scale and camera orientations with rotation; retain valid inverse extrinsics and per-observation provenance. Shared source-frame/pixel identities supply direct 3D correspondences between independent section predictions.
- **Pairwise optimization:** Balance samples over shared frames and spatial cells, excluding padding/nonfinite/nonpositive depths and the lowest-confidence observations. Initialize positive-scale Sim(3) with RANSAC/weighted Umeyama, refine using a robust loss, and evaluate on whole held-out shared frames. Record support, normalized median/p90 errors, scale and camera agreement. Reject collinear/insufficient support rather than inventing a connecting edge.
- **Global optimization:** Construct a connected graph of adjacent section measurements and geometrically verified cross-section revisit measurements. Reverify existing conservative preprocessing revisit candidates using actual image features and reconstructed 3D support; never force a false loop. Jointly optimize robust relative Sim(3) constraints with section 0 fixed. A chain alone is reported honestly; additional independent overlap measurements may provide redundant constraints, but do not masquerade as nonlocal loop closure.
- **ICP experiment:** After scale-aware initialization, evaluate robust, multiscale point-to-plane ICP on overlapping geometry. ICP estimates a rigid correction at the established scale. Keep a candidate only if independent held-out shared-frame correspondences improve without unacceptable upper-tail/camera regression; nearest-neighbor fitness alone cannot establish success. Save rejected experiment metrics as well as accepted decisions.
- **Validation:** Use real pretrained inference and real feature correspondences. Compare the old 252 reconstruction and the new scene on identical source observations with source-to-model pixel transforms, confidence eligibility, a common similarity gauge and normalized errors. Inspect RGB, section-colored, top/side and boundary plots of the actual saved PLYs; check PLY/NPZ equality, all 161 source IDs, finite cameras, proper rotations, positive scales and graph connectivity. Report remaining internal section distortion rather than treating section registration as bundle adjustment.
- **Implementation structure:** Reusable section inference/export, numerical registration/graph optimization and evaluation/ICP modules under `src/reconstruction/`, public exports, and a thin runnable root script. Independent code-writing agents own disjoint modules; a separate reviewer examines correctness and tests. Dependencies remain in `pyproject.toml`, managed with `uv`.
- **Commit sequence:** (1) Section inference and robust Sim(3) registration plus this adopted plan; (2) graph/ICP integration and any corrections required by real Coorg execution; (3) final verification improvements and consistent results/state/architecture/usage documentation. Target three commits total; initial implementation must remain within four code commits/five including documentation. Generated captures/artifacts remain ignored, not committed.
- **Completion criteria:** A real 518-resolution, full-161-frame Coorg export; checked and saved global section transforms/graph; an evidence-based ICP decision; quantitative and visual improvement over the initial cloud, or an explicit unresolved blocker; final reproduction/viewing commands and final `STATE.md` update.

## 21-10-26 15:58:08 IST — Floor-constrained point-cloud postprocessing

- **Status:** Adopted following user review of uneven Coorg floors.
- **Decision:** Preserve original VGGT artifacts and export separate `floor_aligned/` clouds. Use pretrained ADE20K SegFormer floor/rug masks, confidence-filtered 3D observations and robust plane fitting. Give Room one global rigid leveling transform. For the single-storey Coorg capture, also align reliable per-view floor planes by minimal rotations about each camera and vertical translations; interpolate plane estimates in source time where the floor is unseen. Export all transforms, adjusted camera poses, mask provenance and before/after residuals.
- **Rationale and trade-offs:** Diagnostics show Coorg's local floor normals vary by up to 18 degrees; global leveling alone cannot address this. Transform whole observations rigidly rather than projecting floor pixels onto a fabricated flat surface. Preserve per-view shape, scale and provenance, but explicitly treat this as a single-floor prior, not bundle adjustment or a correction of all cross-view drift. Interpolation across floor-free spans is an estimate, and genuine steps/multiple storeys require a different model. Both scenes can share Z-up/floor Z=0 without claiming a common XY origin or metric scale.
- **Affected components:** `src/reconstruction/floor.py`, public exports, root `align_floor.py`, optional floor dependencies and reconstruction/architecture/state documentation; generated diagnostics and corrected artifacts under `outputs/`.
- **Implementation steps:** Inspect semantic masks and per-view plane evidence; implement robust floor estimation and transform serialization; generate Room rigid-level and Coorg floor-constrained clouds; verify residual reduction, proper rotations, rigid distance preservation and exact cloud/camera provenance. Retain the unexecuted interactive viewer and add no tests per the user's earlier instruction.
- **Completion criteria:** Separate usable colored clouds, a documented coordinate contract, explicit inferred/reliable floor-frame status, measurable floor-residual improvement for Coorg, and original reconstructions retained.

## 21-10-26 12:38:58 IST — Execute capture reconstruction and provide a standalone viewer

- **Status:** Adopted following user request.
- **Decision:** Run each full capture's preprocessing separately, pull `feat/reconstruction`, and export joint VGGT reconstructions under `outputs/<capture>/reconstruction/`. Source Linux PyTorch and torchvision from the official CUDA 12.6 index, retaining the declared package versions. Add root `view_point_cloud.py` using the existing Open3D visualization module; do not execute the viewer or add tests.
- **Rationale and trade-offs:** This GPU machine has an RTX A4000 (16 GB) and driver 535.309.01. The default CUDA 13 PyTorch wheel cannot initialize CUDA; CUDA 12.x minor-version compatibility permits using a CUDA 12.6 build without changing the system driver. Full geometry pools remain the initial inference target; any memory-limited run must explicitly record reduced resolution or frame selection rather than silently merging independent chunks.
- **Affected components:** `pyproject.toml`, `uv.lock`, `view_point_cloud.py`, reconstruction usage/state documentation and generated artifacts under `outputs/`.
- **Implementation steps:** Install reconstruction/viewer extras with compatible CUDA wheels; verify real CUDA initialization; run both capture reconstructions headlessly; inspect saved array/cloud metadata; document commands and results; add a thin standalone viewer CLI accepting a point-cloud path.
- **Completion criteria:** Both captures have real exported point clouds and recorded inference settings, or an explicit hardware/runtime blocker. The standalone viewer is documented and linted but is not executed; interactive quality review is left to the user.

## 21-10-26 11:48:44 IST — CUDA VGGT inference and Open3D reconstruction preview

- **Status:** Adopted following user clarification.
- **Decision:** Add a reusable vanilla VGGT wrapper under `src/reconstruction/`, an adapter consuming the frozen preprocessing `load_result()` contract, and root script `get_recon.py`. Run all selected views jointly on a larger CUDA GPU. Use Open3D for coloured point-cloud export and interactive viewing. Do not run model inference on the development laptop.
- **Rationale and trade-offs:** Joint inference gives one scene coordinate system; independently inferred chunks cannot be concatenated without alignment. Default to full-field-of-view, patch-aligned resize and padding, with explicit pixel transforms and valid masks. Preserve frame identity, timestamps and source rotation. Depth and geometry remain in arbitrary VGGT scene units, not metres. The preview concatenates filtered observations; it does not claim surface fusion, a mesh, or a navigation-ready digital twin.
- **Affected components:** New reconstruction modules and tests, stage public exports, optional `reconstruction`/`viewer` dependencies, `get_recon.py`, architecture/state and reconstruction usage documentation. The preprocessing implementation and its artifacts are frozen.
- **Implementation steps:** Define CPU NumPy output contracts; implement lazy model loading, CUDA precision selection, camera decoding and depth unprojection; adapt ordered geometry/appearance records; save arrays/provenance plus PLY; provide Open3D viewing of new or existing PLY files.
- **Dependency boundary:** Load the checked-in VGGT submodule lazily and declare its inference runtime dependencies explicitly. Avoid installing its upstream demo stack or its conflicting `numpy<2`/GUI OpenCV requirements into the frozen preprocessing environment. Keep Open3D separately installable for CPU-only viewing of an exported cloud.
- **Completion criteria:** Focused image-transform, geometry, filtering, preprocessing-handoff and serialization tests pass without a fake model; lint passes; CLI help and import checks run locally. Pretrained CUDA inference and interactive reconstructed-scene inspection are explicitly recorded as not run on this laptop.

## 21-10-26 02:39:40 IST — Reject descriptor-ambiguous repeated structures

- **Status:** Adopted following round-three user review.
- **Decision:** Before geometric verification, compare each cross-image ALIKED match against distant same-image descriptor alternatives in both images. Only matches whose cross-image descriptor distance beats both self alternatives by a configured ratio may contribute inliers or spatial spread. Record removed-match counts on accepted edges and rejected-repetitive pair diagnostics in the report. Do not use a homography-fraction veto or time-specific exceptions.
- **Rationale and trade-offs:** Repeated window motifs can produce shifted correspondences that satisfy fundamental-matrix and coverage checks. Prefer missed loop links over ambiguous ones; do not relax the guard to retain doors or luggage. Keep the geometric matcher shared between the standalone pair API and pipeline.
- **Affected components:** Revisit verification/config/edge diagnostics, real fixtures/tests and pass-specific cache provenance. Preserve ingest, scoring and selection behavior, including user commit `4a6a0a3`.
- **Implementation steps:** Add self-alternative filtering and real door/window controls; add a real spliced-input tracking-break control; rerun link/export only with validated upstream cache reuse; record all prior accepted pairs' before/after counts and images.
- **Cache detail:** Invalidation now uses pass-specific module/record fingerprints plus config, schema, library versions, inputs and artifact checksums. The round-two global source hash was verified against the unchanged source before editing; per-pass provenance was recorded then for a validated legacy-key migration. Old runs without that provenance conservatively recompute. Optional edge diagnostics remain backward compatible with cached sequential edges.
- **Completion criteria:** Door positive accepts >= configured inliers, at most one of the two reviewed different-window pairs accepts, cross-building and temporal controls still pass, splice has one break without a cross-boundary edge. Record any lost true links rather than tuning them back in.

## 21-10-26 00:51:44 IST — Texture-aware tracking and blur evidence

- **Status:** Adopted following user review.
- **Decision:** Apply a whole-frame relative and absolute minimum-eigenvalue floor before distributing corners into cells. Only supported cells enter the overlap denominator. Tracking reliability depends on track count and spatial coverage; survival remains diagnostic. Separately, require sufficient edge content for a per-frame blur decision, use edge re-blur evidence rather than a cross-scene sharpness reference as the deciding signal, and report low texture as informational rather than a selection failure.
- **Rationale and trade-offs:** Cell-local corner thresholds admit compression noise in blank walls, causing false breaks. Sharpness relative to a textured neighboring scene confounds texture with blur. Real-frame regression fixtures will exercise both failures; ambiguous blur labels will be reported rather than fitted with time-specific rules.
- **Affected components:** Tracking, scoring/config/contracts, quality reporting, fixtures/tests and documentation. Existing PTS, orientation and color conversion remain unchanged.
- **Implementation steps:** Fix tracking first; then evaluate texture/blur on the eight user-labelled Coorg observations; finally run real optional revisits, export every accepted pair, and rerun both captures.
- **Implementation detail:** The corner floor is `max(1e-5, 0.01 * frame_max_eigenvalue)`. Continuity needs eight forward/backward-consistent tracks over at least three of sixteen cells, initially and currently; survival is never a gate. Low reliability is recorded on triggered selections rather than independently forcing minimum-interval keyframes. Schema 2 adds edge fraction and re-blur loss to CSV scores. At 640 px, the 49.5 s motion-blurred door cannot be reliably classified from re-blur evidence alone; retain an explicit expected-failure test and use corroborating temporal evidence, rather than fitting a narrow threshold to eight observations.
- **Completion criteria:** Compare components, tracking-break/weak-link counts, interval keyframe counts and reason histograms against the baseline below. Run real revisit, cross-building negative, spread and temporal-exclusion tests; report all accepted pairs and image paths.
- **Baseline:** Room: 1 component, 0 breaks/weak links, 49 geometry, 15 in 8.8–14 s; reasons `clip_start=1, overlap=43, flagged_fallback=5, max_interval=5`. Coorg: 20 components, 19 breaks/0 weak links, 193 geometry, 20 in 72–79 s; reasons `clip_start=1, max_interval=46, tracking_weak=30, flagged_fallback=32, overlap=127`. Reasons may co-occur.

## 20-10-26 23:15:43 IST — Model-independent preprocessing pipeline for continuous smartphone video

- **Status:** Adopted.
- **Decision:** Implement preprocessing as the package `src/preprocessing`. It turns one or more smartphone clips into a model-independent package: full-resolution selected frames, a manifest with provenance and a candidate pool, a covisibility graph and a gap report. The default capture is one long continuous video with deliberate revisits; short patch clips are allowed. Model-specific resizing, reference-frame choice and memory-bounded grouping belong to the reconstruction stage, not preprocessing. Thresholds live in `configs/preprocessing.toml`. The per-frame score table is CSV, not Parquet.
- **Rationale and trade-offs:**
  - The reconstruction model is not decided (VGGT, FastVGGT, VGGT-Ω, VGGT-Long or others), so a model-specific handoff would couple the stages.
  - Continuous capture links rooms through sequential tracking. It cannot redo a single section, so patch clips and revisit detection recover weak connections.
  - Scoring every frame at low resolution is cheap on CPU and fits the 4 GB development laptop. Exporting only the selected frames avoids writing tens of thousands of full-resolution images.
  - Five passes (probe plus four processing passes), each writing a resumable artifact, cost extra decoding but allow on-site re-runs after a threshold change without starting over.
  - Measurements are flags, not verdicts. Blur, exposure, timestamp gaps and weak links are reported for review and do not cause automatic recapture.
- **Affected components:** `src/preprocessing/`, `src/__init__.py`, `configs/preprocessing.toml`, `preprocess_capture.py` (repository root), `tests/preprocessing/`, `pyproject.toml`, `docs/ARCHITECTURE.md` (section 2).
- **Implementation steps:**
  1. **Contracts and config.** `contracts.py` defines frozen dataclasses with JSON round trips and a `schema_version`. `config.py` defines `PreprocessConfig`, loaded from `configs/preprocessing.toml`.
  2. **Probe (pass 0).** `probe.py` reads rotation, time base, frame-rate variation, colour transfer/HDR, size and duration with PyAV and writes `clips.json`.
  3. **Score (pass 1).** `decode.py` yields frames with presentation timestamps at a 640 px long side in greyscale, with rotation applied. `scoring.py` computes:
     - tiled Laplacian sharpness: p75 of the variances on a 4×4 grid;
     - relative sharpness against both a short-window and a long-window reference;
     - dark and clipped fractions, luminance mean and spread, and exposure jumps;
     - timestamp gaps (`Δt` relative to the median) and cut detection from histogram correlation;
     - consecutive-frame KLT motion and survival from `tracking.py`. Unreliable tracking is recorded as unknown motion, not low motion.

     It flags low-quality intervals: severe blur can be flagged without high measured motion, and high motion is supporting evidence. Writes `all_frames.csv`.
  4. **Select (pass 2).** `selection.py` tracks KLT features from the last geometry keyframe:
     - Overlap = surviving cells ÷ cells occupied at the keyframe; initial coverage is recorded separately.
     - A keyframe is triggered by overlap below τ, or by a maximum time interval. Robust track displacement is recorded as a viewpoint-change proxy; homography residual is optional and labelled as such, not "parallax".
     - The keyframe is the sharpest unflagged frame in a short buffer. When an earlier buffered frame is chosen, tracking restarts there and replays the buffer.
     - A denser appearance set is selected with a higher τ, each frame linked to its geometry keyframe.
     - All candidates are kept as IDs in the candidate pool.

     Writes `selection.json`.
  5. **Link (pass 3).** `revisits.py` retrieves non-neighbour candidates with a global descriptor (DINOv2-based), matches local features (ALIKED or DISK with LightGlue; not SuperPoint, whose weights are non-commercial) and verifies with RANSAC on the fundamental matrix. Accepted links need spatially distributed inliers, and the temporal exclusion window is configurable. `graph.py` builds sequential and revisit edges with measured weights; consecutive keyframes do not get an edge without measured tracking support. `report.py` lists low-quality intervals, tracking breaks, weak links, unlinked clips and the loop links found. Revisits are an optional dependency extra; when they are not installed, the report states "revisits: not run".
  6. **Export (pass 4).** One sequential full-resolution decode. `storage.py` resolves output paths and source-frame retrieval. `export.py` writes `geometry_frames/` (PNG), `appearance_frames/` (JPEG q95, configurable), `manifest.json`, `covisibility.json` and `report.json`. `visualize.py` writes `debug/` plots: a sharpness/overlap timeline with selections and flags, keyframe contact sheets and revisit match images.
  7. **Public API.** `preprocess_capture(clips, output_dir, config=None, resume=True) -> PreprocessResult` and `load_result(output_dir)` are re-exported from `src/preprocessing/__init__.py` and `src/__init__.py`. The root script is `preprocess_capture.py`; the `[project.scripts]` entry point is `namma-preprocess`.
- **Completion criteria:**
  - Each pass writes its artifact and resumes when its config is unchanged.
  - The full pipeline runs on the clips in `videos/` and produces every output listed above.
  - Tests use real implementations on a short real clip cut from a capture.
  - The `debug/` outputs of a real capture have been inspected visually and the findings recorded in `docs/STATE.md`.

## 20-10-26 13:18:20 IST — Establish documentation scaffolding

- **Status:** Adopted.
- **Decision:** Keep the README to two lines, explain the architecture's components, and maintain separate state and plan documents. Defer detailed module contracts.
- **Rationale and trade-offs:** Provide a small, usable documentation structure for preprocessing work without prematurely specifying implementation interfaces.
- **Affected components:** `README.md`, `docs/ARCHITECTURE.md`, `docs/STATE.md`, `docs/PLANS.md`, and the README source notes in `docs/GOALS.md`.
- **Implementation steps:** Add the summary and documentation links; explain the existing diagram; initialise the state document with the requested sections and IST timestamps; keep affected references consistent.
- **Completion criteria:** The README has exactly two lines; documentation links resolve; the diagram's components are explained; state tracking includes Latest Decision and Current Progress instead of Latest Verification; timestamps follow the declared format.
