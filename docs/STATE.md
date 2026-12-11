# Project state

Timestamps use `DD-MM-YY HH:MM:SS IST`, with 24-hour time in Indian Standard Time (`Asia/Kolkata`, UTC+05:30). Keep this document as the current snapshot; retain decision history in [PLANS.md](PLANS.md).

**Last updated:** `11-12-26 10:16:50 IST`

## Vyas Room Android demo

- The local server on `127.0.0.1:8876` now serves Vyas Room from
  `outputs/arnav/vyas_scenes.json` and `outputs/arnav/vyas_assets/`; the scene has 29 existing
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
