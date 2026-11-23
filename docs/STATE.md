# Project state

Timestamps use `DD-MM-YY HH:MM:SS IST`, with 24-hour time in Indian Standard Time (`Asia/Kolkata`, UTC+05:30). Keep this document as the current snapshot; retain decision history in [PLANS.md](PLANS.md).

**Last updated:** `23-11-26 21:10:00 IST`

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
| MuSHRoom coffee_room depth comparison | Verified (R1 splat stages run on reused partial SfM; end-to-end pipeline not run) |
| Matched Niantic/DA3 fusion comparison | Verified on saved inputs (fresh GPU wrapper run pending) |
| POI tagging and spatial search | Planned |
| Traversability and obstacle-aware path planning | Planned |
| Integrated desktop/mobile web navigation | Planned |

## Latest Decision

- **Timestamp:** `23-11-26 10:04:33 IST`
- **Decision:** Compare Niantic and pose-aligned DA3 with each backend explicitly routed into both fusion methods; retain the limitations of the reviewed depth results.
- **Reference:** “Matched cached backend fusion evaluation” in [PLANS.md](PLANS.md).

## Current Progress

- CPU-only matched 27-view Niantic and pose-aligned DA3 raw/mono-first/independent stereo-first fusion used the same frozen 269-frame non-test scale and common valid masks. Routing and scoring were independently checked; test RGB and SfM poses participate in the transductive setup. Results and caveats are in the external `outputs/evaluation/coffee_room_long/mvsa_da3_fusion/REPORT.md`.
- Submitted R1 (`5814b19`) depth alignment and 30k-step Gaussian training ran on the previously computed 296-camera independent COLMAP component, with benchmark test images excluded from splat losses. Rendered depth on 27 reference-backed test views has median frame AbsRel 0.0194 using the shared non-test-fitted scale. This is a hybrid: original R1 ingest/SfM and depth inference were not rerun, and the reused prior preprocessing differs. Full details and all-arm comparison: `outputs/evaluation/coffee_room_long/old_pipeline/README.md`.
- The capture-specific evaluation wrapper now requires explicit clean external checkouts, fresh run directories, per-run metric metadata and an explicit MVSAnywhere inference stage; see [its instructions](../evaluation/README.md). Its CPU isolation tests were run, but no GPU inference or full wrapper verification was performed. Earlier MVSAnywhere and monocular checkpoint provenance remains unresolved.
- Round 1 guides, the full decision log and the historical state are preserved under [Reconstruction (R1)](<Reconstruction (R1)/README.md>). The active plans and state use the formats from `fa57200`; [ARCHITECTURE.md](ARCHITECTURE.md) retains the original full architecture, with a separate Round 1 architecture copy in the archive.
- `src/` contains preprocessing, VGGT/section reconstruction, refinement experiments, loop closure, SfM, splatting and rendering. Root scripts, CLI entries in `pyproject.toml`, configurations and tests are present. Historical real-capture verification and visual inspection are recorded in the archive; these implementations were not rerun for this documentation change.
- The separate [spacegen package](../spacegen/README.md) contains video/image ingestion, SfM/depth, splatting, audit/fill and tour/demo stages. Its detailed contracts and benchmark reports remain alongside that package.
- [Round 2 evaluation report](../EVALUATION-R2.md) summarizes the reviewed existing MuSHRoom `coffee_room` `iphone/long_capture` depth comparison. The supplied-pose track uses 353 provided poses; the independent COLMAP track's largest eligible component has 296/391 images. All-arm metrics cover 34/35 and 27/35 reference-backed test frames respectively. This is transductive depth scoring, not the original full WP2 rerun or a full end-to-end reconstruction; navigation geometry and metric accuracy remain unverified. Artifacts are external under `/home/utkarsh/namma-space-iitb-vyas/outputs/evaluation/coffee_room_long/`.
- [Published Coorg artifacts](../results/coorg_bnb/README.md) include a splat, camera exports, metrics and tour/flythrough evidence. The archived report records 25.39 dB raw / 27.37 dB colour-corrected PSNR and SSIM 0.90 on 20 held-out views; these appearance metrics do not establish navigation geometry or metric accuracy.
- The reviewed evaluator report records 10 analytic tests; these now also pass with project dependencies. The lock and default/server/floor dry-run syncs validate, but incompatible extras require separate environments. Existing predictions were re-scored CPU-only, not re-inferred. The full report identifies representative visual checks. Full default test collection fails without optional scipy and torch; project-wide Ruff reports unrelated issues, including concurrently edited evaluation pipeline scripts. Full pipeline validation was not run.

## Blockers

- The root import syntax is repaired and import succeeds with scipy installed; the base environment lacks scipy despite eager root imports, and full default test collection also requires torch. The complete pipeline remains unverified.
- Round 2 geometry acceptance criteria, metric calibration and module contracts are not yet defined. Evaluation shows sparse own-MVS support and unresolved metric-MVS/model-load provenance; the depth comparison does not validate geometry for navigation.
- The evaluation is transductive (test images enter matching/SfM), its supplied-pose track shares poses with the rendered reference, and its exhaustive track covers a 296-image largest component rather than the entire sequence. Original R1 training has now run on reused upstream inputs, but full original end-to-end reconstruction has not.
- Some historical splatting/refinement follow-up code and tests were deliberately excluded from the committed repository. Check the [preservation boundary](<Reconstruction (R1)/STATE.md#historical-experiment-preservation>) before relying on archived commands or reported fixes. The historical GPU outage is not a current hardware diagnosis.

## Next Actions

1. Verify metric-mono and MVSAnywhere checkpoint/load provenance and resolve the auxiliary weight warning before relying on those scores.
2. Establish a runnable, verified end-to-end baseline, including the original WP2 comparison, and define measurable geometry, scale and navigation acceptance checks.
3. Define module handoffs for POIs/search, traversable geometry, route planning and web interaction, then implement and verify the complete Round 2 experience.
