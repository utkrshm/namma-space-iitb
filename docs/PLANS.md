# Project plans

> Round 1: the plans for the existing visually coherent reconstruction pipeline are preserved in [Reconstruction (R1)/PLANS.md](<Reconstruction (R1)/PLANS.md>). This file records Round 2 decisions. Read the archive only when its implementation detail or history is needed.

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

## 23-11-26 10:04:33 IST — Matched cached backend fusion evaluation

- **Status:** Adopted.
- **Decision:** Compare the saved pose-aligned DA3 and Niantic camera-Z caches on the same 27 exhaustive-component test views, using the existing SfM-fitted guide and frozen 269-reference scale. Route each backend directly into both fusion implementations and retain masks and diagnostic arrays.
- **Rationale and trade-offs:** This corrects the prior own-MVS routing mistake without new inference or test-reference fitting. DA3 must be resampled to the guide grid; interpolation and camera conventions limit precision.
- **Affected components:** Evaluation-only scripts, tests and output artifacts.
- **Completion criteria:** Verify input provenance and routing, run CPU fusion and matched scoring, and report calibration, geometry, masks, caveats and visuals.

## 20-11-26 21:16:38 IST — R1-stage comparison using existing inputs

- **Status:** Adopted and executed; recorded retrospectively, rather than before execution.
- **Decision:** Evaluate the submitted R1 depth-alignment and splat trainer on the existing independently estimated 296-camera component, with the dataset's test split and the existing non-test-calibrated shared scale.
- **Rationale and trade-offs:** This runs the original training and rendering stages without substituting the prior surrogate, while enabling a like-for-like depth comparison. Reusing SfM and monocular priors means it is not an end-to-end R1 rerun, and test images enter the transductive SfM.
- **Affected components:** Evaluation-only scripts and artifacts; no capture or other work packages modified.
- **Completion criteria:** Save configuration, input identity, held-out renders and per-arm comparable scores; report missing cameras and limitations.

## 20-11-26 20:13:55 IST — Repair evaluation checkout blockers

- **Status:** Adopted.
- **Decision:** Restore the root package import, include the evaluation tests in default discovery, and explicitly declare the incompatible CUDA 12.1 splatting-server and newer-torch extras mutually exclusive.
- **Rationale and trade-offs:** Preserve each existing feature's requirements instead of silently downgrading them; users cannot install the server extra together with floor, reconstruction, SfM or revisits in one environment.
- **Affected components:** Root imports, uv configuration and lock, evaluation tests and report.
- **Implementation steps:** Repair the import, lock and validate the resolver without a heavy sync, run evaluator and import checks, and document remaining limitations.
- **Completion criteria:** Default discovery includes evaluation tests and the lock is consistent; incompatible combinations are explicitly rejected.

## 20-11-26 19:00:00 IST — Isolate capture evaluation runs

- **Status:** Adopted.
- **Decision:** Make capture and artifact locations explicit, retain shared baseline maps read-only, and fingerprint external MVSAnywhere jobs before allowing resume.
- **Rationale and trade-offs:** This preserves baseline metadata and rejects stale model outputs instead of silently mixing experiments. External checkouts and model weights remain explicit reproducibility dependencies.
- **Affected components:** Capture-specific evaluation scripts and their local instructions.
- **Completion criteria:** CPU tests cover isolation and fingerprint checks; GPU execution remains separately verified.

## 20-11-26 18:30:00 IST — Report reviewed coffee_room depth evaluation

- **Status:** Adopted; reviewed existing depth-comparison results documented. Full reconstruction remains incomplete.
- **Decision:** Replace the pending protocol-only report with an evidence-based account of the supplied-pose and exhaustive-SfM depth tracks in `/home/utkarsh/namma-space-iitb-vyas/outputs/evaluation/coffee_room_long/REPORT.md`. Explicitly distinguish depth re-scoring from inference, the original WP2 pipeline, full capture reconstruction, independent held-out generalization, and navigation validation.
- **Rationale and trade-offs:** Reporting existing outputs is useful only with transparent scope: both tracks are transductive, supplied poses underlie the rendered reference, exhaustive SfM covers a 296-image component, and metric scaling/model provenance remain qualified. Keeping these limitations adjacent to metrics avoids implying a completed full pipeline or verified metric digital twin.
- **Affected components:** Root `EVALUATION-R2.md` and `docs/STATE.md`; no scripts, source data, or generated outputs changed.
- **Implementation steps:** Summarize the reviewed report's source/reference, methods, frame counts, metrics, actual CLI/test commands, external artifacts, limitations and blockers; verify links and terminology.
- **Completion criteria:** Report accurately reflects the reviewed V2 evidence, calls out that the full pipeline was not completed, state agrees, and no code or generated evaluation artifacts are modified.

## 20-11-26 16:47:42 IST — Document a controlled MuSHRoom coffee_room comparison

- **Status:** Superseded by the reviewed-results documentation entry above.
- **Decision:** The initial documentation-only plan specified a MuSHRoom `coffee_room` comparison on `iphone/long_capture`, including Round 1 WP2, monocular/stereo scale variants, raw MVSA and repository MVS, with a pinned archive MD5. The eventual reviewed `legacy_wp2` result is only an R2 old-prior surrogate, not the complete original WP2 baseline; the source prediction runs also do not constitute a full capture reconstruction.
- **Rationale and trade-offs:** A common scene, capture and explicit reference contract make comparisons interpretable. Report frame coverage and reference limitations; don't assume precise RGB/reference synchronization or error-free ground truth. Keep alignment/calibration training-only and separate physical-unit checks from scale-invariant metrics. Record pretrained model provenance so results can be reproduced.
- **Affected components:** Root `EVALUATION-R2.md` and evaluation status in `docs/STATE.md` only. This is a documentation-only task: do not create evaluation scripts or alter pipeline implementation.
- **Implementation steps:** The protocol was superseded by a results report with the actual frame coverage, track definitions, fitting, caveats and verified re-evaluation commands.
- **Completion criteria:** Superseded. Current evidence and remaining gaps are recorded in `EVALUATION-R2.md`.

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
