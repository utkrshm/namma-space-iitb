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

## 11-12-26 11:03:58 IST — Photo localisation and two-stick mobile controls

- **Status:** Adopted.
- **Decision:** Add a camera capture flow to the Android twin using the device's calibrated ARCore camera image and intrinsics, and localise that single image with the existing server. Transform its floor-frame camera pose into the viewer, snapping its horizontal location to a walkable cell. Add separate translation and rotation joysticks for the app view.
- **Rationale and trade-offs:** ARCore supplies actual intrinsics alongside its camera image; an external camera app's thumbnail does not reliably supply calibration. The view placement depends on the existing map and localisation quality, and needs real-phone validation.
- **Affected components:** Android camera UI and API, app-view JavaScript bridge, viewer controls and mobile styling.
- **Completion criteria:** Build and unit checks pass; test the viewer controls and localisation placement against the real scene/server where possible, and report device-only checks not run.

## 24-11-26 14:31:13 IST — Local Gaussian splat viewer

- **Status:** Adopted and implemented.
- **Decision:** Replace the browser-based Viser viewer with a local Tk window using the
  shared CUDA gsplat renderer. Accept pipeline and SpaceGen camera lists.
- **Rationale and trade-offs:** A desktop window avoids browser graphics requirements;
  it requires Tk and a compatible CUDA renderer on the local machine.
- **Affected components:** Splat viewer, dependencies, and viewer documentation.
- **Validation:** The M Block v4 PLY and cameras rendered on the GPU in the project
  environment, and the local window launched.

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
