# AR navigation for Round 3: research and proposed structure

**Status:** research and proposal (08-12-26). Nothing here is adopted or implemented yet. When the team
adopts it, record the decision in [PLANS.md](PLANS.md) and the contracts in [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. What Round 3 asks for

From the [challenge brief](Namma%20Space.pdf), pages 3–4, and [GOALS.md](GOALS.md):

- **Day 1 (16-12-26):** capture an assigned venue on campus (for example in the Lecture Hall Complex), run the
  pipeline, reconstruct, annotate POIs and deploy the whole platform within the organisers' window.
- **Day 2 (17-12-26):** a 10-minute live demo and pitch, then 5 minutes of technical Q&A on SOP efficiency,
  turnaround time, pathfinding accuracy and scalability.
- **Scoring:** five areas at 20 % each (SOP and field capture, reconstruction, web viewer and UX, spatial search
  and paths, pitch and Q&A), plus a **10 % bonus for on-site AR navigation**: *"Accuracy of real-time camera
  tracking and live directional arrow overlays on-site."* Completing the full pipeline including AR also makes
  the team eligible for the Juspay job offer.

So the AR app must, inside the venue we capture that morning:

1. know where the phone is in our map (localisation),
2. keep tracking as the user walks (tracking),
3. draw arrows on the real floor along our route to a chosen POI (overlay), updating as the user walks.

It has to be ready to point at a **new** map within the Day-1 window, so it must take the pipeline's output
directly, with no per-venue manual work.

## 2. Target phones

| | OnePlus Nord (2020, AC2001/AC2003/AC2005) |
|---|---|
| Chip | Snapdragon 765G |
| Last OS | Android 12 / OxygenOS 12 (final major update, May 2022) |
| ARCore | Listed as supported on Google's device list, with **"Supports Depth API"** |

- ARCore runs only on phones on Google's [supported devices](https://developers.google.com/ar/devices) list.
  Those phones need Android 7.0 (API 24) or newer unless the list says otherwise, plus *Google Play Services for
  AR* from the Play Store. Most OnePlus Nord models are on the list, and almost all of them support the Depth API.
- **The page names models, not model numbers.** Confirm on the phone itself: install *Google Play Services for
  AR* from the Play Store, then run any ARCore sample.
- **Phones not on the list cannot track in AR.** For them, the app falls back to the 2D guidance described in
  §6. Do not try to build tracking from raw sensors: it drifts within metres.

**Design for the Nord as the weakest phone.** Keep heavy vision work (localisation) on the laptop server. The
phone only runs ARCore tracking, draws a few arrows and sends a JPEG every few seconds. This also makes newer
phones work with no changes.

## 3. Which kind of app

| Option | What it is | For us | Against us |
|---|---|---|---|
| **A. Native Android (Kotlin + ARCore)** — *recommended* | An APK installed on the phone | Full ARCore: camera images on the CPU, Augmented Images (markers), Depth API, Recording & Playback. Fastest and most reliable on the Nord. Works offline over local Wi-Fi. | Must be installed (an APK sideloaded for the demo is fine). Android only. |
| B. WebXR in Gausswalk (Chrome `immersive-ar`) | The existing three.js site, entered in AR | Zero install, reuses our TypeScript route and colour code. Chrome lists hit test, anchors, depth and light estimation as shipped. | No Augmented Images in WebXR. Raw camera access (`camera-access`, `XRWebGLBinding.getCameraImage`) exists, but the Chrome version it shipped in is unclear and it has known flicker reports. No iPhone support. Harder to debug on the Nord. |
| C. Unity + AR Foundation | Game engine with AR plugins | Third-party localisation SDKs (Immersal, Niantic) plug in. | Large install and steep learning curve. Those SDKs map with their own apps, which does not fit "our pipeline makes the map" and would eat the Day-1 window. |

**Recommendation:** build **A** for the AR bonus. Keep **B** as a later "zero-install" step that reuses the same
server (§5), once A works.

## 4. The hard part: putting the phone into our map

ARCore tracks the phone relative to where the session started, in metres, with **+Y up** (gravity). Our map has
its own frame: the floor frame of `nav_bundle.json`, where x and y are floor-plane metres and z is up. Its scale
comes from the camera-height prior (eye height 1.5 m). We need the transform from ARCore's world to our floor
frame, kept correct as ARCore drifts.

Both frames already know which way is down, so the transform has only **4 unknowns plus scale**: x, y
translation, the rotation about the vertical (yaw), the floor height and a scale factor. This makes the fit far
more robust than a full 6-DoF fit.

Use three layers, so the demo never depends on one method:

### L1. Visual localisation against our own SfM map (main method)

Every run already has a COLMAP model (`sfm/sparse`, `sfm/database.db`, `sfm/features`). The project already
depends on `pycolmap`, `lightglue`, `kornia` and `opencv`. This is the standard "hierarchical localisation"
recipe:

1. The phone sends one camera frame (JPEG, about 640×480) with its intrinsics and its ARCore pose at that moment.
2. **Retrieval:** a global descriptor (NetVLAD, or the newer MegaLoc) finds the 5–10 most similar map images.
3. **Matching:** SuperPoint (or ALIKED) local features are matched with LightGlue against those images, which
   gives 2D–3D matches through the COLMAP points.
4. **Pose:** `pycolmap` absolute-pose RANSAC (PnP) gives the camera pose in the SfM world. `world_to_floor` then
   takes it into the floor frame.
5. **Alignment:** pair each localised pose with ARCore's pose for the same frame, and fit the 4-DoF + scale
   transform (Umeyama on positions, yaw from headings). Use two to three localisations taken a few metres apart.
   Re-localise every 3–5 s, or when ARCore reports tracking was lost. Drop fits with few inliers, and smooth the
   rest.

ARCore's metres also give a **check on our map scale**. If the fitted scale is far from 1, the scale prior was
wrong for this venue, which is useful to know before the Q&A.

### L2. A printed marker (deterministic fallback)

Print one or two **ARCore Augmented Images** (or AprilTags) on A4 and stick them on a wall at the venue
**before capture**, so they appear in the reconstruction. Their pose in the floor frame is measured from the
SfM model once. The app recognises a marker and aligns instantly, with no server. This is the safest way to start
the live demo.

### L3. Manual start (last resort)

"I am at: [POI]" chosen from the list, then the user turns until a guide photo of that spot (the POI thumbnail)
matches the view, and taps. ARCore tracks from there. This is enough for a demo of a few rooms.

ARCore **Cloud Anchors** are not needed, and add risk. They need a Google Cloud project with keyless or OAuth
authorisation, and anchors have to be hosted on site. They are worth it only if L1 fails in testing.

## 5. Proposed pipeline structure

New pieces are in **bold**. Existing stages stay as they are.

```text
capture (SOP video, or **ARCore capture mode**) ─▶ frames ─▶ SfM (COLMAP) ─▶ depth ─▶ splat ─▶ mesh / collider
                                                    │                                         │
                                                    ▼                                         ▼
                                      **loc_map export** (per scene)              nav grid, rooms, POIs (nav_bundle)
                                                    │                                         │
                                                    └──────────────┬──────────────────────────┘
                                                                   ▼
                                     **AR server (FastAPI on the laptop GPU, same Wi-Fi as the phones)**
                                       /scene/{id}/bundle   /localize   /route
                                                                   │
                                     ┌─────────────────────────────┴───────────────────┐
                                     ▼                                                 ▼
                         **Android AR app** (Kotlin, ARCore)                Gausswalk web viewer (existing)
                         track · align · draw arrows · 2D fallback          later: WebXR mode on the same server
```

### 5.1 `loc_map` export (new stage, `src/loc_map/`)

Inputs: the run's `sfm/` model and images, `scene_frame.json`, `nav_bundle.json`. Outputs, one folder per scene:

| File | Content |
|---|---|
| `sfm/` | COLMAP model (cameras, images, points3D), unchanged |
| `global.h5` | One global descriptor per reference image |
| `local.h5` | SuperPoint/ALIKED keypoints and descriptors per reference image (can reuse `sfm/features` if they are SuperPoint) |
| `frame.json` | `world_to_floor` (4×4), floor normal, eye height, units, scale source and its uncertainty |
| `markers.json` | Each printed marker's id, physical width in metres, and pose in the floor frame (§4 L2) |
| `nav_bundle.json` | A link to the scene's nav bundle: grid, rooms, doorways, POIs |

Contract: all poses in `frame.json` and `markers.json` are camera-to-floor, in metres, z up. Turnaround on Day 1:
global descriptors and local features for a few hundred frames take minutes on the RTX A4000, so this fits after
SfM.

### 5.2 AR server (new, `src/ar_server/`)

- `GET /scene/{id}/bundle`: the nav bundle and markers, downloaded once when the app opens a scene.
- `POST /localize`: send the JPEG, intrinsics (fx, fy, cx, cy), the ARCore pose and a timestamp. Get back the
  camera pose in the floor frame, the inlier count, a confidence value and the time taken.
- `POST /route`: send the start (floor x, y) and a POI id. Get back a route polyline in floor metres, its length,
  turns and the standing point at the end.
- **One route planner.** Today the planner exists twice: `web-viewer/src/nav/planner.ts` and
  `web-viewer/tools/planner_reference.py`. The server should call the Python one. Keep a parity test that runs
  both on the same start/goal pairs, so the web and AR routes can never disagree in front of the judges.
- Serve it on the laptop's own hotspot or the venue LAN. Campus Wi-Fi often blocks device-to-device traffic, so
  bring a hotspot. ngrok is only a backup, because of upload latency.

### 5.3 Android app (new, separate Gradle project, for example `ar-app/`)

Screens: choose scene → choose destination (search the same POIs) → AR view.

AR view loop:

1. Start an ARCore session with plane finding (horizontal) and, where the phone supports it, the Depth API. Pick
   a camera config near 1280×720 for speed on the Nord.
2. **Align:** use a marker (L2) if one is in view. Otherwise send a frame to `/localize` once tracking is stable
   and repeat (L1). Fit the floor ← ARCore transform. Use L3 if both fail.
3. **Route:** call `/route` from the current position. Resample the polyline every 0.5 m. Convert it to ARCore
   coordinates and put it at the detected floor plane's height. If no floor plane is found yet, use the camera
   height minus the 1.5 m eye height.
4. **Draw:** a row of flat chevrons on the floor (route orange `#ff7a45`, as in the viewer). Add a large turn
   arrow at the next turn, the distance remaining, a small top-down mini-map, and an "arrived" card at the
   standing point. Use depth occlusion where available, so arrows hide behind walls.
5. **Update:** recompute the route if the user is more than 1.5 m off it. Re-localise every 3–5 s, and
   immediately after ARCore loses tracking.

### 5.4 ARCore capture mode (improves the whole pipeline)

The same app can record the Day-1 capture with ARCore running, using ARCore's **Recording & Playback API** (an
MP4 with camera and sensor tracks), plus a per-frame JSON of ARCore poses and intrinsics. This gives the pipeline
**metric scale and gravity for free**, instead of the camera-height prior, and good initial poses for SfM. It
also gives desk-testable recordings of the venue: you can replay a session on the laptop or phone without being
there.

Check on the Nord first which recording resolution ARCore allows (CameraConfig) before adopting this for the
SOP. Until then, keep the existing phone-video SOP.

## 6. Phones without ARCore

The app still opens and shows **2D guidance**: the mini-map with your route, POI photos at each turn ("turn
right at the painting"), and a compass arrow from the magnetometer. The user's position comes from L3 plus
tapping "next" at each turn. The judges score AR only on phones that can do it, so this fallback exists for
accessibility, not points.

## 7. What to download and install

### 7.1 On the development laptop (Ubuntu)

| Item | Why | Notes |
|---|---|---|
| **Android Studio** (latest stable) | IDE, emulator, SDK manager | Bundles its own JDK (JBR 21). The system Java 25 is too new for the Android Gradle Plugin, so point Gradle at the bundled JDK. |
| Android SDK Platform + Build-Tools | compile the app | Use the compileSdk the libraries ask for (see 7.2). |
| **Platform-Tools (`adb`)** | install the APK, logs, port forwarding | `adb reverse tcp:8000 tcp:8000` lets the phone reach the laptop server over USB, with no Wi-Fi needed while developing. |
| Gradle (through the project's `gradlew`) | builds | Do not install system-wide. |
| **scrcpy** | mirror and record the phone screen | For the demo video and pitch. |
| Android NDK + CMake | only if we add native code (OpenCV or AprilTag C) | Not needed for the recommended stack. |

Disk: Android Studio plus the SDK is about 8–10 GB; 130 GB is free.

### 7.2 Android app libraries (Gradle)

| Library | Purpose |
|---|---|
| `com.google.ar:core` | ARCore. The docs' Gradle snippet shows 1.33.0, but the release notes list 1.50 as the newest; take the latest from Google Maven. `minSdk 24`. Mark AR as **required** in the manifest for the AR APK. |
| `io.github.sceneview:arsceneview` | ARCore + Filament rendering (successor to Sceneform). 4.79.0 needs compileSdk 37, AGP 9.4+, Kotlin 2.3+, JVM 21. Version **4.18.0** works with AGP 8 / compileSdk 36. Alternative: ARCore's own OpenGL sample renderer (fewer dependencies, more code). |
| Jetpack Compose + Material 3 | Screens and HUD |
| Kotlin coroutines, OkHttp (or Ktor client), kotlinx.serialization | Server calls and JSON |
| ARCore Augmented Images (part of ARCore) | Marker alignment (L2), no extra library |

### 7.3 Server (in this repo's `uv` environment)

Already present: `pycolmap`, `lightglue`, `kornia`, `opencv-python-headless`, `torch`.

To add, with `uv add`:

- `fastapi`, `uvicorn` — the server
- `hloc` from git (`cvg/Hierarchical-Localization`) — retrieval, matching and localisation glue around
  pycolmap and LightGlue
- `h5py` — feature files
- NetVLAD or MegaLoc weights — downloaded on first use

### 7.4 On each test phone

- Developer options → USB debugging on.
- *Google Play Services for AR* installed and updated from the Play Store.
- Camera permission granted to the app.
- Test on the Nord **and** one newer phone.

## 8. Plan for the 8 days to Day 1

| Day | Work | Done when |
|---|---|---|
| 1 | Android Studio, SDK and a SceneView/ARCore "hello AR" on the Nord. Floor plane, then chevrons along a fixed path. | Arrows sit stably on the floor while walking. |
| 2 | `loc_map` export for the house scene, and `/localize` with hloc on the laptop. | Localising held-out house frames gives errors under 0.3 m / 5°. |
| 3 | Phone → server alignment (4-DoF + scale), with `/route` from the Python planner. | The route drawn in the house matches the web viewer's route. |
| 4 | Marker fallback (L2) and manual start (L3). Re-localise and re-route while walking. | The demo starts in under 10 s by every method. |
| 5 | Test on the Nord plus a newer phone. Record ARCore sessions for replay. | Repeatable walks across three rooms. |
| 6 | Hostel room scene end to end, timing the loc_map export inside the Day-1 budget. | Full run from video to AR in the time we plan to have on site. |
| 7–8 | Polish the HUD and 2D fallback, rehearse the pitch, buffer. | |

## 9. Risks and open questions

- **Glass, mirrors and plain walls** (LHC corridors) give few features, so L1 may fail there. That is why markers
  (L2) and re-localising from richer viewpoints exist.
- **Lighting at the venue** may differ from the capture. Capture and demo on the same day, and re-localise often.
- **Scale prior:** a wrong map scale shows up as arrows that slide when you walk. The ARCore scale check (§4) and
  ARCore capture mode (§5.4) address it.
- **Network:** bring our own hotspot. Keep the app usable after alignment even if the server stops responding,
  since ARCore keeps tracking on its own.
- **Decisions needed from the team:** native app (A) or WebXR first (B); whether printed markers are allowed in
  the venue; whether to adopt ARCore capture mode for the Day-1 SOP.

## Sources

- [ARCore supported devices](https://developers.google.com/ar/devices) (OnePlus Nord rows, minimum Android version, Depth API).
- [Enable ARCore (Android)](https://developers.google.com/ar/develop/java/enable-arcore) (minSdk 24, AR Required vs Optional).
- [What's new in ARCore](https://developers.google.com/ar/whatsnew-arcore) (latest SDK release).
- [ARCore vs WebXR feature comparison](https://developers.google.com/ar/develop/webxr/arcore-comparison).
- [WebXR Raw Camera Access module](https://immersive-web.github.io/raw-camera-access) and [Chrome Intent to Ship](https://groups.google.com/a/chromium.org/g/blink-dev/c/LoCH4tthbsI).
- [SceneView for Android](https://github.com/SceneView/sceneview-android) (versions and build requirements).
- [ARCore authorisation (keyless / API key)](https://developers.google.com/ar/develop/authorization) and [Persistent Cloud Anchors codelab](https://codelabs.developers.google.com/codelabs/arcore-cloud-anchors).
- [OnePlus Nord gets OxygenOS 12 (Android 12)](https://www.gsmarena.com/oneplus_nord_gets_stable_oxygenos_12_based_on_android_12-news-54315.php) and [Android Authority Nord update notes](https://www.androidauthority.com/oneplus-nord-android-12-3150730/).
- Server-side localisation against SfM maps, the general pattern: [arXiv 2501.03336](https://arxiv.org/html/2501.03336v1) and [arXiv 2011.05370](https://arxiv.org/pdf/2011.05370).
