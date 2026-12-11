# Namma Space (Android)

The Round 3 app. It opens straight into the 3D twin: the website's viewer (Gausswalk) in a WebView, in
its phone layout. You start in the middle of the map, look and walk around (drag, joystick), and use
Rooms and Walk to as on the site. The splat streams from the laptop in blocks, by level of detail.
"Navigate in AR" opens the native ARCore screen for the planned destination: orange chevrons on the
real floor. The phone tracks (ARCore) and draws. The laptop (`spacegen.arnav.server`) serves the
twin page and its assets, localises photos against the run's SfM map, and plans routes.
Design and test results: `docs/PLANS.md` (entries of 08-12-26 and 09-12-26).

## Build (laptop)

```bash
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64    # JDK 17; Android Studio's own JBR also works
cd ar-app && ./gradlew assembleDebug testDebugUnitTest  # → app/build/outputs/apk/debug/app-debug.apk
```

`gradle.properties` forces IPv4 for Gradle's downloads (Java times out on IPv6 on the campus network).

## Prepare a scene and run the server (laptop)

The twin page and the scene assets come from the web viewer (`/home/utkarsh/web-viewer`):

```bash
cd web-viewer
tools/build_lod.sh house                                   # splat → 17 blocks × 5 levels (build/assets/house/lod)
npx vite build --outDir build/app-dist --emptyOutDir       # the page the app opens (?app=1)

cd ../namma-space-iitb-vyas/spacegen   # or this worktree's spacegen
uv run --extra arnav python -m spacegen.arnav.server ../outputs/arnav/scenes.json --host 0.0.0.0 --port 8765 \
    --web /home/utkarsh/web-viewer/build/app-dist --assets /home/utkarsh/web-viewer/build/assets
```

- `scenes.json` lists each scene's run folder, nav grid and `nav_bundle.json` (see the server's
  docstring). Its scene ids must match the asset folders; the app opens the first scene.
- The app remembers the server address. Its default is `http://10.0.2.2:8765` (the laptop, as seen
  from the emulator). A connect card appears only when the address doesn't answer.
- For a phone, use a network where the phone can reach the laptop, or a USB cable: run
  `adb reverse tcp:8765 tcp:8765` and enter `http://127.0.0.1:8765`.

The splat budget (most splats drawn at once) is chosen by the phone's memory: 0.4 M under 4 GB RAM,
0.7 M under 6 GB, 1.0 M above that. The emulator gets 0.3 M. The budget must stay above the
always-loaded coarse levels, about 0.16 M for New Home; below that nothing is drawn. Tune it on the
real phone.

## Test without a phone

- **The twin page at phone size (headless Chrome):**
  `node tools/app_check.mjs house <out>` in the web viewer. It checks:
  - the start in the middle of the map;
  - the phone layout;
  - blocks streaming on a move;
  - the "Navigate in AR" button.
- **Server check, no app:**
  - `uv run python scripts/arnav_make_replay.py <run> <nav> <video> <out>` makes video frames that are
    not in the map, with simulated ARCore poses and drift.
  - `scripts/arnav_replay_check.py` sends them to the server the way the app does and scores the
    result.
- **Emulator.** What worked on this laptop (09 Dec):
  - **Image:** an Android 13 (API 33) Google Play x86_64 AVD (`arnav33`, 432 × 960 at 168 dpi, the same
    dp layout as a 1080 × 2400 phone). On API 34 the virtual back camera is device "10", and ARCore asks
    for camera "0" and fails to start.
  - **Emulator:** 37.4.3 (`~/r2-tools/emulator-37.4.3`).
  - **Rendering:** `-gpu guest`. On `host` and `swiftshader_indirect`, the emulator's GL translator
    rejects Aholo's render targets (`glFramebufferTexture2D: GL_INVALID_OPERATION`) and the splat stays
    black.
  - **Camera:** `-camera-back videofile:<upright portrait mp4>`. The virtual-scene camera sends frames
    with a frozen timestamp, so Android drops them all.
  - **ARCore:** install ARCore's emulator APK (`Google_Play_Services_for_AR_<ver>_x86_for_emulator.apk`
    from the ARCore SDK releases) with `adb install -r`.
  - **Limits:**
    - ARCore does not start tracking on the video camera: its frames and the virtual motion sensors
      don't agree.
    - Under software rendering, the twin shows only its first view correctly.

  So the emulator shows the app's screens and hand-offs. The splat view and the AR loop need a real
  GPU and real sensors.
- **Debugging a running app:** debug builds allow WebView inspection. Run
  `adb forward tcp:9444 localabstract:webview_devtools_remote_$(adb shell pidof org.nammaspace.arnav)`,
  then open `chrome://inspect` or any DevTools-protocol client on port 9444.

## Phones

`minSdk 24` (Android 7.0, ARCore's minimum). ARCore is optional in the manifest, so phones without
ARCore still install the app and use the twin; "Navigate in AR" then says AR is not available. The
OnePlus Nord (AC2001, Android 12) is on Google's ARCore device list.
