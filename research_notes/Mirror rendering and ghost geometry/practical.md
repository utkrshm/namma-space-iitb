# Practical mirror rendering and ghost geometry in Gaussian-splat viewers

## How can a real-time viewer render a planar mirror with accurate masking and physical surface depth?

### Takeaway
Treat a mirror as a finite, explicitly positioned surface, render the scene from a reflected camera, and composite with visibility determined at the physical mirror plane. A separate reflected-color pass does not by itself fix the surface depth, foreground occlusion, or pre-existing ghost geometry.

### Cited Findings
- Mirror-3DGS reflects the camera across an estimated plane, renders both real and virtual viewpoints, and composites using a learned mirror mask. It estimates the plane from high mirror-probability, high-opacity Gaussians, filters with RANSAC, and uses mask, planar-consistency and depth supervision. Its input dataset provides mirror masks, so this is not an unsupervised mirror detector. [Mirror-3DGS, 2024](https://arxiv.org/html/2404.01168)
- The three.js `Reflector` implementation reflects camera position, view direction and up vector, projects a render-target texture onto the actual mirror mesh, uses an oblique near clipping plane, suppresses drawing the reflector during the reflected pass, and adjusts the projection for the reflection's handedness. Render-target resolution and multisampling are configurable. [three.js Reflector source](https://threejs.org/examples/jsm/objects/Reflector.js)
- A rendered mirror attribute can be alpha-composited like color and supervised with a per-pixel ground-truth mask; foreground splats then attenuate mirror probability according to normal front-to-back transmittance. [Mirror-3DGS, Sec. II-B](https://arxiv.org/html/2404.01168#S2.SS2)
- gsplat distinguishes accumulated depth from opacity-normalized expected depth, and projection depth from along-ray hit distance; its 2DGS interface also exposes median depth. None of those aggregate statistics is intrinsically a measured physical mirror surface. [gsplat rasterization API](https://docs.gsplat.studio/main/apis/rasterization.html)

### Inferences
- Represent each mirror by normalized plane `n·x+d=0` plus a finite polygon in plane coordinates. Obtain the polygon from calibrated annotations, projected masks across posed views, or a manually placed mesh; use the largest visible area and multiple camera angles to fit the plane robustly. A plane alone is infinite and cannot provide a valid extent or protect holes and frames.
- Reflection transform is `x' = x - 2(n·x+d)n` and direction `v' = v - 2(n·v)n`. A reflection has determinant −1, so account for handedness, winding/culling, image orientation and camera API conventions; validate with an asymmetric target rather than guessing an extra horizontal flip. SH appearance must be evaluated for the reflected viewpoint/ray.
- For each pixel ray `o+t r`, intersect the finite polygon using `t=-(n·o+d)/(n·r)`; reject near-parallel rays, negative t, back faces as appropriate, and intersections outside the polygon. Convert `o+t r` into the exact depth convention of the main camera before depth testing/writing. This is physical surface depth; reflected-object depth belongs in a separate buffer if effects need it. Near-grazing rays amplify plane errors.
- A robust order is: render reflection with the mirror excluded and with clipping retaining the physical scene side; rasterize the finite mirror with stencil/ID plus correct plane depth; depth-test against real foreground; use reflection as opaque surface color; then blend splats in front in correct order. If splats are alpha blended with no per-fragment depth writes, a conventional opaque depth buffer alone cannot properly separate foreground from background: split/composite splat contributions at the per-pixel mirror intersection or render front and back layers with transmittance. Match antialiasing at edges; preserve mirror frame and occluders.
- Use planar proxy/multiview mask rather than a thresholded color or an axis-aligned screen rectangle; a mirror's position changes with the camera and a 2D mask alone does not carry 3D surface depth. Sparse or biased masks and RANSAC selecting a nearby wall can cause systematic reflection drift. Use mask confidence and manual correction when needed.
- Reflection pass cost can be reduced with visibility/frustum/scissor culling, rendering only visible mirrors, lower-resolution targets and update throttling; test temporal staleness and edge aliasing. For multiple mirrors use a per-mirror plane/ID; recursion depth should be explicitly bounded and mutually visible mirrors need additional passes. Environment-map or screen-space approximations can be fallbacks but do not reproduce arbitrary off-screen reflected objects.

### Gaps
- No source here benchmarks this full hybrid pipeline in a particular WebGL/WebGPU splat viewer, or demonstrates that a given viewer supports oblique clipping and per-splat clipping. Renderer-specific integration must be tested.
- Fitting physical mirror geometry from RGB alone is underconstrained, particularly when no actual surface feature is observed; no general accuracy guarantee or automatic annotation-free solution was established.

## How can ghost geometry be prevented or mitigated, and what are the tradeoffs?

### Takeaway
Preventing reflections from being baked into geometry at training time is more reliable than hiding geometry after reconstruction. Viewer-side clipping can suppress artifacts, but broad spatial deletion can erase genuine geometry behind a mirror and does not repair the trained representation.

### Cited Findings
- Standard 3DGS can reconstruct mirror reflections as floating Gaussians behind the mirror. Mirror-3DGS stage 1 replaces masked mirror pixels with a fixed color, learns the scene without reflected content, and fits the plane; stage 2 fixes that plane and trains using the actual image composed from real and mirrored viewpoints. It adds a mirror-specific monocular depth estimate as supervision. [Mirror-3DGS, Secs. I–II](https://arxiv.org/html/2404.01168)
- On three synthetic and three real Mirror-NeRF scenes, with 200–300 training views per scene, Mirror-3DGS reports real-scene mirror-region PSNR 24.53 dB versus 21.99 for vanilla 3DGS, and 95.97 versus 209.62 FPS; synthetic mirror-region PSNR is 32.40 versus 28.35 dB and FPS 171.98 versus 341.13. Tests were 480×360 real / 400×400 synthetic on an RTX 3090. These are authors' dataset- and implementation-specific comparisons, not generic viewer estimates. [Mirror-3DGS, Table I and setup](https://arxiv.org/html/2404.01168#S2.T1)
- 2DGS uses oriented planar disks, perspective-correct ray–splat intersection, depth-distortion and normal-consistency regularization to improve surface reconstruction. In its DTU benchmark, mean Chamfer distance was 0.80 versus 1.96 for 3DGS; its training-view PSNR was 34.52 versus 35.76. This is general geometry evidence, not proof that it handles mirrors without reflection-aware supervision. [2DGS, Tables 1 and 3](https://arxiv.org/html/2403.17888)
- StopThePop identifies global Gaussian-center depth sorting as a source of popping and blending artifacts during rotations; its hierarchical local sorting approximates per-pixel sorting. Authors report 4% average slowdown versus original 3DGS at comparable representation and roughly 100× slowdown for their full per-pixel sort. Retraining with consistency allowed approximately half the Gaussians and a reported 1.6× speedup, a separate configuration. [StopThePop, 2024](https://arxiv.org/html/2402.00525)
- In 2DGS, replacing normal consistency or depth distortion worsened mean DTU reconstruction error from 0.83 to 1.24 or 0.88 respectively; using expected instead of median depth produced 0.94. These ablations concern that dataset and extraction setup, not mirror ground truth. [2DGS Table 5](https://arxiv.org/html/2403.17888#S6.T5)

### Inferences
- If retraining is possible, mask reflection pixels during initial reconstruction, constrain mirror geometry with multi-view masks and plane/depth priors, then render reflection-aware views during later optimization. Avoid simply painting black in final images: doing so removes the reflection rather than modeling it.
- For an existing model, start with a non-destructive mirror region and reflection pass, not unconditional deletion of all splats behind the infinite plane. Classify suspected ghosts using multi-view mirror-mask provenance, visibility and plane-local bounded volume; provide a reversible per-Gaussian suppression layer. Real objects behind a mirror can be physically valid and visible around it or from another room.
- Gaussian support crosses planes, so center-only clipping can leave halos or delete foreground contributions. Exact solution requires per-ray/per-fragment filtering or splitting/clamping Gaussian contributions relative to the mirror plane. An epsilon trades leaks against thin missing strips and must respect scene scale.
- Distinguish two separate defects: mirror-induced phantom geometry requires scene separation, while camera-rotation popping comes from approximate sorting. Better sorting does not remove learned ghost objects, and masking ghosts does not fix sort instability.

### Gaps
- No tested universal threshold for pruning, alpha, plane bias, sort window or support clipping was found; scene scale and rendering implementation determine suitable values.
- The papers do not establish that changing render order alone can reconstruct objects seen only inside the mirror, and truly unseen regions remain an input coverage problem.

## What failure modes and evaluation metrics should be used?

### Takeaway
Measure physical plane geometry, mask boundaries and occlusion separately from visual reflection quality, and include motion and frame-time tests. Image-only scores can hide plausible-looking but geometrically false solutions.

### Cited Findings
- Mirror-3DGS reports PSNR, SSIM, LPIPS, FPS and mirror-region PSNR separately, and illustrates that vanilla 3DGS can produce incorrect mirror depth despite rendering a reflection. [Mirror-3DGS](https://arxiv.org/html/2404.01168)
- StopThePop evaluates popping during camera motion and also quantifies per-ray sort error as accumulated depth differences between wrongly sorted neighboring splats; image quality on still views alone can miss view inconsistencies. [StopThePop, Secs. 3–4](https://arxiv.org/html/2402.00525)
- 2DGS evaluates geometric Chamfer distance, accuracy/completeness, and surface F1, in addition to appearance metrics. Its image and geometry scores show that the highest photometric score is not always the most accurate geometry. [2DGS](https://arxiv.org/html/2403.17888)

### Inferences
- With independent mirror annotations report mask IoU, precision/recall and boundary F-score at a stated pixel tolerance, including separate partially occluded mirrors. Mask IoU alone can hide thin frame and contour defects.
- Against surveyed/mesh/synthetic ground truth report plane normal angular error, signed offset/distance error in scene units, physical surface depth MAE/RMSE and high percentile; compare like-for-like camera-z, ray distance and linearized GPU depth conventions. Report errors by incidence angle and distance, and declare whether scale was aligned.
- Score mirror-interior PSNR/SSIM/LPIPS, boundary band, non-mirror scene, and held-out real views separately. Define masks and crop/padding for perceptual metrics; aggregate per scene rather than allowing large mirrors or many pixels to dominate.
- Evaluate image sequences along slow lateral translations and rotations, grazing angles, close approaches and occluder crossings; use reprojection-aligned temporal difference/flicker with valid visibility masks, plus qualitative review for popping, double reflections, holes, and stale reflection textures. Frame-independent differences conflate actual parallax with flicker.
- Measure per-pass GPU time, end-to-end frame time median and p95/p99, GPU memory, render resolution, mirror screen coverage, number of mirrors and update frequency. Test side/back approaches, mirror-adjacent geometry, foreground alpha/transparency, multiple mirrors, asymmetric calibration patterns, depth-tested overlays, and objects only visible in reflections.
- Typical failure modes are incorrect mirror plane offset/normal, reflected camera handedness, missing oblique clipping, self-reflection recursion, stale per-camera Gaussian sorting or SH directions, alpha halos, z-fighting, depth-writing reflection distance rather than mirror distance, and mask-edge bleed. Differentiate problems by viewing debug layers for mirror ID, physical plane depth, front transmittance, reflected color, reflected clipping, and suspect splats.

### Gaps
- Web search was attempted but returned an automated-access challenge; the research relies on directly retrieved primary papers and implementation documentation. No claim of comprehensive coverage of 2025–2026 mirror-specific work is warranted.
- Quantitative ghost-volume metrics require independent geometry or labeled phantom Gaussians; no standardized benchmark for ghost counts was established in the retrieved sources.
