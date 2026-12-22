# Scaniverse capture, technical disclosures, alternatives, and comparison tests

## What authoritative capture recommendations and Scaniverse-specific technical disclosures are public?

### Takeaway
Scaniverse public information confirms broad capture inputs and condition-dependent mobile accuracy, but does not publish a detailed operational capture recipe or its reconstruction/pose-estimation algorithms. A dated app release note warns splat scans longer than 180 seconds risk processing failure; this is not a hard limit.

### Cited Findings
- Niantic Spatial says Scaniverse supports iOS/Android and also 360-degree cameras and other data sources. It says mobile accuracy varies with conditions, capture method, sensors, coverage and processing. This is company product guidance, not a quantified accuracy specification. [Niantic Spatial Capture](https://scaniverse.com/)
- Apple listing/version history documents a warning that splat scans longer than 180 seconds risk processing failure, and an option to ignore LiDAR. These are app-specific features, not universal capture guarantees. [Apple App Store/version history](https://apps.apple.com/us/app/scaniverse-3d-scanner/id1541433223)
- The foundational 3D Gaussian Splatting paper describes initialization from sparse points produced during camera calibration, followed by optimization/density control of anisotropic Gaussians and visibility-aware rendering. This is the general 3DGS method, not evidence Scaniverse uses that exact implementation. [Kerbl et al., 3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)
- Niantic's SPZ repository documents a compressed file format, not Scaniverse's reconstruction pipeline. It specifies default RUB coordinates and warns that unspecified coordinate systems can harm interoperability. [Niantic SPZ repository](https://github.com/nianticlabs/spz)

### Inferences
- Stable motion, broad overlap, repeated views and avoiding reflective ambiguity are reasonable experimental hypotheses from multi-view reconstruction practice, not verified Scaniverse-authored recommendations.
- Product claims of high fidelity or survey-grade outputs are not comparable accuracy evidence absent published measurement protocol.

### Gaps
- No authoritative public Scaniverse capture manual located here with frame rate, speed, overlap, distance, lighting, reflective/transparent-surface guidance, or exact pose stack.
- No public technical disclosure establishes its VIO/ARKit/ARCore/SfM/learned pose mechanisms or fusion strategy.

## What alternatives and technical literature matter for indoor capture, pose estimation, reflective surfaces, and navigation?

### Takeaway
Compare Scaniverse against local pipelines exposing inputs and permitting controlled pose/reconstruction ablations, while separating appearance from metric geometry and navigation. Literature on 3DGS supports real-time novel-view rendering, not by itself accurate geometry or localization.

### Cited Findings
- 3DGS targets real-time novel-view synthesis from calibrated camera views and sparse points; its paper's claims concern representation/rendering, not navigation guarantees. [Kerbl et al.](https://arxiv.org/abs/2308.04079)
- Zip-NeRF reports aliasing/missing-content issues in grid-based NeRF without scale-aware treatment, and proposes anti-aliased grid-based reconstruction. It is an alternative research approach, not a Scaniverse benchmark. [Barron et al., Zip-NeRF](https://arxiv.org/abs/2304.06706)
- Niantic Spatial distinguishes reconstruction outputs (splats and meshes) from localization maps. [Niantic Spatial Capture](https://scaniverse.com/)
- SPZ stores splat data and coordinate metadata; its georeferencing extension carries a transform to a named CRS, but the library does not apply that transform automatically. [SPZ documentation](https://github.com/nianticlabs/spz)

### Inferences
- Candidate local baselines include COLMAP plus 3DGS, Nerfstudio/Splatfacto, and mesh-oriented LiDAR/photogrammetry. Their relative suitability/performance must be tested, not presumed.
- A splat viewer is not itself a navigable map. Test relocalization and obstacle/route geometry against independent ground truth; metric traversability may require mesh/point-cloud or localization outputs.
- Test glass, mirrors, glossy floors and moving/specular objects separately because inconsistent appearance across viewpoints is a plausible source of reconstruction errors; cited sources here do not establish Scaniverse-specific failure rates.

### Gaps
- No direct Scaniverse-vs-local-pipeline controlled benchmark found in the cited sources.
- No verified comparative performance claim for alternatives on mirrors/glass.

## What practical tests can fairly compare Scaniverse with a local pipeline?

### Takeaway
Use paired captures of the same indoor scene, hold acquisition and evaluation constant, and score appearance, geometry, pose and navigation separately. Repeat conditions and include failures; distinguish advertised outputs from undisclosed internal mechanisms.

### Cited Findings
- Niantic says mobile accuracy depends on capture conditions, sensors, coverage and processing, supporting controlled paired tests with those variables recorded. [Niantic Spatial Capture](https://scaniverse.com/)
- App listings distinguish cloud splat/mesh workflows from Classic on-device splat processing; evaluate those as separate arms. [Apple App Store](https://apps.apple.com/us/app/scaniverse-3d-scanner/id1541433223); [Google Play](https://play.google.com/store/apps/details?id=com.nianticlabs.scaniverse)
- The standard 3DGS method relies on calibrated views/sparse points, making pose/calibration quality a relevant variable in a local 3DGS baseline. [Kerbl et al.](https://arxiv.org/abs/2308.04079)

### Inferences
- Suggested protocol (not official Scaniverse guidance): mark a fixed route and camera height; compare same device where possible; include textured matte, low-texture, reflective, corridor and doorway segments. Repeat at least three times per condition and retain failed/partial runs.
- Record app/version, device, LiDAR on/off, duration, lighting, route, processing mode, export format, processing time, file size and cleanup. Use identical source footage for local and Scaniverse only if the product permits; otherwise flag modality as a confound.
- Geometry: compare surveyed control points/reference scan via aligned cloud distances, dimensions and completeness. Appearance: render held-out viewpoints and assess image error/artifacts. Pose: compare trajectory to motion-capture/known markers with ATE/RPE. Navigation: test doorway clearance, obstacle misses, route connectivity and relocalization at held-out positions.
- Report reflective subsets separately. Do not infer geometry accuracy from attractive splats or navigation readiness from a mesh export alone.

### Gaps
- Raw-frame/pose export availability may vary by Scaniverse workflow, so identical-input tests may not be possible.
- Appropriate reference system/tolerances depend on use case; these sources establish no universal threshold.
