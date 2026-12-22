# Scaniverse pipeline

## What is the current end-to-end Scaniverse workflow, and how does it differ from historic product versions?

### Takeaway
As of the current app listings (2026), Scaniverse is both a consumer mobile scanner and an account-based cloud/team capture and reconstruction product. Its legacy on-device workflow remains available alongside newer cloud projects, multi-user collaboration, web management, and VPS/SDK workflows; it is misleading to describe it as exclusively cloud-processed or exclusively local.

### Cited Findings
- The current Apple App Store listing describes a three-part workflow: capture with phone cameras and sensors; combine scans from multiple users/devices into one site project; process in cloud to Gaussian splats and meshes; export SPZ, PLY, GLB, FBX. It also describes in-app Niantic VPS 2.0 testing and NSDK 4.0 integration (Unity, Swift, Kotlin). Listing includes app compatibility iOS/iPadOS 16.6+, A12 Bionic or later. [Apple App Store](https://apps.apple.com/us/app/scaniverse-3d-scanner/id1541433223) (accessed 2026-11-26; current listing/version data)
- Current Android Play listing likewise describes capture/reconstruction/localization, cloud reconstruction, mobile-device camera/sensor capture, multi-user site projects, limited free cloud processing/collaboration and paid plans with increased processing, bigger teams, 360-camera scans and enterprise support. It explicitly says the classic experience still offers unlimited on-device Gaussian-splat capture and processing and several exports including SPZ. [Google Play listing](https://play.google.com/store/apps/details?id=com.nianticlabs.scaniverse) (accessed 2026-11-26; updated 2026-10-16)
- Apple version history documents product evolution: v3.3.0 (2024-08-20) improved splat quality and upgraded login; v4.0.1 (2024-09-06) introduced splats on a map and community sharing; v5.0.0/5.0.1 (May 2025) backend migration; v5.1.0 (2025-06-10) improved sky segmentation, initial camera pose, optional LiDAR disabling, warning for splat scans >180 sec, location tagging and uploads; v5.2.0 (2026-02-20) introduced enterprise business workflows; v5.2.7 (2026) added in-app export for cloud assets and redesigned capture flow, while preserving Classic. [Apple version history](https://apps.apple.com/us/app/scaniverse-3d-scanner/id1541433223)
- Current Niantic Spatial Capture product page distinguishes Scaniverse (self-service web/iOS/Android), on-demand capture (trained operators for complex sites), and bring-your-own-data (imagery/scans/telemetry). It says Scaniverse, field-platform data and archives feed a shared spatial pipeline. [Niantic Spatial Capture](https://scaniverse.com/)

### Inferences
- The app now has parallel consumer and enterprise modes: legacy local scanning is preserved, but the current managed project workflow is account/cloud-dependent. App-store text is publisher-authored and describes capabilities, not an independently validated service-level specification.

### Gaps
- Public sources do not specify exact project lifecycle states, upload protocol, processing queue times, or the detailed workflow controls available within the currently signed-in app/web portal.

## What does capture use, what guidance is provided, and what sensor/device constraints are known?

### Takeaway
The public description supports phone-camera-and-sensor capture, with LiDAR optional in the historic mobile workflow and 360° sources available on paid/team plans. Exact sensor fusion algorithms and universal device requirements (especially Android) are not disclosed; quality/accuracy is explicitly condition-dependent.

### Cited Findings
- App listings say the mobile capture works with device cameras and sensors and supports indoor/outdoor scenes from a room to warehouse; cloud workflow advertises combining multiple users/devices. [Apple App Store](https://apps.apple.com/us/app/scaniverse-3d-scanner/id1541433223); [Google Play](https://play.google.com/store/apps/details?id=com.nianticlabs.scaniverse)
- The 2025-06-10 iOS release notes mention an “Ignore Lidar” option and a notification that splat scans longer than 180 seconds risk processing failure. These are documented app guidance/features, not a universal hard maximum or guarantee. [Apple version history](https://apps.apple.com/us/app/scaniverse-3d-scanner/id1541433223)
- Apple lists iOS/iPadOS 16.6 and A12 Bionic minimum; its compatible device list begins at iPhone XS/XR and iPad models with A12-class chips. [Apple App Store](https://apps.apple.com/us/app/scaniverse-3d-scanner/id1541433223)
- Niantic Spatial’s Capture page says supported sources include iOS/Android, 360° cameras, drones, LiDAR, satellite imagery and other sensor datasets; it cautions that mobile accuracy varies with conditions and capture method, sensors, coverage and processing. Its on-demand service uses multi-sensor hardware for georeferenced, survey-grade enterprise results. [Capture page](https://scaniverse.com/)

### Inferences
- Scan guidance is partly live/in-app (store-described real-time scanning experience in historical user-facing copy) and includes explicit long-capture risk warning, but capture quality likely depends on coverage, motion and scene properties; those operating recommendations should not be presented as official Scaniverse guidance unless confirmed in product documentation.

### Gaps
- No primary public documentation found specifying required camera frame rate/resolution, IMU/ARKit/ARCore implementation, LiDAR model support, Android minimums/GPU matrix, capture distance, lighting/texture/reflectivity constraints, overlap targets, motion speed, or supported 360-camera models.
- Apple developer-published compatibility is precise for iOS; Android device constraints remain unspecified in the listing, despite a 2026 changelog addressing GPU/Vulkan crashes.

## How are splats and meshes processed, what are their use cases, and what is known about processing constraints?

### Takeaway
Scaniverse exposes Gaussian splats for visually immersive scene representation and meshes for geometry-centric simulation/collision use. It has on-device splat processing in Classic and cloud processing for newer collaborative workflows; the reconstruction engines, input requirements and exact mesh generation pipeline are proprietary/undocumented.

### Cited Findings
- Apple describes cloud processing that produces immersive Gaussian splats for planning/simulation and “precise meshes” for robotics simulation and collision geometry. Exports are SPZ, PLY, GLB and FBX. [Apple App Store](https://apps.apple.com/us/app/scaniverse-3d-scanner/id1541433223)
- Android listing expressly describes unlimited on-device Gaussian-splat capture and processing in Classic, while its new workflow offers cloud processing and restricted free cloud usage. [Google Play](https://play.google.com/store/apps/details?id=com.nianticlabs.scaniverse)
- Niantic Spatial Capture describes reconstruction outputs as splats and meshes; it presents splats/mesh as complementary outputs and lists SPZ, PLY, GLB and USDZ on its current corporate page. [Capture page](https://scaniverse.com/)
- The SPZ project is an open-source compressed Gaussian-splat format. Its README says SPZ is typically about 10× smaller than corresponding PLY with minimal visual difference; it documents compressed attribute streams and coordinate systems. [Niantic SPZ GitHub](https://github.com/nianticlabs/spz) (README accessed 2026-11-26)

### Inferences
- Splats prioritize view-dependent visual appearance; mesh outputs support geometry-aware downstream tasks (e.g. collision). This distinction is consistent with Niantic’s stated applications but is not a complete comparison of fidelity, completeness or measurement accuracy.
- App-store “precise meshes” is a product claim; no accuracy figures, benchmark method or validation protocol are provided there.

### Gaps
- Proprietary/undisclosed: whether splats are trained from video, frames, poses or intermediate reconstructions; neural architecture/training; mesh extraction and texturing process; local-vs-cloud quality parity; reconstruction time/limits; accepted upload data formats for BYOD; and quantitative accuracy/resolution benchmarks.

## What can be exported, and what cloud/device/account constraints apply?

### Takeaway
Current advertised outputs include SPZ/PLY splats and GLB/FBX meshes in app listings, with Niantic’s corporate capture page also advertising USDZ. SPZ is openly specified and compressed, but export availability varies by workflow and release; free-tier cloud processing and collaboration are limited, while Classic local splat processing remains unlimited per the Android listing.

### Cited Findings
- Current Apple and Google Play descriptions advertise SPZ, PLY, GLB and FBX export. Apple release history specifically says a 2026 update enabled exporting cloud-generated assets from the app and mentions USDZ as an export. [Apple App Store](https://apps.apple.com/us/app/scaniverse-3d-scanner/id1541433223); [Google Play](https://play.google.com/store/apps/details?id=com.nianticlabs.scaniverse)
- Niantic Spatial’s corporate Capture page advertises splat exports SPZ/PLY and mesh exports GLB/USDZ; it claims SPZ reduces file size by about 90% compared with PLY. [Capture page](https://scaniverse.com/)
- SPZ is open source under MIT; repository documents a current v4 Zstandard format, legacy v1–v3 gzip reader compatibility, coordinate-system metadata and georeferencing extension support. The repository explains the ~10× size claim relative to PLY. [SPZ README](https://github.com/nianticlabs/spz)
- The current Google Play listing says free tier is for personal scanning/testing and has limited cloud processing and multi-user collaboration; paid plans unlock more processing, larger teams, 360° camera scans and enterprise support. [Google Play](https://play.google.com/store/apps/details?id=com.nianticlabs.scaniverse)
- Niantic Spatial says enterprise data is “private by default,” processed/stored only for the organization. [Capture page](https://scaniverse.com/)

### Inferences
- USDZ appearing in corporate/app release text but not the general App Store export list likely reflects workflow- and asset-specific availability rather than a contradiction; exact export matrix should be verified in-app.

### Gaps
- No public current plan pricing, quotas, maximum project/scan sizes, upload bandwidth requirements, retention/deletion policy details by tier, offline/cloud handoff details, or per-export availability matrix found.
- A “private by default” enterprise statement does not establish consumer sharing defaults or technical security architecture.

## Sources and caveats

### Takeaway
The best available current sources are app-store listings/version histories and Niantic Spatial’s own Capture page; these are strong evidence for advertised public capabilities but are marketing/product descriptions, not technical manuals. SPZ’s source repository is the strongest technical primary reference for that one output format.

### Cited Findings
- Niantic’s legacy Scaniverse pages and older product copy remain indexed/linked, but current corporate web experience now frames Scaniverse within Niantic Spatial’s enterprise Capture offering. [Scaniverse sign-in](https://scaniverse.nianticspatial.com/signin); [Niantic Spatial Capture](https://scaniverse.com/)
- Apple version history provides dated release chronology; the accessible listing reports current app requirements and version 5.2.9 dated 2026-10-19. [Apple App Store](https://apps.apple.com/us/app/scaniverse-3d-scanner/id1541433223)
- Google Play current listing carries updated date 2026-10-16 and Android GPU stability notes. [Google Play](https://play.google.com/store/apps/details?id=com.nianticlabs.scaniverse)

### Inferences
- Company/product language may evolve rapidly: “Scaniverse” labels both the classic free mobile scanner and a newer account/team/cloud capture workflow. When comparing projects, distinguish those surfaces and date every claimed capability.

### Gaps
- Direct access to some linked legacy FAQ/product subpages was unavailable (404 at the old scaniverse.com FAQ/product URLs during this research). No signed-in app account or enterprise account was used to inspect live product UI.
