# Niantic Spatial and Scaniverse context

## Corporate chronology and product boundaries

### Takeaway
Niantic Spatial became a separate company on 29 May 2025 as Niantic's games business was sold to Scopely; it inherited Niantic's spatial platform and research lineage, not a publicly documented, fully specified Scaniverse algorithm. Distinguish Scaniverse's documented capture/product workflow from Niantic research papers and from current corporate claims about the Large Geospatial Model (LGM).

### Cited Findings
- Niantic Spatial's dated launch announcement says it began 29 May 2025, after the games sale to Scopely closed that week, with $250m funding. It describes the initial platform as VPS, 3D scanning/visualization with Gaussian Splatting, and developer SDKs; it claims the LGM was built on 30bn+ posed images from millions of places. These are company-reported claims, not independently audited data. [Day One for Niantic Spatial, 2025-05-29](https://nianticspatial.com/blog/niantic-spatial-day-one)
- The company's own historical timeline places Keyhole (founded 2001, acquired by Google 2004), Niantic Labs incubation at Google in 2011, Niantic spinout in 2015, VPS launch in 2022, and Niantic Spatial formation in 2025. [About Niantic Spatial](https://nianticspatial.com/about)
- Niantic Spatial's launch statement describes enterprise deployments / proofs of concept across logistics, real estate, manufacturing, entertainment, and federal customers, without naming deployments or supplying performance results in that announcement. [Day One](https://nianticspatial.com/blog/niantic-spatial-day-one)
- On 7 April 2026, Niantic Spatial described Scaniverse business as a web+mobile capture/upload/processing and review platform; inputs include ordinary phones and off-the-shelf 360 cameras, with generated VPS maps, meshes and Gaussian splats. The post says several users' scans can be cloud-fused into a unified model and on-device VPS previews can be tested in the field. [Mapping the World For Machines with Scaniverse, 2026-04-07](https://nianticspatial.com/blog/scaniverse)
- The same 2026 post states mobile scanning is suitable for rooms/smaller spaces up to about 500 m² and recommends 360° cameras for large areas. It says mesh export is FBX and splat export PLY or SPZ. [Scaniverse launch post](https://nianticspatial.com/blog/scaniverse)
- Niantic Spatial's 2026 product description separates capture/reconstruction from localization: VPS 2.0 is described as global 3DoF positioning that augments/corrects GPS where locations are not mapped, plus centimeter-near 6DoF localization in Scaniverse-mapped places. These are vendor-stated capabilities; public evidence here does not establish independent test conditions or universal accuracy. [Scaniverse launch post](https://nianticspatial.com/blog/scaniverse)
- Company historical timeline says Niantic launched VPS in 2022 and Scaniverse/VPS 2.0 in 2026; the 2026 enterprise launch should not be mistaken for the first availability of Scaniverse as a consumer app. [About](https://nianticspatial.com/about); [Scaniverse launch post](https://nianticspatial.com/blog/scaniverse)

### Inferences
- Scaniverse business appears to be a product/workflow integration of capture, cloud processing, reconstruction assets and location maps; the published information does not reveal the underlying production algorithms, model weights, compute architecture, data cleaning, or quality-control implementation.
- A pipeline comparison should treat splat generation, metric mesh reconstruction, VPS map generation and camera localization as related but distinct outputs/tasks. One should not infer that an algorithm in a Niantic-authored paper is the Scaniverse backend absent explicit attribution.

### Gaps
- No reviewed primary source gives technical internals sufficient to reproduce Scaniverse's deployed capture-to-splat or VPS pipeline, nor does the 2026 launch post explicitly identify which papers or models power each stage.
- No independent benchmark was found here validating the stated centimeter accuracy, global coverage, collection size, or cloud fusion behavior.

## Most relevant research and open tools

### Takeaway
Niantic's strongest publicly verifiable contributions relevant to a Scaniverse-adjacent stack are open research implementations for multi-view depth, scene-coordinate relocalization, depth/geometry-guided reconstruction, and mobile-friendly scanning guidance. These are useful candidate components and baselines, not proof of production Scaniverse implementation.

### Cited Findings
- **MVSAnywhere (CVPR 2025)** presents a general-purpose zero-shot multi-view stereo architecture for diverse indoor/outdoor domains and broad depth ranges. It combines mono and multi-view cues with an adaptive cost volume; the authors report state-of-the-art zero-shot results on Robust Multi-View Depth Benchmark. Its project page links paper and code. It predicts depth at input camera pose scale and shows depth use for TSDF mesh fusion and 3D Gaussian Splatting regularization. [Paper/project](https://nianticlabs.github.io/mvsanywhere/); [code](https://github.com/nianticlabs/mvsanywhere)
- **ACE (CVPR 2023)** is an accelerated coordinate encoding method for training scene-specific relocalizers in minutes from RGB images and poses; relevant to creating location-specific visual maps. [Project/code](https://nianticlabs.github.io/ace/); [repository](https://github.com/nianticlabs/ace)
- **ACE-G (ICCV 2025)** separates a generic scene-agnostic coordinate regressor from scene-specific map codes and pretrains across tens of thousands of scenes to improve generalization to query views/conditions. New-scene mapping optimizes map codes; localization uses predicted 2D–3D correspondences, uncertainty filtering and robust PnP. The project links source code and paper. [Project/paper/code](https://nianticspatial.github.io/ace-g/)
- **Scene Coordinate Reconstruction (ACEZero; ECCV 2024)** poses image collections through incremental learning of a relocalizer; a potentially relevant way to jointly bootstrap map representations and poses. [Project](https://nianticlabs.github.io/acezero/)
- **DoubleTake (ECCV 2024)** is geometry-guided depth estimation / multi-view reconstruction work, valuable as a comparison for scene reconstruction pipelines. [Project](https://nianticlabs.github.io/doubletake/)
- **SimpleRecon (ECCV 2022)** studies 3D reconstruction without 3D convolutions and provides open project materials; a relevant learned multi-view reconstruction baseline. [Project](https://nianticlabs.github.io/simplerecon/)
- **Don't Look Now (CHI 2024)** studies audio/haptic guidance for 3D landmark scanning, a human-in-the-loop capture quality and coverage consideration rather than a reconstruction algorithm. [Project](https://nianticlabs.github.io/dont-look-now/)
- **Monodepth2 (ICCV 2019)** is a reference PyTorch implementation of self-supervised monocular depth estimation and provides weights/code. Its repo explicitly limits use to non-commercial use, so licensing must be reviewed before reuse. [Repository](https://github.com/nianticlabs/monodepth2); [paper](https://arxiv.org/abs/1806.01260)
- Niantic Spatial's research index organizes work across reconstruction, visual localization, scene understanding and spatial interfaces. It lists the above papers and links public projects/repos; the index is useful discovery but does not assert Scaniverse product implementation. [Research and publications](https://nianticspatial.com/research)
- **SPZ** is explicitly identified by Niantic Spatial as its open-source Gaussian-splat format; Scaniverse says it exports SPZ/PLY. [Scaniverse launch post](https://nianticspatial.com/blog/scaniverse); [SPZ repository](https://github.com/nianticlabs/spz)
- Niantic Spatial's public GitHub organization hosts research code such as ACE-G, Cross-View Splatter and Scene Coordinate Reconstruction Priors; separate NSDK sample/library repositories are developer integration resources rather than a public disclosure of Scaniverse internals. [Niantic Spatial GitHub organization](https://github.com/nianticspatial)

### Inferences
- For an independent Scaniverse-like prototype, a plausible public research chain is image/pose acquisition and SfM, multi-view depth (MVSAnywhere), geometry fusion into mesh, splat fitting/regularization, and scene-coordinate visual relocalization (ACE/ACE-G). This is a synthesis of compatible public research areas, not a claim about Niantic's actual product pipeline.
- MVSAnywhere is especially pertinent where metric geometry and splat quality matter: its published examples explicitly apply predicted depth to TSDF fusion and Gaussian-splat regularization. Results still depend on camera pose quality, scene texture, view coverage, and dataset domain.
- ACE-G and ACE address localization/map learning rather than generic global VPS. The company's 2026 global VPS 2.0 description may combine multiple components, but the reviewed public material does not map it directly to these papers.

### Gaps
- I did not verify a public, currently maintained implementation of Scaniverse's core reconstruction backend or exact SPZ implementation location; the guessed `nianticspatial/spz` URL returned 404. The company identifies SPZ as open source, but repository URL should be verified through the official repository list or format documentation before citing it.
- Public research papers usually report benchmark results, not mobile on-device runtime, battery, thermal, memory, or camera-trajectory constraints for Scaniverse.
- No public paper reviewed establishes a direct relationship between MVSAnywhere, ACE/ACE-G, or other research code and Scaniverse production systems.

## Related open research landscape and practical comparisons

### Takeaway
For project comparisons, separate the reconstruction representation (mesh, NeRF, Gaussian splats), depth/pose estimation, tracking/localization and scalable processing. Niantic's open research is strongest in depth and visual relocalization; other mature open projects supply complementary SLAM, SfM and 3DGS tooling.

### Cited Findings
- **3D Gaussian Splatting** introduced explicit anisotropic Gaussian primitives optimized from calibrated images for real-time radiance-field rendering; original authors publish code. This is the foundational reference for splat reconstruction, but not a mobile capture workflow by itself. [SIGGRAPH 2023 paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/); [official code](https://github.com/graphdeco-inria/gaussian-splatting)
- **COLMAP** is an open SfM and multi-view stereo pipeline commonly used for camera pose recovery and dense reconstruction; useful as a component or baseline before depth/mesh/splat processing. [COLMAP documentation](https://colmap.github.io/); [source](https://github.com/colmap/colmap)
- **ORB-SLAM3** is an open visual, visual-inertial and multi-map SLAM system for monocular/stereo/RGB-D camera tracking; it is a tracking/SLAM comparator, not a complete high-fidelity scene capture product. [Paper](https://arxiv.org/abs/2007.11898); [code](https://github.com/UZ-SLAMLab/ORB_SLAM3)
- **OpenVINS** is an open visual-inertial estimator, offering a useful mobile-camera/IMU pose-estimation comparator. [Project](https://github.com/rpng/open_vins)
- **Nerfstudio** provides an open modular framework for NeRF research and reconstruction workflows. [Documentation](https://docs.nerf.studio/); [code](https://github.com/nerfstudio-project/nerfstudio)
- **Mobile-GS** is a published mobile-oriented 3D Gaussian Splatting research implementation focused on mobile rendering constraints; it concerns rendering rather than proving efficient mobile capture/optimization. [Project/code](https://github.com/huzi96/Mobile-GS)
- Niantic Spatial's 2026 company post says Scaniverse combines phone and 360° capture; processes mesh/splat/location-map outputs in web/mobile workflows; fuses multi-contributor scans in cloud; supports exports and simulator use. This presents a scalable product workflow but does not disclose specific distributed processing infrastructure or algorithms. [Scaniverse launch post](https://nianticspatial.com/blog/scaniverse)

### Inferences
- A fair pipeline benchmark should record outputs and intermediate artifacts separately: camera trajectory/pose error, depth metrics, mesh geometric accuracy/completeness, novel-view rendering quality, map/localization error and processing time/resource cost. Visual fidelity alone cannot establish metric accuracy or VPS suitability.
- For mobile use, tracking and capture guidance are often at least as important as the reconstruction network: camera motion, overlap, blur, exposure changes and pose drift affect downstream depth fusion and splat quality. This is general pipeline reasoning, not a Scaniverse implementation disclosure.

### Gaps
- This is a curated, not exhaustive, open-tool survey; selection favors direct relevance to mobile reconstruction, depth, localization and 3D representation.
- Repository activity, supported devices, licenses and current reproducibility need project-by-project verification before implementation. Some research code (e.g. Monodepth2) is explicitly non-commercial.
- The Scaniverse app's current consumer processing behavior versus the 2026 business product is not fully specified in the cited launch post; it says existing consumer experience remains unchanged while the business workflows add cloud projects and collaborative fusion.
