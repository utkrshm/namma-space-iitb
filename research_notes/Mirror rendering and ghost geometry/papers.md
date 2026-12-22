# Mirror-aware 3D reconstruction, reflection rendering, and ghost geometry

## Which published methods address mirrors and reflections?

### Takeaway
Planar mirrors admit efficient two-pass rendering via a reflected scene or reflected camera, whereas ray-traced NeRFs handle more general reflection paths at greater cost. Transparent glass needs a transmission–reflection model rather than an opaque mirror mask.

### Cited Findings
- **MirrorGaussian** (ECCV 2024): reflect Gaussian positions, orientations and viewing directions across a learned plane, rasterize physical and mirrored scenes, and blend using a learned 3D mirror label. It takes calibrated multiview images, mirror masks and an SfM cloud; a RANSAC fit to the mirror border initializes the plane, followed by staged plane and Gaussian optimization. Its paper states masks are required and whole-frame double rendering costs speed. The project page links the paper and demonstrations; no code link was found on the inspected project page, so release status is unconfirmed. — [paper](https://arxiv.org/html/2405.11921); [project](https://mirror-gaussian.github.io/).
- **Gaussian Splatting in Mirrors / GSIM** (BMVC 2024): obtains a planar mirror from rendered depth and normals, renders the same scene from a reflected virtual camera, and optimizes its pose/plane progressively. During the camera-refinement phase it freezes Gaussians to prevent duplicate geometry fitting a bad plane. SAM masks and COLMAP poses are used. Its authors provide [code](https://github.com/rzhevcherkasy/BMVC24-GSIM). — [paper](https://arxiv.org/html/2410.01614).
- **Mirror-3DGS** (VCIP 2024): incorporates mirror attributes and a mirrored camera viewpoint; GSIM characterizes it as requiring mirror-specific depth supervision. Check its own implementation details before adopting. — [paper](https://arxiv.org/abs/2404.01168); [GSIM comparison](https://arxiv.org/html/2410.01614).
- **TR-Gaussians** (November 2025 preprint): handles planar glass transmission and reflection with learnable planes, reflected Gaussians, a Fresnel-based view-dependent blend and Gaussian mirror/glass masks; supports multiple planes through multipass rendering. Initialization uses 5–10 SAM-assisted masks and 1,000 sampled plane points; optimization uses depth-variance and gradient-conflict losses plus opacity perturbation. The inspected paper did not identify an official code link, so availability remains unverified. — [paper](https://arxiv.org/html/2511.13009).
- **Mirror-NeRF** uses estimated surface normals, reflected rays and reflection probability; **TraM-NeRF** also traces reflection rays; **MS-NeRF** uses multiple feature subspaces and a gating network rather than one physically shared scene. These are materially different ways of modeling reflected light and need not imply equivalent editable geometry. — [MirrorGaussian related work](https://arxiv.org/html/2405.11921); [GSIM discussion](https://arxiv.org/html/2410.01614).
- **ReflectiveGS** (September 2025 preprint) uses reflected content as supplementary object views via plane fitting, symmetry mapping, and joint consistency loss. Its MirrorScene3D contains five real object-centric scenes, 1,256 images and manually annotated masks, with mirror-removed capture to evaluate previously occluded views. The authors report complex objects and plane errors remain difficult; no official code was verified. — [paper](https://arxiv.org/html/2509.18956).
- A 2026 preprint, accepted for WACV 2027, uses a calibrated first-surface mirror and segmentation-free mirror-aware 3DGS in a specialized macro capture pipeline on nine mounted butterfly specimens. This is a controlled capture design, not evidence of general-purpose indoor robustness. — [paper](https://arxiv.org/abs/2606.31679).

### Inferences
- For a single planar opaque mirror, a virtual-camera pass is an implementable baseline; choose reflected-Gaussian rendering when integration with Gaussian editing is more convenient. Glass needs a separate transmitted component and depth-aware occlusion.
- Reflected observations can help recover real surfaces if camera poses and mirror plane are sufficiently accurate; simply discarding all mirror pixels cannot exploit that information.

### Gaps
- Search was limited to accessible search engines and targeted arXiv queries; this is a representative literature review through 24 November 2026, not an exhaustive ranking or proof that no newer method exists. Independently verify repository status and license before use.

## What quantitative results and failure modes are actually supported?

### Takeaway
Reported gains are scene- and protocol-dependent, and image-quality metrics alone do not establish clean physical geometry. Results include counterexamples in complex scenes and unequal image resolutions in some NeRF comparisons.

### Cited Findings
- MirrorGaussian's four real-scene comparison reports Coffee-House 26.66 dB PSNR versus vanilla 3DGS 25.83 dB, and Meeting-Room 30.63 versus 28.82 dB. On a V100 at 1.6 megapixels the four-scene average rendering speeds are 155 versus 271 FPS, and training times 1h08m versus 47m. MS-NeRF reaches 31.09 dB versus MirrorGaussian 30.63 on Meeting-Room, so it is not uniformly better. Mirror-NeRF used 480-pixel width rather than the higher resolution used by other methods. — [MirrorGaussian Table 1 and protocol](https://arxiv.org/html/2405.11921#S5).
- GSIM on the Mirror-NeRF real dataset reports 24.19 dB / 0.759 SSIM / 0.234 LPIPS versus vanilla 3DGS 23.39 / 0.715 / 0.268; Mirror-NeRF reports 25.31 / 0.789 / 0.082. Its table reports 128.22 FPS for GSIM and 0.71 for Mirror-NeRF, measured on RTX 4090. On its own Work Space scene GSIM falls to 24.89 dB versus 26.88 for 3DGS, attributed to poor plane estimation in clutter; Corridor improves 25.90 to 29.14 dB. These are author-reported results on specific settings, not a universal GPU speed ratio. — [GSIM Tables 1–2](https://arxiv.org/html/2410.01614#S3).
- TR-Gaussians reports six-scene RTR average PSNR 31.21 dB versus 30.16 for 3DGS and 32.10 versus 31.73 for their respective MCMC variants, at 960×720. Its Mirror-NeRF baseline is instead evaluated at 480×360, limiting direct comparability on that dataset. — [TR-Gaussians experiments](https://arxiv.org/html/2511.13009#S4).
- ReflectiveGS claims faster training in its abstract, but its Table 2 shows vanilla 3DGS trains in 12–29 minutes while ReflectiveGS takes 41–58 minutes on RTX 3090. It also does not win all per-scene LPIPS values: Cup is 0.38 versus vanilla 0.33. Its Table 4 full-model values differ from Table 2 and its 'consistently best' ablation claim is contradicted by individual entries. Use per-table results cautiously. — [ReflectiveGS results](https://arxiv.org/html/2509.18956#S5).
- Poorly constrained reflected content creates virtual-space floaters and geometry that may look acceptable from frontal views but conflict with views behind a mirror. ReflectiveGS reports a 5% plane-parameter perturbation creates visible ghosting in its own experiment; the paper does not establish a universal error threshold. — [MirrorGaussian](https://arxiv.org/html/2405.11921#S5); [ReflectiveGS](https://arxiv.org/html/2509.18956#S5).

### Inferences
- Evaluate held-out views separately for mirror interiors, boundaries and non-mirror scene; additionally inspect depth, ghost splats and a physical-space point cloud, particularly from viewpoints behind the surface. PSNR alone may reward a convincing virtual room that is geometrically wrong.
- Benchmark reproduction should fix resolution, masks, train/test split, GPU, training steps, scene count, renderer and metric implementation. Do not compare FPS or dB across these different papers as though measured under one protocol.

### Gaps
- The inspected papers do not provide a common, independent, standardized ghost-geometry removal metric across methods. No verified result demonstrates all mirrors, multiple bounces, curved mirrors and moving objects are solved together.

## How should a practical project suppress virtual geometry and render mirrors?

### Takeaway
Maintain one real-space model and explain mirror pixels via a calibrated, bounded reflection pass; fit and refine the plane with explicit masks and check 3D outputs. A blanket behind-plane deletion is unsafe where real geometry can exist there.

### Cited Findings
- For plane n·x+b=0, a point reflects as x'=x−2(n·x+b)n/||n||²; MirrorGaussian reflects only points in front of the plane, transforms Gaussian orientation and view-dependent color, and composes through a learned visible mirror mask. Its border-based RANSAC fit and subsequent plane optimization show both initialization and refinement matter. — [MirrorGaussian method](https://arxiv.org/html/2405.11921#S4).
- GSIM replaces mirror training pixels by a constant during plane prediction, uses depth smoothness and normal consistency, then freezes Gaussian attributes while refining the virtual camera, before final joint scene fitting. Its ablation on synthetic Office reports 37.30 dB for full model, 30.79 without camera optimization, and 31.30 with simultaneous camera and Gaussian optimization. — [GSIM method and ablations](https://arxiv.org/html/2410.01614#S2).
- TR-Gaussians targets glass ghosting with reflection-region depth variance, gradient conflict, staged optimization and periodic opacity noise. It supervises a learned surface mask and handles foreground occlusions rather than treating the whole infinite plane as reflective. — [TR-Gaussians method](https://arxiv.org/html/2511.13009#S3).
- The cited literature documents fixed-view, static captures and planar models with human-assisted masks; GSIM's clutter failure shows plane inference cannot be assumed reliable. — [GSIM](https://arxiv.org/html/2410.01614#S3); [MirrorGaussian](https://arxiv.org/html/2405.11921#S6).

### Inferences
- Practical experiment order: (1) verify camera poses on non-reflective features and obtain multi-view mirror masks; (2) estimate a finite plane from reliable mirror frame/depth and inspect reprojection across views; (3) train a non-mirror physical scene, excluding or properly routing mirror photometric loss; (4) render a reflected camera or reflected splats and composite only visible mirror pixels with foreground depth handling; (5) refine plane, ideally holding scene fixed initially, and then optimize scene; (6) inspect geometry and held-out views before exporting.
- If reflected-only surfaces matter, route reflected losses into real-space geometry after plane calibration; if only clean geometry matters, masking mirror observations may be a simpler baseline but loses that information. For glass, use decomposition rather than deleting all geometry behind it.
- A naive viewer that reads only a PLY of physical Gaussians cannot reproduce explicit mirror compositing without retaining plane/mask metadata and a compatible renderer; verify export and target viewer support before selecting an approach.

### Gaps
- The target project's capture rig, scene constraints, renderer, hardware and deliverable format were not supplied, so integration cost and a method recommendation cannot be established conclusively. No implementation was run or independently benchmarked.
