# Dynamic 4D Gaussian Splatting, Object Motion, and Physics Interaction

## How recent work differs: capture, deformation, and simulation

### Takeaway
“Dynamic 4DGS” usually reconstructs captured temporal appearance (what moved in the input video), not an editable, physically predictive object model. The narrower newer line couples Gaussian render representations to simulators or motion controllers; these projects should not be conflated with simply translating a segmented static Gaussian object.

### Cited Findings
- 4D Gaussian methods have a range of modeling assumptions; PhysGaia explicitly evaluates methods on physics-rich multi-body cases and notes the prevalence of rigid-body assumptions. Its dataset uses material-specific solvers and provides trajectories and physical parameters, supporting evaluation beyond novel-view image quality. [PhysGaia paper, CVPR 2026](https://arxiv.org/abs/2506.02794); [project](http://cvlab.snu.ac.kr/research/PhysGaia); [dataset](https://huggingface.co/datasets/mijeongkim/PhysGaia/tree/main)
- HOIGS reconstructs captured human-object interaction rather than synthesizing new physical actions: it combines HexPlane human deformation and Cubic Hermite Spline object deformation through cross-attention, targeting interdependent motions, occlusion, contact, and manipulation. [HOIGS paper](https://arxiv.org/abs/2604.04016)
- Interaction-Aware 4DGS for hand-object reconstruction uses object-prior-free dynamic Gaussian fields, interaction-aware parameters, and a staged dynamic-region/background optimization. Its stated contribution includes regularization for smooth transitions, physical interaction realism, and coherent lighting; these are reconstruction constraints, not a general-purpose force/contact solver. [Paper](https://arxiv.org/abs/2511.14540)
- HoliGS models long monocular videos as static background plus time-varying objects, with global rigid transforms, skeleton-driven articulation, and subtle non-rigid flow-based deformation. This is a hierarchical captured-motion reconstruction method, not free manipulation with collision responses. [Paper](https://arxiv.org/abs/2506.19291)
- Topo-4DGS (2026) explicitly addresses fixed-representation limits during fission, fusion, opening, and closing by independently transforming parts and activating/deactivating Gaussians as surfaces appear, disappear, or separate. This is particularly relevant to occlusion/disocclusion and topological change; source says code/data are forthcoming, not yet released. [Paper and project link](https://arxiv.org/abs/2611.16012)
- Scaniverse is a Niantic product and its Gaussian Splatting feature is a capture/view/edit workflow for scene splats; moving an object after capture is static-scene editing, not captured temporal motion or physics. Niantic describes Scaniverse capture and editing in product materials; do not attribute unrelated academic work to Niantic. [Scaniverse product page](https://scaniverse.com/); [Niantic Spatial Scaniverse announcement](https://nianticspatial.com/)

### Inferences
- A dynamic reconstruction can show the object at successive observed times and render unseen viewpoints, but that alone does not infer mass, collision geometry, friction, elasticity, or a plausible response to a new user-applied force.
- “Object moved” can mean at least three distinct things: translating a static segmented splat; replaying motion observed in a video; or simulating a new interaction. Project comparisons must state which is demonstrated.

### Gaps
- Product-specific public documentation may not disclose the internal implementation or license of Scaniverse’s splat editing/export capabilities; verify current app terms and features separately before claiming detailed capabilities.

## Representative physics-coupled / interactive projects (2025–2026)

### Takeaway
The clearest distinction from passive reconstruction is explicit dynamics: PhysTalk drives Gaussian attributes through simulation proxies; Real2Sim couples temporally continuous Gaussians with differentiable MPM; PhyGenHOI couples generated human motion to MPM-simulated objects. These are promising but recent research systems, and their abstracts do not establish robust general-purpose physical accuracy or production-ready editing.

### Cited Findings
- **PhysTalk (2025; independent academic authors)** takes a static 3DGS scene and maps text prompts to executable LLM-generated code that changes Gaussian parameters using lightweight proxies and particle dynamics. It claims real-time, train-free, collision-aware interactive 4D animation without mesh extraction. It therefore creates motion in a previously static scene rather than capturing the scene’s temporal movement. The arXiv record licenses the paper CC BY-NC-SA 4.0; that is not necessarily the software license. [Paper](https://arxiv.org/abs/2512.24986)
- **Real2Sim (2026; authors Huang, Azfar, Shi, Ke)** combines 4DGS and a differentiable Material Point Method solver, reconstructs dynamic driving scenes as temporally continuous Gaussians, supports instance-level editing, and simulates object-object/environment interactions including collisions and post-impact trajectories. Abstract identifies Waymo Open Dataset evaluation. Public arXiv record gives only its non-exclusive distribution license for the manuscript; no code/license claim established here. [Paper](https://arxiv.org/abs/2605.13591)
- **PhyGenHOI (2026; Benishu, Fiebelman, Benaim)** begins with static 3D human/object Gaussian representations, generates human motion using a motion diffusion model, and simulates objects with MPM. Windowed attraction synchronizes contact, contact-driven re-simulation transfers momentum, and masked video score-distillation improves contact fidelity. This is generated interaction, not a reconstruction of captured motion. [Paper and project page](https://arxiv.org/abs/2605.30268); [project](https://omerbenishu.github.io/PhyGenHOI/)
- **NGFF (2026)** integrates 3D Gaussian perception with a learned force-field physics model to generate interactive physically realistic 4D video from multi-view RGB; authors report two orders of magnitude speedup over prior Gaussian simulators and introduce GSCollision. These are paper claims, not independently verified system benchmarks. [Paper](https://arxiv.org/abs/2602.00148)
- **DynamicTree (2025)** targets interactive real-tree response: predicts mesh motion from a sparse voxel spectrum, then binds/deforms Gaussians; modal analysis supports external-force response. It trains on synthetic 4DTree (8,786 animated meshes, 100 frames each). This is deformable object dynamics, not rigid object repositioning, and demonstrates a domain-specific learned simulator. [Paper and project](https://arxiv.org/abs/2510.22213); [project page](https://dynamictree-dev.github.io/DynamicTree.github.io/)
- **ExoGS (2026)** is a real-to-sim-to-real manipulation data pipeline, not a novel general splat physics engine: captures human demonstrations with a passive robot-isomorphic exoskeleton and synchronized RGB; reconstructs robot, objects, environment as editable 3DGS assets for replay and augmentation. Authors report millimeter-level kinematic accuracy and released code/hardware. [Paper](https://arxiv.org/abs/2601.18629); [GitHub](https://github.com/zaixiabalala/ExoGS)

### Inferences
- Pipelines divide into (a) captured temporal reconstruction (video → dynamic field → render observed motion), (b) editing (segment/transform object → render changed arrangement), and (c) simulation (recover/assign physical state → dynamics solver → update/render Gaussians). Only (c) supports meaningful novel contact response, and often requires proxies, particles, MPM or an auxiliary mesh/structure.
- Real-time claims are not interchangeable: real-time rasterization of a trained 4D model differs from real-time capture optimization, real-time simulation, and interactive authoring. PhysTalk explicitly claims real-time interaction; several reconstruction methods claim real-time rendering only.

### Gaps
- Detailed implementation benchmarks, hardware, and software licenses are not uniformly exposed by arXiv abstracts. Confirm repository license files and project-page methodology before recommending commercial reuse.
- Public papers do not establish faithful relighting or physically correct cast-shadow changes for every method. Report those as limitations/gaps unless the paper specifically measures them.

## Occlusion, disocclusion, shadows, deformability, and limits

### Takeaway
Gaussian rendering makes novel-view display fast, but it is not automatically a complete surface model. Occlusion reveals unseen geometry; disocclusion, topology changes, and shadows can expose missing observations or weak geometry. Dynamic models address correspondence/deformation to varying degrees; force-based simulation adds dynamics, but still depends on physical parameters and contact representations.

### Cited Findings
- PhysGaia provides ground-truth 3D particle trajectories and material physical parameters across collisions and liquid, gas, textile, and rheological materials, precisely because standard image-based dynamic reconstruction alone does not evaluate physical consistency. [PhysGaia](https://arxiv.org/abs/2506.02794)
- Topo-4DGS states that fixed representations struggle with splitting/merging or revealing surfaces and responds by changing Gaussian support over time. This directly identifies a disocclusion/topology challenge beyond merely warping persistent splats. [Topo-4DGS](https://arxiv.org/abs/2611.16012)
- HOIGS explicitly treats occlusion and contact through interaction-dependent deformation features; its task is reconstruction from interaction sequences. [HOIGS](https://arxiv.org/abs/2604.04016)
- Real2Sim reports object-environment/object-object interaction through differentiable MPM, which is materially different from moving a static Gaussian cluster by a rigid transform. [Real2Sim](https://arxiv.org/abs/2605.13591)
- PhysTalk avoids time-consuming mesh extraction by connecting Gaussian attributes directly to a simulator through lightweight proxies and particle dynamics. The abstract does not specify how proxies are generated or how shadow relighting is handled. [PhysTalk](https://arxiv.org/abs/2512.24986)

### Inferences
- A segmented object translated in a static splat can leave a “hole” in the background because the removed object previously occluded that surface. A plausible fill needs alternate views, inpainting, or a reconstructed background; moving the splat alone cannot recover hidden content.
- Physically plausible shadows require lighting and receiving-surface consistency. Most Gaussian novel-view reconstruction losses supervise rendered appearance, but should not be assumed to provide a dynamic illumination/shadow transport model.
- Deformability is not one category: articulated skeleton warp, non-rigid deformation field, mesh deformation with Gaussian binding, and continuum/particle simulation provide different guarantees and costs.

### Gaps
- The cited abstracts do not provide consistent quantitative comparisons of disocclusion completion, cast-shadow fidelity, contact accuracy, or material parameter recovery across methods. PhysGaia is a useful benchmark resource, but comparison requires its full paper and released evaluation pipeline.

## Niantic attribution, capture inputs, real-time status, and license checks

### Takeaway
Keep the commercial Scaniverse product separate from independent university research. Niantic/Niantic Spatial’s capture-and-edit product lineage does not make academic dynamic 4DGS methods “Niantic projects”; papers should be described by their listed authors and affiliations, and app functionality should be supported by product sources.

### Cited Findings
- PhysTalk lists five named authors and is a research paper on prompt-driven physics animation from an input 3DGS scene; its abstract makes no Niantic affiliation claim. [arXiv record](https://arxiv.org/abs/2512.24986)
- PhysGaia lists authors from its academic research group and is a benchmark/dataset paper, not Scaniverse. Its paper license is CC BY-NC-ND 4.0; this applies to the paper and does not by itself establish dataset/software license. [arXiv record](https://arxiv.org/abs/2506.02794)
- Real2Sim lists four authors and tests on Waymo data; no Niantic claim appears in its arXiv record. [arXiv record](https://arxiv.org/abs/2605.13591)
- Scaniverse is the Niantic-branded application/product; its first-party site is the appropriate source for current app capability and terms. [Scaniverse](https://scaniverse.com/)

### Inferences
- Product affiliation should be assigned from explicit company statements or author affiliations, not thematic similarity or use of a scanning app. The papers above are cited as independent research unless a paper itself documents a corporate affiliation.

### Gaps
- I could not verify a current first-party Scaniverse technical specification for object-level Gaussian transforms, temporal capture, physics interaction, dynamic shadows, or app/export licensing. Treat any such capabilities as unverified, and check current app/product documentation and license terms directly.
- 2026 is ongoing; claims are tied to preprints/papers available by November 2026 and may change as code, revisions, and licenses are released.
