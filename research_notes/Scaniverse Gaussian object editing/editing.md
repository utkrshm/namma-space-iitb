# Object-Level Editing of Static 3D Gaussian Splats

## How are objects segmented and selected in a static 3DGS, and what is practical today?

### Takeaway
Object selection is typically the expensive or least robust stage: methods either attach semantic features/labels during or after reconstruction, lift 2D masks across views, or propagate a small amount of user input through Gaussian visibility and graph structure. Once a reliable primitive mask exists, rigid transforms and deletion are computationally simple and can be interactive; semantic segmentation accuracy, boundary spill, and unavailable original cameras are the meaningful constraints.

### Cited Findings
- Gradient-Driven 3D Segmentation and Affordance Transfer uses gradients of rendered RGB filtered by 2D segmentation masks as votes assigned to Gaussians; the authors also report inference-gradient pruning up to 21% compression. Code/project page is linked by the paper. This is a research prototype, not a demonstrated general-purpose product workflow. [Paper](https://arxiv.org/abs/2409.11681); [project/code](https://jojijoseph.github.io/3dgs-segmentation)
- 3DSceneEditor combines pretrained instance segmentation for semantic labels with zero-shot CLIP grounding of user prompts, then directly edits the matched Gaussians. It reports object addition, repositioning, recoloring, replacement, and removal, and claims interactive-rate editing; its WACV 2026 acceptance and project demo are documented. “Interactive rate” refers to editing operations, not necessarily the full segmentation/model-preparation pipeline. [Paper](https://arxiv.org/abs/2412.01583); [project page/demo](https://ziyangyan.github.io/3DSceneEditor)
- Semantics-Controlled Gaussian Splatting targets large, uncontrolled outdoor scenes where circular camera trajectories are not available; semantic segmentation is used to separate large scene parts for editing/extraction. [Paper](https://arxiv.org/abs/2409.15959)
- GaussianSelector (2026 preprint) is a training-free user-guided alternative: coarsens Gaussians into superpoints, creates an appearance/geometry continuity graph, lifts sparse scribbles using visibility-aware transmittance, then solves a graph-cut energy; additional viewpoints can refine the mask. [arXiv search result/paper](https://arxiv.org/abs/2608.01492)
- Inpaint360GS distills 2D segmentation into 3D and uses virtual camera views to address multi-object overlap in 360-degree captures, combining object-aware removal and 3D completion. Accepted WACV 2026; project page offers method materials. [Paper](https://arxiv.org/abs/2511.06457); [project](https://dfki-av.github.io/inpaint360gs/)
- LangSurf uses SAM-derived hierarchical mask features plus geometry supervision to align language features to surface Gaussians; it reports text-query 2D/3D segmentation and downstream removal/editing. This is a feature-field representation and should not be confused with zero-setup segmentation of arbitrary existing PLYs. [Paper](https://arxiv.org/abs/2412.17635); [project](https://langsurf.github.io)

### Inferences
- For a built-in workflow with no manual annotation, a scene-aware semantic/instance field or 2D mask lifting is the natural choice, but demands preprocessing and may fail for merged/occluded objects. For ad hoc assets or sparse viewpoints, scribble/graph selection is attractive because it avoids full multi-view labeling, at the cost of human correction.
- Keep selection as a separately inspectable mask/label layer rather than destructive deletion: users need boundary correction, undo, and visible selection confidence.

### Gaps
- Public evidence located here does not establish comparable end-to-end runtime, annotation burden, or license for all selection methods; paper claims and demo availability do not establish production readiness.

## How can selected Gaussians be transformed, appearance-edited, or composited?

### Takeaway
The direct, fast operations are rigid translation/rotation/scaling of Gaussian centers and covariance, opacity changes, and color/SH edits. These are real-time representation-level edits, but moving a splat cloud is not equivalent to deforming a coherent solid: hidden surfaces, contacts, shadows, and view-dependent radiance may expose artifacts. Appearance editing via image-conditioned multi-view updates and optimization is more flexible but ceases to be instant.

### Cited Findings
- 3DSceneEditor directly modifies selected Gaussians for repositioning, recoloring, replacement, addition, and removal, rather than projecting a sequence of 2D edits back into the scene. Its reported interaction speed should not be generalized to diffusion-based appearance synthesis. [Paper](https://arxiv.org/abs/2412.01583)
- 3D Gaussian Editing with a Single Image optimizes Gaussians to match an edited reference view and uses positional loss, reparameterization, anchors, and coarse-to-fine optimization to support long-range and non-rigid deformation despite occluded Gaussians. It is an optimization pipeline, not a simple instantaneous transform. [Paper](https://arxiv.org/abs/2408.07540)
- ICE-G segments a user-edited reference image, matches semantically corresponding regions in chosen dataset views with DINO features, applies local color/texture edits, then uses the updated views to retrain/restyle the scene. This trades immediate operation for view consistency and fine-grained appearance control. [Paper](https://arxiv.org/abs/2406.08488); [demo/project](https://ice-gaussian.github.io)
- Gaussian stitching presents a GUI for real-time segmentation and transformation of fields, then uses boundary-point KNN and two-phase sampling-based cloning/gradient constraints to harmonize overlaps. The transforms are real-time; boundary harmonization is a subsequent optimization stage. [Paper](https://arxiv.org/abs/2408.15708); [project/demo](https://ingra14m.github.io/gs_stitching_website)
- 3DSceneEditor and Gaussian stitching are representative direct-manipulation workflows, while ICE-G represents image-driven appearance edits. Each paper/project is a research artifact; no source here establishes commercial product support or license terms.

### Inferences
- Rotating an anisotropic Gaussian requires covariance transformation (for a linear transform A, Σ′=AΣAᵀ); otherwise the ellipsoid’s shape/orientation no longer matches. In standard 3DGS, view-dependent color is represented with spherical-harmonic coefficients, so moving an object while retaining those coefficients preserves its baked radiance rather than relighting it physically.
- Compositing independently captured splat clouds can introduce inconsistent coordinate frames, scale, exposure, illumination, overlap ordering, and radiance. Real-time placement can therefore precede a slower seam/blending or retraining step.

### Gaps
- The reviewed sources do not provide a common benchmark comparing transform latency, covariance fidelity, SH handling, and composition seam quality. Specific permissive software licenses were not established from paper abstracts/project landing pages and should be checked in the corresponding repositories before reuse.

## What happens when an object is removed, and how are hidden backgrounds completed?

### Takeaway
Deleting selected Gaussians only reveals background that was already represented behind them; a static scan usually never observed those occluded surfaces, so deletion creates holes. High-quality removal therefore needs image completion plus multi-view constraints and often Gaussian optimization/reconstruction. It can produce plausible unseen content, not recover ground truth that was never captured.

### Cited Findings
- Inpaint360GS addresses multi-object removal in 360° scenes through 3D-distilled segmentation and virtual camera views that supply contextual guidance; paper reports improved baseline results and introduces a dataset with object-free ground truth. [Paper](https://arxiv.org/abs/2511.06457); [project](https://dfki-av.github.io/inpaint360gs/)
- 3D-GIMP (2026 preprint) performs generative inpainting on one reference view, then uses 3D-aware PatchMatch correspondence to propagate texture to other views, avoiding independent stochastic diffusion per view. Authors claim comparable inpainting quality with improved speed and view consistency. [Paper](https://arxiv.org/abs/2607.20789)
- GOR-IS (2026 preprint) works in intrinsic/material-lighting space, explicitly modeling light transport and non-Lambertian appearance for removal; it reports roughly 2 dB PSNR and 13% LPIPS improvement over compared methods. [Paper](https://arxiv.org/abs/2605.00498); [project](https://applezyh.github.io/GOR-IS-project-page/)
- 3DTexMOR (2026 preprint) aggregates observations into shared texture maps, inpaints there, reprojects completed maps as supervision, uses view-independent intrinsic attributes to reduce highlight/reflection contamination, and geometrically regularizes Gaussian completion. [Paper](https://arxiv.org/abs/2610.11198)
- A 2026 benchmark extended abstract reports reconstruction-based 2D inpainters outperform generative diffusion inpainters in 3D consistency; it also finds that initializing a scene from scratch can outperform fine-tuning the existing scene, and emphasizes removing objects before inpainting. [Paper](https://arxiv.org/abs/2605.30987)
- CoIn (2026 preprint) uses bidirectional 2D/3D guidance: initial diffusion inpainting, reference-adaptive GS reconstruction, geometry-based feature warping back into 2D, then texture-focused refinement; supports removal and insertion. [Paper](https://arxiv.org/abs/2606.27584)

### Inferences
- Removal quality is governed by the extent of occlusion and availability of other views, not by splat renderer speed. A small object over a textured wall may be completed plausibly; a large object concealing a complex scene or reflective surface is underdetermined.
- A production editor should distinguish “remove splats” from “remove and reconstruct”: offer the former as reversible instant hiding, the latter as a longer generative/retraining operation with uncertainty and view inspection.

### Gaps
- The 2026 papers are recent preprints (some accepted-workshop / venue status noted by their authors); reproducible runtime, code maturity, and independent validation remain to be assessed. No method can validate unobserved geometry as factual without additional observations.

## What should be compared for an actionable implementation choice?

### Takeaway
Use the simplest representation-level editing path when the target is already segmented and the desired edit is rigid/appearance-only. Invest in multi-view segmentation and completion when the scene must remain coherent after novel-view inspection. Treat “interactive” as applying only to explicitly measured stages: a realtime rasterizer does not make semantic discovery, diffusion, multi-view optimization, or retraining realtime.

### Cited Findings
- Direct manipulation (3DSceneEditor) explicitly supports prompt-grounded object add/move/recolor/replace/remove and describes interactive-rate work; it depends on segmentation and CLIP grounding. [Paper](https://arxiv.org/abs/2412.01583)
- Sparse graph selection (GaussianSelector) avoids scene retraining and dense SAM-view processing but requires user scribbles and graph optimization; the authors frame this as lower overhead, not zero interaction. [Paper](https://arxiv.org/abs/2608.01492)
- Image-conditioned edits (ICE-G) preserve user control through segmentation and feature correspondences, but update the scene by training on modified views. [Paper](https://arxiv.org/abs/2406.08488)
- Multi-view completion alternatives differ in where consistency is imposed: shared intrinsic texture space (3DTexMOR), one-view inpainting plus correspondence propagation (3D-GIMP), or 3D geometry guidance in a bidirectional loop (CoIn). [3DTexMOR](https://arxiv.org/abs/2610.11198); [3D-GIMP](https://arxiv.org/abs/2607.20789); [CoIn](https://arxiv.org/abs/2606.27584)
- Paper/project availability is not equivalent to a permissive code license. Verify the repository LICENSE and model/dataset terms individually; arXiv article licenses govern paper text, not necessarily implementation or pretrained weights. [arXiv license FAQ](https://info.arxiv.org/help/license/index.html)

### Inferences
- Recommended tiered product architecture: (1) fast reversible Gaussian selection/transform/hide; (2) optional label-assisted segmentation correction; (3) asynchronous removal/inpainting with multi-view preview and commit; (4) explicit warnings for unseen surfaces and view-dependent appearance. Save provenance/masks and retain original splats to support rollback.
- If prioritizing robust editing of arbitrary static scans, invest first in object mask propagation/selection and held-out-view evaluation, not more renderer optimization. Rendering is already fast; correctness of the selected set and completion plausibility dominate perceived quality.

### Gaps
- A systematic 2024–2026 comparative evaluation with identical scenes, GPUs, full-pipeline timings, novel-view checks, and license audit was not found. Speed numbers should not be compared across papers without matching hardware and timing scope.
