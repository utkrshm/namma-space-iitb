# Reflective splat experiment: completed run

> **Freeze update, 25-11-26:** SILICA is the chosen WP4 mask/depth model.
> Current preparation uses only SILICA masks; the historical EBLNet-based
> comparison code and weights were removed. The earlier run details below are
> retained as experiment history, not instructions to use another mask model.
> The active handoff and outstanding limitations are in `docs/ARCHITECTURE.md`.

Decision, 2026-11-25: keep this adapter isolated from frozen WP2 and WP3a.
Use aligned SILICA camera-Z only at visible predicted reflective pixels, WP2
camera-Z elsewhere, and leave invalid samples unsupervised. Do not silently
substitute reference depth or fill missing frames. Gray texture is a deterministic
world-space voxel function: corresponding surface points receive the same value.
This requires camera-Z of the *visible reflective surface*, not depth behind
transparent glass. Predicted masks must exclude foreground occluders. Neither
condition can be inferred safely from a semantic mask alone.

Status: **training completed; visual gray-target fidelity is limited**. The six maps were sent, and their isolated
known-pose MVSA results are in `outputs/openings/silica/seq1/known-pose-mvsa-six`.
They are not frozen WP2 outputs; the earlier frozen WP2 fallback produced no
usable maps. The known 7539 m outlier must be quarantined, as must invalid and
nonpositive disparities; do not discard a whole frame solely for an empty mask.
Frame `1689496474.453000` has an empty predicted glass mask in the full-scene run;
it was retained and its predicted mirror mask contained 2,214 pixels at 250×250.
WP3a is the world-plane prior (`splat.planar_world`), not a separate splat
trainer; the branch is `r2/world-planes` at `ec6e3e2`, an ancestor of the
depth-fusion branch. The
candidate's `splat_stage.build_splat` holds out source positions divisible by
`holdout_every` (extra resliced frames train only), and constructs world-plane
priors using the training indices. Preserve that split and prevent holdout
images from contributing to plane fitting, splat training or depth seeding.
WP2 `FusedDepth` carries confidence, source codes and a kept stereo mask;
its depth is camera Z in SfM units and zero means missing. Dense MVSA itself
is not automatically evidence that every pixel was directly observed.
The candidate trainer's `Priors.get` replaces depth with the world-plane prior
where available; simply putting the selected depth on disk does not implement
the requested priority at reflective pixels. An experiment-only trainer wrapper
now replaces reflective targets after that override, without editing frozen modules.
Set `pose_refinement=false` if supplied camera poses must remain fixed.
The existing SILICA alignment uses approximate 1000→500 nearest and WP2 250→500
bilinear registration, so resolution equality alone does not establish camera
ray registration. Avoid claiming pixel alignment until intrinsics, distortion,
crop, pixel-centre convention, and supplied-pose direction are checked.

Before training: establish a frame-ID manifest and disjoint holdout;
identify a predicted glass **and** mirror mask for every frame (SILICA predicts
glass, not mirrors); distinguish observed MVSA samples from WP2 inpainting;
validate depth units, surface visibility, grids, poses, and finite positive fit
scales; preserve original images and geometry; then inspect representative
rendered views and occlusions. Do not use test labels or reference depth as
training inputs. The existing alignment fits SILICA outside predicted glass;
its ordinary least squares fit does not enforce a positive scale.

Full-frame SILICA, train-only MVSA, and predicted EBLNet MSD mirror inference
completed. SILICA's upstream script writes binary
segmentation using the source JPEG extension: the adapter thresholds the lossy
JPEG at 128, an approximation. The original MVSA job used held-out images as
sources for 293 of 403 train targets; the queued job removes them. Four of the
six bypass maps had no held-out sources and are reused; two are rerun. Original
SfM points still used all images, so holdout metrics are not strictly independent.
The queue prepared and validated the dataset, then ran WP3a and 30,000 training
steps at 250×250 with fixed poses and a 300,000-Gaussian cap.
The camera-Z bound is 50 m: nonfinite, nonpositive and larger depths are
quarantined, not clipped. This is an indoor plausibility assumption, not
measured ground truth. Reflective pixels lacking valid depth are painted solid
`#D3D3D3` and have no depth target. WP3a planes remain effective outside
reflective regions; the wrapper applies SILICA after plane selection.

Outputs are under `outputs/openings/reflective-splat-*`. The first render failed
because `nvcc` was unavailable; a cached gsplat extension passed a real CUDA
render/backward test and the identical run resumed. The extension hash is in
`reflective-splat-train-v1/gsplat-extension.json`; logs preserve both attempts.
Training took 1,676.8 seconds. Validation against unmodified held-out RGB gives
PSNR 18.27 dB, SSIM 0.695, LPIPS 0.399, but upstream SfM used those images and
these metrics do not score the altered reflective target. Visual inspection of
train comparison images `0000.jpg` and `0039.jpg` shows blurred/ghosted windows;
the rendered gray surface does not closely reproduce the grainy target.

Real-input visual check: `outputs/openings/reflective-splat-mvsa-six-train-only/spotcheck-grain.png`
shows original RGB, glass overlay and gray target for `1689496413.994667`.
Window panes receive coarse gray texture while much of the dark frame remains.
This does not verify all occlusions, mirror masks or physical surface depth. A
checkerboard-like initial hash was replaced by a mixed voxel hash on inspection.

Run CPU unit tests from this directory with:

```sh
PYTHONPATH=/home/utkarsh/r2-wt/planes/spacegen/src uv run --project /home/utkarsh/r2-wt/depth/spacegen python -m unittest discover -s . -p 'test_*.py' -v
```
