# SILICA reflective-surface depth and segmentation

**WP4 model choice frozen, 25-11-26.** This package contains experimental
inference and alignment tools; integration into the production WP3b trainer is
still pending. SILICA is glass-focused and has not established reliable mirror
segmentation or depth on independent scenes. The adopted handoff is documented
in `docs/ARCHITECTURE.md` and `r2/surface:docs/ARCHITECTURE-R2.md`.

This isolated uv project avoids the main project's NumPy 2 requirement. It
contains the dependencies needed by the official inference entry point, not
the full upstream training, ROS, or optional xformers environment. SILICA is
published under CC BY-NC-SA 4.0; check its license before use.

From this directory, obtain the tested source and environment:

```bash
git clone https://github.com/rtarun1/Silica.git upstream
git -C upstream checkout 17746ab546a4b195909b8ea1e0d45c6964928782
uv sync --locked --group reflectives
PYTHONPATH=upstream/src uv run --locked --group reflectives python -c 'import silica_core.infer'
```

The lock selects PyTorch 2.9.0 / torchvision 0.24.0 CUDA 12.6 wheels, NumPy
1.26.4, diffusers 0.28.0, transformers 4.40.1 and huggingface-hub 0.25.2.
The hub upper bound is needed by this diffusers release. OpenCV is constrained
to a NumPy 1 compatible version. GPU inference needs a compatible NVIDIA driver.

Download the tested official weights separately (about 4.1 GiB):

```bash
uv run --locked --group reflectives huggingface-cli download rtarun1/silica-v1-0 --revision 3693a39c430a5f3ad9e5655ec9dcb0aef764668f --local-dir /home/utkarsh/data/3dref/weights/silica
```

One-image real 3DRef inference, without any reference-depth alignment:

```bash
PYTHONPATH=upstream/src uv run --locked --group reflectives python -m silica_core.infer --pretrained_model_name_or_path /home/utkarsh/data/3dref/weights/silica --input_dir /home/utkarsh/data/3dref/rgb/mirror/test/image --input_file smoke-inputs.txt --output_dir /home/utkarsh/namma-space-iitb-vyas/outputs/openings/silica/smoke --processing_res 768 --seed 42
```

The upstream script writes a segmentation mask and normalized, affine-ambiguous
disparity (despite the `depth_np` directory name); these are not metric depth.
It also creates empty aligned-depth directories when no sensor depth is supplied.
This smoke run is not a benchmark: SILICA reports training with part of 3DRef,
and sequence/split overlap has not been checked. The upstream command emits a
runpy warning because its package imports `infer` before executing the module.

Verified 2026-11-24 on an RTX A4000: imports and CUDA tensor allocation succeed;
the command above produced a finite 1000×1000 disparity array and binary mask.

## Alignment handoff

`alignment.py` fits SILICA disparity to inverse WP2 camera-Z using only pixels
outside SILICA's predicted glass mask. `align_one.py` runs that fit on explicit
input paths and writes a new `aligned_depth.npy` and `alignment.json`; invalid
depths stay NaN. Depth is in the same scene units as the supplied WP2 depth,
not automatically metres. It does not read test reference labels or depths.
For example, from this directory:

```bash
uv run --locked --group reflectives python align_one.py --disparity /path/to/disparity.npy --mask /path/to/predicted-mask.png --wp2-depth /path/to/wp2-depth.npy --output /path/to/new-output-directory
```

Mask/disparity grids must match; the WP2 grid is resized with validity-aware
bilinear interpolation. Grid registration is approximate unless the actual
image transforms and pixel-centre conventions have been verified. A successful
numerical fit does not guarantee correct reflective depth; monitor fit support,
invalid values and outliers. See `KNOWN_POSE_SIX.md` and `FALLBACK.md` for
the excluded-camera and frozen-fallback investigations.

Inference uses the official `infer.py` defaults: timestep 999, threshold 0.5,
two prompts `predict glass segmentation` and `predict depth map`, FP16 CUDA
autocast, RGB mapped to [-1,1], bilinear resize to max edge 768, and nearest
resize of continuous output to the input grid. The script conditionally
min-max normalizes the segmentation channels when their combined range exceeds
0.1, then takes channel maximum and thresholds at >0.5; it averages channels
for relative disparity. This is the inference script's actual postprocessing,
which differs from the paper's description of averaging segmentation channels.
The VAE samples latents: seeding is done once per ordered cohort, so predictions
may change if the input list/order changes. Separate cohort runs reset the seed;
do not treat repeated-frame predictions across these runs as identical samples.

SILICA predicts *glass*, so using it for mirrors is a semantic-transfer decision
requiring separate validation. The SILICA paper reports
using the 3DRef **training split** for glass segmentation and evaluating its
test split ([paper, section IV](https://arxiv.org/html/2607.24249)); the exact
sequence/scene and frame overlap with this checkpoint and seq1 has not been
independently audited. This is not an unseen-scene or equal-training-data claim.
