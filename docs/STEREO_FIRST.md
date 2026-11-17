# Stereo-first CPU experiments

These exploratory runners consume existing artifacts, not original video. They do not
run stereo inference or change the production pipeline. Run from the repository root
using an existing Python environment with the `spacegen` runtime dependencies (including
PyTorch), NumPy and OpenCV installed. Set `EXPERIMENT_PYTHON` to that environment's
Python executable and replace the two example input paths below with your own paths:

```bash
export EXPERIMENT_PYTHON="$HOME/my-spacegen-env/bin/python"
export STEREO_FIRST_INPUT_ROOT="$HOME/my-artifacts/spacegen"
export STEREO_FIRST_FRESH_ROOT="$HOME/my-artifacts/fresh-mvsanywhere"
export PYTHONPATH="$PWD:$PWD/spacegen/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
uv run --no-project --python "$EXPERIMENT_PYTHON" python stereo_first_experiment.py
uv run --no-project --python "$EXPERIMENT_PYTHON" python stereo_first_expanded.py
uv run --no-project --python "$EXPERIMENT_PYTHON" python stereo_primary_independent.py
uv run --no-project --python "$EXPERIMENT_PYTHON" python stereo_primary_independent.py --fresh
```

The scene root must contain each of `vyas_room_r2`, `room_m_block_v4`, and
`new_home_r2`, with their `sfm/`, `frames/`, relative depth `depth/<stem>.npy`, own
stereo `depth/mvs/<stem>.npy` and cached Niantic stereo `depth/mvsa/<stem>.npy`.
The independent runner's `--fresh` also needs
`$STEREO_FIRST_FRESH_ROOT/<scene>/<stem>_mvsa.npz` with a `grid_depth` array on the
relative-depth grid: exactly 12 registered frames in six offset-two pairs per scene.
Without overrides, the scene root is the historical
`/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen`, and the fresh root is
`r2/wp2/review_fix` beneath the configured scene root. `STEREO_FIRST_FRESH_ROOT` is
only used by the independent runner; it may be omitted for the other commands.
Outputs are written under this checkout's ignored `outputs/stereo-first-exp/`;
rerunning a command overwrites that command's existing results there.

The inputs include relative monocular depth, **not** metric monocular depth. The
experiments fit a relative-mono guide using SfM observations and explicitly disable
metric input in fusion. The Python access guards block known metric, scale and alignment
paths, but are not OS sandboxes or native-I/O audits and cannot prove upstream cache
provenance. Historical Niantic caches used camera-height scaling; their provenance is
not cryptographically verifiable. Fresh maps' inference normalization may use SfM
tracks also appearing in evaluation. SfM and stereo were not independently held out;
cross-view and normal metrics are proxies, not ground-truth accuracy. The legacy
`stereo_first` key in the initial and expanded runners is a shared-WP2-guide detail
ablation, not the independent method.
