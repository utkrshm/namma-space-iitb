# Experimental DA3 comparison

This is an archival experiment, not a production backend. [REPORT.md](REPORT.md)
records the corrected three-way comparison, methodology, hardware and limitations.
The original `benchmark_da3.py` scoring has a known pixel-centre error: **do not
use its metrics**. Its raw predictions are inputs to the corrected `prepare.py`,
`infer_mvsa.py`, `recompute.py` and `verify.py` sequence. The published numbers
were generated before these scripts were relocated; path changes and the new lock
have not been used to rerun the full inference. Even when rerun, the model,
driver, timing and source selection limitations in the report apply.

## Environment

The experiment has its own uv project and **dependency group** `da3`, separate
from the root and `spacegen` projects. Those projects require NumPy >=2.4.6;
the official DA3 checkout declares NumPy <2, so a conflict group in either
project cannot solve the incompatible core requirement. The group reproduces
the historical NumPy 1.26 / Torch 2.5.1 CUDA 12.1 stack, not the unified
production CUDA 12.6 stack. It installs the packages needed for the inference
API rather than DA3's entire dependency list (which includes xformers, open3d,
web server and other unrelated packages). Official DA3 source is a required
external checkout, not vendored or installed as a distribution; the DA3 CLI and
other export modes are not covered. Some transitive versions differ from the
historical [environment snapshot](da3_environment.txt).

Consequently `uv run --group da3` at the repository root does **not** select
this group. Use `uv run --project experiments/da3 --group da3` instead. A
minimal uv 0.12.21 test with root `numpy>=2.4.6`, group `da3` containing
`numpy==1.26.4`, and an explicit conflict between `da3` and `dev` failed at
`uv lock`: the root requirement remains unconditional in the DA3 resolution
fork. `--only-group da3` changes what is installed, not what can be locked.
Moving the conflicting core dependencies to a selectable production group could
enable a root group, but would change the requested unified core contract.

From the repository root, with Python 3.11, uv, a CUDA-capable NVIDIA GPU and
driver compatible with CUDA 12.1, supply an official Depth-Anything-3 checkout
at commit `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`:

```sh
export DA3_REPO=/absolute/path/to/Depth-Anything-3
git -C "$DA3_REPO" rev-parse HEAD
uv sync --project experiments/da3 --group da3
PYTHONPATH="$DA3_REPO/src" uv run --project experiments/da3 --group da3 python -c 'import torch; from depth_anything_3.api import DepthAnything3; print(torch.__version__, torch.cuda.is_available(), DepthAnything3.__name__)'
```

The `gsplat` warning from upstream is expected for this depth-only API import;
3DGS rendering is not included. The model weights `depth-anything/DA3-BASE`
must be available from Hugging Face or its cache. Licences and network access
are the operator's responsibility.

## Single-reference inference smoke check

On 18 November 2026, the locked group loaded the actual local DA3-BASE snapshot
`f4a6c9b3c95e41c82048423d3493a81ec3fa810e` and ran one pose-conditioned,
nonmetric reference (`vyas_room_r2/00048`, six recorded source images) on an
RTX A4000 with driver 535.309.01. The weights SHA-256 was
`e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5`;
the clean official source checkout was at commit
`3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`. It exercised model construction, checkpoint
loading, input processing, forward pass and prediction conversion. All seven
raw depth maps and confidence maps were bitwise equal to the saved historical
arrays (shape `[7, 504, 280]`); processed intrinsics also matched exactly.
That confirms this specific replay, not the full benchmark, an independent
accuracy measurement, or bitwise determinism on other systems. The GPU had no
other compute job at the pre-run check. No extra rendering dependency was used.

To replay with the historical raw record and source images available locally,
set `DA3_REPO` as above and the paths below. `SMOKE_OUT` is overwritten; keep
it under `outputs/` and distinct from the inputs. The snapshot directory must
contain `config.json` and `model.safetensors`. The results are a JSON summary
and raw prediction NPZ, not images.

```sh
export WP2_ROOT=/absolute/path/to/historical/wp2
export SPACEGEN_RUNS=/absolute/path/to/existing/spacegen-runs
export DA3_SNAPSHOT=/absolute/path/to/DA3-BASE/snapshot
export SMOKE_OUT="$PWD/outputs/da3-smoke"
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONPATH="$DA3_REPO/src" MPLCONFIGDIR="$SMOKE_OUT/mpl" uv run --project experiments/da3 --locked --group da3 python experiments/da3/smoke_inference.py
```

The defaults select that reference; optional `DA3_SCENE` and `DA3_STEM` choose
another record in `$WP2_ROOT/da3_benchmark/`. Inputs must include its matching
undistorted images and the saved raw arrays, camera matrices and source stems.

## Inputs and execution

External, uncommitted inputs are required: three existing spacegen runs named
`vyas_room_r2`, `room_m_block_v4`, `new_home_r2`, each with frame metadata,
undistorted COLMAP model and JPEGs, `depth/mvsa_job.npz`, and `depth/mvs/*.npy`.
Exact historical selected inputs and source SHA-256 hashes were recorded in the
generated manifests, which are not included here. The original result cannot
be independently reproduced without those captures and saved raw records.
Paths and caches below must point to **new** output directories: these scripts
overwrite files. Do not point them at the historical originals.

```sh
export SPACEGEN_RUNS=/absolute/path/to/existing/spacegen-runs
export WP2_ROOT="$PWD/outputs/da3-experiment"
export HF_HOME="$WP2_ROOT/hf-cache"
export XDG_CACHE_HOME="$WP2_ROOT/cache"
export MPLCONFIGDIR="$WP2_ROOT/matplotlib"
export PYTHONPATH="$DA3_REPO/src"
uv run --project experiments/da3 --group da3 python experiments/da3/benchmark_da3.py
uv run --project experiments/da3 --group da3 python experiments/da3/prepare.py
```

The first command performs real inference, downloads weights if absent, and
writes **superseded** DA3 / own-MVS metrics alongside raw arrays. Its common
support now contains only those two arms: it does not read the old
`depth/mvsa/*.npy` cache. These two-arm numbers do not reproduce the original
three-arm table. The corrected comparison below uses fresh MVSAnywhere outputs.
Alternatively,
place a copy of the historical `da3_benchmark/` under `$WP2_ROOT` and start
with `prepare.py`. Neither images nor model weights belong in Git.

Fresh MVSAnywhere requires a **separate** working environment, official
checkout `5bd49bba0992aa56060e1aa3bb40b2150b04726f`, and hero checkpoint.
See [mvsa_environment.txt](mvsa_environment.txt), the report, and upstream
licensing; no claim is made that this snapshot alone can rebuild that environment.
The script can also fetch its DINOv2 and ResNet dependencies. Point the following
variables to pre-existing inputs; the checkpoint SHA-256 is in the report.

```sh
export MVSANYWHERE_REPO=/absolute/path/to/mvsanywhere
export MVSANYWHERE_WEIGHTS=/absolute/path/to/weights-directory
export MVSA_PYTHON=/absolute/path/to/mvsa-venv/bin/python
HOME="$WP2_ROOT/review_fix" uv run --no-project --python "$MVSA_PYTHON" python experiments/da3/infer_mvsa.py
uv run --project experiments/da3 --group da3 python experiments/da3/recompute.py
uv run --project experiments/da3 --group da3 python experiments/da3/verify.py
export DA3_CHECKPOINT=/absolute/path/to/DA3-BASE/model.safetensors
uv run --project experiments/da3 --group da3 python experiments/da3/manifest.py
```

Keep the same `XDG_CACHE_HOME` (or `TORCH_HOME`, if set) for MVSAnywhere
inference and manifest generation: Torch Hub uses `$TORCH_HOME/hub` when set,
otherwise `${XDG_CACHE_HOME:-$HOME/.cache}/torch/hub`. `manifest.py` hashes
all `.pth` files in its `checkpoints/` directory and fails if the historical
DINOv2 and ResNet checkpoint filenames are missing. The selected cache must be
the one actually used by inference; changing these environment variables, or
using `torch.hub.set_dir` inside another process, cannot be detected afterward.
Do not treat a successful manifest as proof of model provenance by itself.

The relocated `verify.py` was run read-only against all 36 historical reference
artifacts with the new environment; it checks resize, scales, coverage, held-out
SfM aggregates and own-MVS cross-view parity, not all cross-view metrics. This
does not replace rerunning inference, independently measuring ground truth, or
verifying model provenance. `manifest.py` hashes the relocated scripts, not
the original scripts. Historical paths in [sha256.txt](sha256.txt) are provenance
only, not commands or portable file locations.
