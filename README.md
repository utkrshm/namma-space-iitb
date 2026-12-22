# GaussWalk

**Submission of Team Sunday Wasters to the IIT Bombay Techfest '26 Namma Space challenge.**

Live website: **https://gausswalk.pages.dev**

## Setup and run

Requires Linux, an NVIDIA CUDA-capable GPU, a C++ compiler, Git, [uv](https://docs.astral.sh/uv/), and Node.js 22.12+ with npm for SOG conversion.

```bash
git clone --branch r2-submission https://github.com/utkrshm/namma-space-iitb.git
cd namma-space-iitb
bash setup.sh
uv run make-twin --config config.toml --video /path/to/video.mp4
```

Set the scene ID, title, output location, and stage settings in `config.toml`. `uv run python main.py` accepts the same arguments. The generated `outputs/<scene-id>/bundle/assets/` contains scene data compatible with the separately maintained private website. This repository does not include website source or compiled frontend code.

For a PocketTrack directory containing `track.json`, `meta.json`, and its referenced video, run:

```bash
uv run make-twin --config config.toml --pockettrack /absolute/path/to/scan
```

Frames are selected by image and recorded camera motion. The ordinary-video `ingest.max_frames` cap does not limit PocketTrack captures: block training instead limits each block to 500 images including overlap. Sparse points are triangulated from matched views using the imported fixed poses; report reprojection and track-support diagnostics do not independently prove pose accuracy. Joint fine-tuning optimizes the merged Gaussians without changing their count. See [architecture](docs/ARCHITECTURE.md) and [implementation state](docs/STATE.md) for assumptions and verification status.

For an existing shared environment, export `UV_PROJECT_ENVIRONMENT=/path/to/.venv` before setup and use `uv run --locked --no-sync make-twin` to preserve its other installed packages.

## Tech stack

Python, PyTorch/CUDA, ALIKED/LightGlue, COLMAP/GLOMAP, Depth Anything V2, Niantic MVSAnywhere, SILICA, gsplat 3D Gaussian splatting, Open3D RGB-D/TSDF fusion, Qwen3.5-4B NF4 labeling, and PlayCanvas SOG conversion. The separate private website is available at the live link above.

See [the architecture](docs/ARCHITECTURE.md) for stage contracts and outputs. Model weights retain their upstream licenses; SILICA and MVSAnywhere have non-commercial restrictions.
