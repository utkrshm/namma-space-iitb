# spacegen: any indoor video → a photoreal 3D space

`spacegen` turns a walkthrough video (or a folder of photos) into a Gaussian-splat 3D
space, fills what the camera never saw, and renders a tour video. Each gap it fills is
marked as generated, not measured.

## Prerequisites

- Linux, Python 3.11 (`requires-python` in `pyproject.toml`; `uv` installs it), and
  [`uv`](https://docs.astral.sh/uv/). `ffmpeg` is not needed (video is decoded with PyAV).
- An NVIDIA GPU for the depth, stereo, splat and segmentation stages (the development machine has
  16 GB; the splat stage needs the most), and a CUDA toolkit
  (12.x, matching torch) so that gsplat can compile its kernels once. `scripts/env.sh` sets
  `CUDA_HOME`, `PATH`, `TORCH_CUDA_ARCH_LIST` and `TORCH_EXTENSIONS_DIR`; edit the paths to your toolkit
  before sourcing it. The `navmap`, `pois` (cached labels) and `viewer_bundle` stages themselves run on
  the CPU.
- The Hugging Face models listed under [Licences](#licences-of-the-models-and-packages) are downloaded
  on first use (`HF_HUB_OFFLINE=1` afterwards works offline). The `fill` stage also needs
  `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` and the `fill` extra.
- Optional, for the best stereo depth: MVSAnywhere in its own environment (see below).

## Quickstart: video to twin, navigation, POIs and viewer bundle

```sh
cd spacegen
uv sync --extra fill
source scripts/env.sh
uv run spacegen run my_walkthrough.mp4 --out runs/my_home --preset round2 --until viewer_bundle
```

This runs ingest, sfm, depth (with stereo), reslice, splat, navmap, pois and viewer_bundle. Add
nothing to `--until` (default `demo`) for the whole pipeline with the audit, the gap fill, the tour video
and the demo video. Every stage resumes: run the same command again after an interruption.

| Option | Meaning |
| --- | --- |
| `--preset round2` | The validated Round 2 geometry settings (`src/spacegen/presets.py`): depth fusion with MVSAnywhere stereo where available, world-space wall planes, flat Gaussians, depth-normal consistency. Without a preset the defaults of `configs/default.toml` apply. |
| `--set section.key=value` | Override one setting (value parsed as JSON), repeatable. Wins over the preset and over `--config`. |
| `--config file.toml` | A TOML file overriding only what it names. |
| `--from STAGE`, `--until STAGE` | Run a range of the stages (below). Stages before `--from` must have finished in the run directory. `--from navmap` makes the navigation outputs from a run without (or with a failed) splat. |
| `--device cuda:0` | The GPU. |

Order of precedence: defaults, `--config`, `--preset`, `--set`.

### Stereo depth with MVSAnywhere (optional)

`depth.stereo` chooses the stereo source of the depth stage: `mvs` (own plane sweep, the default),
`mvsanywhere`, or `auto` (MVSAnywhere when its tools are found, else own MVS with a log line). The
`round2` preset sets `auto`, so without the tools it still runs, with own MVS.

MVSAnywhere ([github.com/nianticlabs/mvsanywhere](https://github.com/nianticlabs/mvsanywhere)) needs its own
Python environment. Clone it, create the environment as its README says, and download
`mvsanywhere_hero.ckpt` into a weights folder. Then give the three paths:

```sh
uv run spacegen run my_walkthrough.mp4 --out runs/my_home --preset round2 --until viewer_bundle \
  --set 'depth.mvsanywhere_python="/path/to/mvsanywhere-env/bin/python"' \
  --set 'depth.mvsanywhere_repo="/path/to/mvsanywhere"' \
  --set 'depth.mvsanywhere_weights="/path/to/weights"'
```

or set `SPACEGEN_MVSA_PYTHON`, `SPACEGEN_MVSA_REPO` and `SPACEGEN_MVSA_WEIGHTS`. The stage runs
`scripts/mvsanywhere_export.py` (writes the job file `depth/mvsa_job.npz`) and
`scripts/mvsanywhere_infer.py` (in that interpreter; writes `depth/mvsa/<stem>.npy`). It is resumable per
image: after a kill only the missing images are computed, and a changed job (other cameras) starts over.

**The MVSAnywhere weights and code are licensed for non-commercial use only** (Niantic, see its `LICENSE`).
The pipeline prints this once per run. Do not use the depth maps, or splats trained with them, commercially;
with `depth.stereo = "mvs"` nothing of MVSAnywhere is used.

## What each stage writes

The run directory (`--out`) holds one folder per stage:

| Stage | Writes | What it is |
| --- | --- | --- |
| `ingest` | `frames/` | Sharp, upright frames chosen by camera motion, and `frames.json` (name, index, timestamp, sharpness). |
| `sfm` | `sfm/` | Cameras and sparse points (ALIKED + LightGlue, COLMAP/GLOMAP); `sfm/undistorted/{images,sparse}`, `sfm/report.json`. |
| `depth` | `depth/` | Monocular depth `depth/<stem>.npy` and its fit to the sparse points `alignment.json`; metric depth, wall planes and openings (`reflectors.json`) are added by later stages. |
| `depth` (stereo) | `depth/mvs/` or `depth/mvsa/` | Stereo z-depth per image in SfM units (own plane sweep, or MVSAnywhere). |
| `reslice` | `reslice/` | Extra frames for weak segments (videos only). |
| `splat` | `splat/scene.ply`, `cameras.json`, `metrics.json` | The Gaussian splat (standard 3DGS PLY, opens in SuperSplat) and held-out PSNR / SSIM / LPIPS. |
| `navmap` | `nav/`, `scene_frame.json` | Walkable grid `grid.json` + `grid.npz` (5 cm cells, floor frame in metres), previews `grid.png`, sample routes. |
| `pois` | `pois/`, `nav_demo.html` | `pois/pois.json` (POIs, rooms, search index), `rooms.png`, `thumbs/`, `search_demo.json`, label cache `seg/`; `nav_demo.html` is a standalone page with search and routes. |
| `viewer_bundle` | `viewer/nav_bundle.json`, `viewer/thumbs/` | Everything the web viewer's navigation kit needs, in one file. |
| `audit` | `audit/` | Views from many viewpoints; weak spots. |
| `fill` | `fill/scene.ply` | The splat with unseen gaps filled and flagged as generated. |
| `tour`, `demo` | `tour/tour.mp4`, `demo/demo.mp4` | Tour and demo videos. |
| all | `report.json`, `log.txt`, `config.json` | Each stage's summary and timings, the log, the settings used. |

Each of `navmap`, `pois` and `viewer_bundle` also leaves `stage.json` in its folder with a key of its
inputs; the stage is skipped while its outputs exist and the key is unchanged, and redone when the cameras,
depth, scene frame, its settings or (for `pois`) `pois_manual.json` change. These three stages need only
the cameras, depth and scene frame, so they run when the splat stage failed or was not selected.

### Naming points of interest by hand

Put `pois_manual.json` in the run directory and run `uv run spacegen run ... --from pois --until viewer_bundle`
(the file is picked up automatically, and the stages that depend on it are redone):

```json
{"version": 1,
 "rename": [{"id": "bed-x+3y-5", "label": "Master bed", "aliases": ["my bed"]}],
 "delete": ["lamp-x+1y+2"],
 "add":    [{"label": "Reception", "xy": [1.0, 2.5], "category": "venue"}],
 "rooms":  [{"at": [1.0, 2.0], "label": "Meeting Room A"}]}
```

POI ids are in `pois/pois.json` (and stay the same when the pipeline is rerun). `xy` is in metres in the
floor frame (the axes of `nav/grid.png`). Edits that match nothing are listed in `manual.unmatched`. The
full format is in the docstring of `src/spacegen/pois.py`.

### The viewer bundle and the web viewer

`viewer/nav_bundle.json` (+ `viewer/thumbs/`) is what `viewer_kit/navkit.js` loads in the web viewer: copy
the folder next to the scene's other files and follow [viewer_kit/README.md](viewer_kit/README.md), which
names the viewer files to change. The bundle holds the grid, POIs, rooms, search index and the transforms
between world, floor and viewer space. The viewer-space matrix is repeated from `scene_frame.json` and
`splat/scene.ply` when the splat exists; if the viewer has its own `meta.json`, export again with the exact
matrix:

```sh
uv run python scripts/export_viewer_bundle.py my_home --nav runs/my_home/nav --pois runs/my_home/pois \
  --out runs/my_home/viewer --viewer-meta path/to/meta.json --add-to-meta
```

The map and routes can also be tried without the viewer by opening `runs/my_home/nav_demo.html`.

### Scoring a run

`scripts/scoreboard.py` scores trained splats (a run's `splat/` is the arm `.`, A/B trainings from
`scripts/experiment.py` are the arms under `exp/`) on image quality and geometry: held-out PSNR / SSIM /
LPIPS, depth error against the sparse points, wall flatness (per view and in world space), wall-normal noise
and repeat-run noise. It never writes into the run. The docstring at the top of the script explains every
column.

```sh
uv run python scripts/scoreboard.py score runs/my_home . round2 --out runs/my_home/score
uv run python scripts/scoreboard.py compare runs/my_home/score . round2
```

Per-arm A/B trainings on a finished run (`--preset` and `--set` as for `run`) are
`uv run python scripts/experiment.py train RUN NAME --preset round2` and
`uv run python scripts/experiment.py compare RUN BASE NAME`.

### Troubleshooting

- **CUDA out of memory** in the splat, depth or segmentation stage: close other GPU jobs
  (`nvidia-smi`), then lower the number of frames with `--set ingest.max_frames=600` or the image size with
  `--set splat.max_long_side=1280` (a new run; changing them after `ingest` needs a new `--out`). A
  finished stage is not repeated, so rerunning the command continues where it stopped.
- **`gsplat: No CUDA toolkit found`**: source `scripts/env.sh` (with your `CUDA_HOME`) before `uv run`.
- **`MVSAnywhere not available (...)` in the log** with `depth.stereo = auto`: the interpreter, repository or
  weights path is wrong or unset (the message names which); the run continues with own MVS. With
  `depth.stereo = mvsanywhere` the same problem is an error. Run
  `<mvsanywhere python> -c "import torch; print(torch.cuda.is_available())"` to check the environment.
- **The splat stage failed**: the error is in `report.json` (`splat.error`) and the log; `navmap`, `pois` and
  `viewer_bundle` still ran. After fixing the cause, rerun the same command: finished stages are skipped.
- **Few or no POIs, or a route to a POI is not found**: look at `pois/rooms.png` and `nav/grid.png`; add or
  rename POIs in `pois_manual.json`.
- **Killed with exit code 137**: out of memory (check `journalctl --user | grep oomd`); rerun to resume.

## Stages

1. `ingest`: chooses sharp frames by camera motion.
2. `sfm`: solves the cameras with ALIKED + LightGlue and COLMAP/GLOMAP, checking loops.
3. `depth`: monocular depth prior, then stereo depth (`depth.stereo`).
4. `reslice`: adds frames where an audit of a short preview model finds weak views (videos).
5. `splat`: MCMC Gaussian splatting with per-image exposure and pose correction. Large
   captures are trained in automatic blocks, then merged.
6. `navmap`: walkable grid and route planner from depth and cameras.
7. `pois`: objects (ADE20K labels lifted with depth), rooms, search index, manual names.
8. `viewer_bundle`: one JSON for the web viewer.
9. `audit`, 10. `fill` (finds unseen directions at each area's standing point, inpaints them with
   SDXL, distils the result into the splat, and flags it), 11. `tour` (mp4 with checks of every 10th
   frame), 12. `demo` (top-down build-up and highlight reel).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the contracts,
[docs/LEARNINGS.md](docs/LEARNINGS.md) for the problems each stage handles, and
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) for measured results.

## Licences of the models and packages

Checked on this machine on 14-11-26. "Verified" means read from the installed package metadata, a licence
file or a header on disk; "not verified" means no model card or licence file is on disk (the Hugging Face
cache holds weights and `config.json` only), so check the model card before redistributing.

| Component | Used for | Licence | Verified from |
| --- | --- | --- | --- |
| MVSAnywhere code and weights (`mvsanywhere_hero.ckpt`) | stereo depth (optional) | Niantic licence, **non-commercial use only** | `LICENSE` of the clone (verified) |
| Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`) | monocular depth | not verified | no model card on disk |
| Depth Anything V2 Metric-Indoor-Base (`...-Metric-Indoor-Base-hf`) | metric depth near the camera | not verified (the larger Depth Anything V2 models are, to my recollection, non-commercial; check the card) | no model card on disk |
| Mask2Former Swin-L ADE20K (`facebook/mask2former-swin-large-ade-semantic`) | POI labels, windows and mirrors | not verified | no model card on disk |
| DINOv2 base (`facebook/dinov2-base`) | image retrieval for SfM | not verified | no model card on disk |
| ALIKED (code header in `lightglue/aliked.py`) and its weights `aliked-n16.pth` | keypoints | code: BSD 3-Clause (verified); weights: not verified | file header |
| LightGlue (package `lightglue`, and weights `aliked_lightglue_v0-1_arxiv.pth`) | matching | package: Apache 2.0 (verified); weights: not verified | `METADATA` of the package |
| SDXL inpainting 0.1 (`diffusers/stable-diffusion-xl-1.0-inpainting-0.1`) | gap fill only | not verified (not in the local cache) | none |
| gsplat 1.5.3 | splat rasteriser | Apache 2.0 | `LICENSE` in the package (verified) |
| pycolmap 4.2.1 (COLMAP, global mapper) | cameras | BSD 3-Clause | package metadata (verified) |
| transformers 5.22, diffusers 0.42, accelerate | model loading | Apache 2.0 | package metadata (verified) |
| torch 2.14, torchvision 0.29 | compute | BSD-style (torch: Apache-2.0 AND BSD-2-Clause and others; torchvision: BSD) | package metadata (verified) |
| lpips 0.1.4 | LPIPS metric | BSD (classifier; licence text `UNKNOWN`); VGG/AlexNet weights not verified | package metadata |
| opencv-python-headless 5.0 | images | Apache 2.0 | package metadata (verified) |
| numpy, scipy, matplotlib, pillow, av | numerics, plots, video | BSD / PSF / MIT-CMU / BSD-3 | package metadata (verified) |
| plyfile 1.1.5 | PLY files | **GPL v3 or later** | package metadata (verified) |

## Benchmarks

```sh
uv run spacegen bench --data data/benchmarks --out runs/bench
```

This runs the Mip-NeRF 360 indoor scenes and Deep Blending with the standard
every-8th-image held-out split, using cameras from our own SfM.

## Tests

```sh
uv run pytest -q              # the CUDA tests need a GPU
uv run ruff check src tests
```
