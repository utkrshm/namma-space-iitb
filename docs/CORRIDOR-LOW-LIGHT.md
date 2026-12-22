# M Block corridor: low-light preprocessing and parallel COLMAP

This experiment asks two separate questions: do image adjustments recover more camera poses in
dim footage, and can overlapping CPU/GPU COLMAP runs save time while preserving a usable trajectory?
The pipeline entry point is `benchmark_low_light.py`; frame selection and luminance transforms live
under `src/preprocessing/` and the COLMAP benchmark lives under `src/sfm/`.

## Method

- **Input:** `data/videos/m-block-corridor.mp4`. The first window is 20–120 s, sampled at 2 fps;
  the second is 154–184 s, at 4 fps. The first window contains a transition from brighter frames
  to a dim stretch; the second probes a separate corridor stretch with closer frame spacing.
- Select the sharpest of up to four evenly spaced candidates per interval on original pixels.
  Save upright, 1280-long-side PNGs with matching names, source presentation timestamps, original
  luma and display rotation in `frames.json`. Use these exact frames and pixel coordinates in all
  variants; apply no crop or extra resampling.
- **Original:** unenhanced. **Gamma:** raise luma to the power 0.60 (normalized to [0,1]) to lift
  shadows globally. **CLAHE:** increase local luma contrast in 8×8 tiles with clip limit 2. Both
  transforms operate on Y in YCrCb, then convert to RGB for the image files.
- Compare single full runs on the GPU using the same SIFT budget, sequential matching window
  (ten neighbors), shared `SIMPLE_RADIAL` camera and incremental mapper. Record registered frames
  in the largest connected reconstruction, as well as unique coverage across all components;
  disconnected components are in different coordinate systems. The darkest quartile is selected
  once per window using median luma from the original frames.
- To benchmark parallelism, give the early subset to the GPU and the late subset to the CPU,
  with exact frame identities in the overlap. Both workers own separate databases. The CUDA build
  enables GPU SIFT extraction, matching and GPU bundle adjustment where supported; COLMAP still
  performs verification and parts of mapping on the CPU. The CPU worker cannot see CUDA devices.
- Align the two largest components using a 3D rotation, translation and scale (Sim(3)). Shared
  orientations constrain rotation even along a straight corridor, and center baselines constrain
  scale. Require at least six agreeing shared frames and at least 65% of the shared registrations.
  An agreeing frame differs by less than 5° in orientation and 5% of the shared center span
  (the 75th percentile of pairwise center distances). The benchmark rejects unalignable splits.
  The merge keeps the GPU pose on duplicates and transforms CPU-only poses into the GPU model's
  coordinate system. `merged_poses.json` contains camera centers, camera-to-world rotations and
  COLMAP intrinsics in the selected PNGs' pixel coordinates. Scale is arbitrary. The split native
  sparse models and databases remain available separately; the merge does not combine 3D tracks
  or do joint bundle adjustment.

Reprojection error is the mean pixel residual of the reconstructed points. A low value can occur
on a smaller or easier subset of observations. Agreement after alignment measures consistency,
not accuracy against an independently measured camera trajectory.

## Results

Full GPU runs; the darkest quartile is fixed across methods within each window.

| Window | Preprocessing | Poses in largest model | Darkest quartile in that model | Unique poses across components | Mean reprojection error | COLMAP stage time |
|---|---|---:|---:|---:|---:|---:|
| 20–120 s | Original | 62/200 | 20/50 | 106 | 0.543 px | 107 s |
| 20–120 s | Gamma | 63/200 | 20/50 | 82 | 0.568 px | 110 s |
| 20–120 s | CLAHE | **71/200** | **25/50** | **141** | 0.550 px | 314 s |
| 154–184 s | Original | 49/120 | 11/30 | 118 | 0.562 px | 53 s |
| 154–184 s | Gamma | 49/120 | 11/30 | 119 | 0.582 px | 66 s |
| 154–184 s | CLAHE | **85/120** | **12/30** | **120** | 0.590 px | 158 s |

CLAHE recovered nine more poses in the largest model, including five in the darkest quartile.
Its median SIFT feature count in that quartile rose from 532 to 2,137; geometry still split into
multiple components. The gain cost nearly three times as much COLMAP time. Gamma brightened the
image more uniformly but added no poses in the darkest quartile of this window. The image sheet
shows a pose recovered by CLAHE at 52.01 s: local contrast makes detail around the door, wall plate
and floor clearer, and also makes noise more visible. At 57.13 s (the darkest frame), all variants
registered the view.

In the darker 154–184 s window, CLAHE put 36 more frames into the main model, but there was only
one additional pose in the darkest quartile. Almost all original frames already registered in
some component, so the main gain was connecting more of the sequence. At 162.95 s, CLAHE recovered
a view where gamma mainly brightens the wall and CLAHE also brings out the corner and tile detail.

The first window split assigned 150 frames to the GPU and 90 to the CPU, with 40 duplicates.
None of the three joins passed: no duplicate frame registered in **both largest** components.
For the original images, the full GPU solve took 108.4 s wall time, the full CPU solve 155.4 s,
and the concurrent split 113.7 s. Gamma and CLAHE splits finished sooner than their respective
full GPU runs (100.7 vs 111.2 s and 270.3 vs 315.4 s), but without a joined pose set these are
not equivalent reconstructions. The small shared components in independently framed models
cannot connect two larger components with disjoint registrations.

**The shorter window stitched successfully with CLAHE.** It assigned 93 images to the GPU and
57 to the CPU with 30 duplicates. All 30 shared poses passed the fit (median difference 0.30% of
the overlap span and 0.08°). The merge kept 58 GPU poses and added 27 CPU-only poses, exactly
matching the 85 frame identities in the full GPU model. Against that full model, the median
aligned differences were 0.055% of its center span and 0.095°. Wall time dropped from **159.7 s
to 111.7 s** (1.43×, or 30% less), with one timed run per configuration. The original and gamma
short-window splits each shared only one registered pose and were rejected.

**Recommendation:** Try CLAHE as a fallback when low-light footage produces fragmented or sparse
camera coverage. It was roughly 3× as expensive as the unenhanced full GPU run in both windows;
the successful CLAHE split was faster than full GPU CLAHE, but slower than full GPU on the original
images. Choose split boundaries with a well-tracked overlap rather than assuming that duplicate
input frames will also register in both models. The test covers two windows of one capture and
does not have ground-truth camera motion.

## Reproduce

```bash
COLMAP_PYTHON="$HOME/micromamba/envs/colmap-build/bin/python"  # CUDA-enabled pycolmap 4.2.1
VIDEO=data/videos/m-block-corridor.mp4
OUT=outputs/m-block-corridor

uv run --no-sync python benchmark_low_light.py prepare "$VIDEO" "$OUT/low-light-frames" \
  --start 20 --end 120 --interval 0.5
uv run --no-sync python benchmark_low_light.py run "$OUT/low-light-frames" "$OUT/low-light-benchmark" \
  --colmap-python "$COLMAP_PYTHON" --overlap 40 --threads 8 --gpu-share 0.65 --cpu-full
uv run --no-sync python benchmark_low_light.py inspect "$OUT/low-light-frames" "$OUT/low-light-benchmark"

uv run --no-sync python benchmark_low_light.py prepare "$VIDEO" "$OUT/low-light-frames-154s" \
  --start 154 --end 184 --interval 0.25
uv run --no-sync python benchmark_low_light.py run "$OUT/low-light-frames-154s" "$OUT/low-light-benchmark-154s" \
  --colmap-python "$COLMAP_PYTHON" --overlap 30 --threads 8 --gpu-share 0.65
uv run --no-sync python benchmark_low_light.py inspect "$OUT/low-light-frames-154s" "$OUT/low-light-benchmark-154s"
```

Use new output directories for a fresh run. `report.json` contains per-stage timings, coverage
and alignments; `frames.csv`, `registration.png` and `comparison.jpg` show frame-level outcomes.
In the first saved report, `verified_pairs` is the number of COLMAP geometry records (including
rejected pairs); newer runs label this `pairs_tested` and separately count pairs with ≥15 inliers.
