# Coffee-room Faro depth evaluation

Scope: only MuSHRoom `coffee_room/iphone/long_capture` predictions evaluated against
Faro mesh-rendered reference depth at the latest available stage per method. No
other dataset, SfM-only proxy or invented
result is included. Faro depth is a registered mesh render using dataset cameras,
not direct per-pixel sensor truth. Values are camera-Z; metres are used after the
documented calibration. Correlated frames and imperfect mesh, registration,
occlusions, intrinsics and resampling limit interpretation.

`DEPTH_EVALUATION.csv` is the method-column table. Dataset repeats in every row;
experiment, track, split, mask, metric and unit distinguish protocols. Each numeric
cell has a method-keyed absolute path and notes in the two JSON columns. Missing
method/metric cells read `unavailable`. `DEPTH_EVALUATION_LONG.csv` contains one
method/metric per row and is the updater's append-preserving source. No formulas.
Metrics labelled `mean_frame` or `median_frame` aggregate per-frame values equally;
pixel quantiles are first computed per frame. Counts are footprints, not independent
samples. Full-valid, common, strata and normal-stencil masks must not be interchanged.
The column labels say **Apple Depth Pro 2 — metric monocular depth**, not Apple
Vision Pro (the latter is a headset, not this model); they distinguish independent
stills, bilateral smoothing, temporal video and train-reference calibration. The
long file retains the source method keys for exact traceability.

DA2 means **Depth Anything V2 Small relative monocular inverse depth**, fitted to
SfM and inverted for the `relative_mono` arm and used as the guide in the fusion
arms. `metric_mono` is **Depth Anything V2 Metric Indoor Base** (Hugging Face),
an original-image metric-mono baseline in metres. The metric-near-assisted legacy
variants use metric mono converted to scene units per image via SfM points; this is
not physical metric calibration. The newer six-arm MVSA/DA3 fusions use the DA2
relative guide, with metric assistance disabled. Earlier unprefixed mono-first and
stereo-first methods are explicitly labeled **Our MVS**; corrected Niantic and DA3
fusions have separate labels. Shared models and SfM mean the arms are not independent.

## Protocols and sources

* `mvsa_da3_fusion/scores.json` and `REPORT.md`: six real Niantic MVSA/DA3 raw,
  mono-first and stereo-first arms, 27 exhaustive-track reference-backed views.
  Six-arm depth intersection and the smaller six-arm normal stencil are distinct.
  Textureless is RGB Sobel <20; depth boundary is Faro relative jump >10% dilated
  one pixel. DA3 raw is already official pose-aligned. Earlier unprefixed
  `mono_first`/`stereo_first` arms used **own MVS**, not Niantic. The six arms use
  a common frozen 0.46693190932273865 m/SfM-unit scale fit on 269 non-test Faro
  frames using own-MVS. DA3 uses input-pose alignment; cached Niantic pose scaling
  includes a non-test metric-model/SfM vote. These are not equivalent model priors.
  The 15 paired comparisons are from the same JSON `paired` object. A row's
  `mask` appends `__comparator_<source-method-key>`; the populated method column
  is the first arm. Wins/losses/ties count frames on which the first arm's mean
  AbsRel is lower/higher/equal; `paired_median_frame_mean_absrel_method_minus_comparator`
  is the median of per-frame differences, **first minus comparator**, so negative
  favors the method. These are descriptive, correlated views, not independent trials.
* `apple_depth_pro2/scores.json` and `REPORT.md`: 27 independent stills, Apple
  Depth Pro 2 S absolute metric raw and optional bilateral smoothing plus DA3 and
  MVSA baselines. Apple estimates per-image focal length without camera input or
  fitted scale; the other arms use SfM poses and the frozen train-Faro scale.
  Bilateral filtering is depth-only, not raw or geometry-aware. Official model
  weights are licensed for non-commercial research.
* `apple_depth_pro2_video/scores.json`, `summary.csv`, `calibration.json` and
  `REPORT.md`: actual official unbuffered video inference over 391 ordered input
  images, **scored on 27** held-out test views only. Absolute output and an
  additional 0.9932021200656891 scale fitted on 269 non-test Faro frames are
  separate arms. Calibration is transductive: training predictions can use prior
  test RGB. Video uses temporal attention and a shared focal estimate; the still
  run uses per-image focal estimates. No temporal stability metric was measured.
* These three protocols are kept separate despite verified common pixel support.
  All 27 frame IDs matched, and each saved common mask was checked elementwise
  across the six-arm, Apple still and video NPZ files: each numpy array has shape
  **(249, 185) in (height, width)** and the total is 1,243,755 common pixels.
  Some prose reports describe 185×249; the actual saved array shape is authoritative.
  No mask alignment or resampling was assumed from matching totals alone.
* `mvsa_fusion_corrected/{supplied,exhaustive}/scores.json` and `REPORT.md`: the
  latest available nine-arm reference-resolution evaluation of the **own-MVS fusion**
  variants, not the six-arm grid protocol. Only own-MVS fusion arms are retained;
  the superseded MVSA rows are omitted. It has 34 supplied and 27 exhaustive matched
  frames. Reported metrics are equal-frame aggregates from per-frame JSON.
* `REPORT.md`: reviewed v2 per-arm full-valid, common-all and own-MVS-gap tables,
  34 supplied / 27 exhaustive matched frames. Only the DA2-relative, DA2-metric and
  own-MVS baselines are retained because they are not in the latest six-arm score.
  Values preserve report rounding and have different masks and scoring grids.
  Supplied camera poses are reference-conditioned. A matched frame count does not
  imply nonempty support for every method/region; unavailable gap is not zero.

Earlier separately calibrated or unaligned DA3 comparisons and R1 hybrid rendered
scores are intentionally excluded, as are prior versions of methods already measured
in the latest six-arm evaluation. This is not an inventory of historical results.

All tracks use test RGB in SfM or context; held out means **test reference depth**,
not images. Reference depth is not used to fit on test frames. Frame source, exact
training sets, pooled pixels, native masks and uncertainty caveats are in the cited
reports and JSON; this table does not assert exhaustive coverage of unreported metrics.

## Maintenance

From `/home/utkarsh/evaluation-r2`, run
`uv run --no-project python evaluation/update_depth_evaluation.py`.
For a new genuinely Faro-scored coffee-room run, create a long-format CSV with the
same header, existing absolute evidence paths beneath `outputs/evaluation/coffee_room_long`,
explicit mask/metric/unit and the Faro provenance sentence, then run
`uv run --no-project python evaluation/update_depth_evaluation.py --add /absolute/path/new.csv`.
Duplicate keys, other datasets, proxy metrics, absent evidence, independently edited
wide tables and changed indexed values are rejected; existing rows are preserved.
The caller must verify submitted evidence really supports each new value and mask;
path and provenance validation alone cannot establish scientific validity. Run
`uv run --no-project python -m unittest discover -s evaluation -p test_depth_evaluation_table.py`.
