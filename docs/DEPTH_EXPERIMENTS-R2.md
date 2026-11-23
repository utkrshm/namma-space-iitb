# Round 2 depth experiments and decision

## Decision

For WP3 splat training, use **raw Niantic MVSAnywhere depth wherever valid** and
silently fill its missing pixels with the independent stereo-first, DA2-guided
fallback. Raise a per-frame fallback flag; do not silently substitute our MVS or
the old mono-first prior. Preprocessing and this WP3 depth decision are frozen for
now. Mirrors and reflections remain open work. The production boundary and precise
data contracts are in [ARCHITECTURE-R2.md](ARCHITECTURE-R2.md).

The fallback starts with the valid MVSA pixels and a relative DA2 inverse-depth map
fitted to SfM observations. It identifies locally consistent stereo samples, uses
them to fit the monocular shape in nearby windows, and falls back toward the fitted
monocular shape where stereo support is weak. WP3 uses this result **only at invalid
MVSA pixels**; the original valid MVSA depths are copied unchanged. If neither the
stereo nor a usable fitted guide can provide a value, the pixel remains invalid.

## Evidence and limits

The choice is an engineering decision informed by the comparisons below, not a
claim of a universal accuracy winner. Error values use the support and aggregation
specified for each experiment; they must not be compared across different masks or
calibration protocols as if they were the same measurement.

### WP2 priors and boundary behavior

The original WP2 audit compared the prior used at that time with monocular-guided
fusion using own MVS and MVSAnywhere on Vyas room, M-block and New Home. It found
that dense MVSA provided broad coverage but its derived normals varied on blank
walls; fusion generally reduced large normal spikes. Subsequent comparisons showed
that smoothing and resampling can also weaken visible depth boundaries. The raw
versus fused New Home splat probe found competitive results for raw MVSA; a true
depth discontinuity is not itself an error.

### Coffee Room reference-depth comparison

The MuSHRoom Coffee Room iPhone long capture contains 391 RGB frames and 38 listed
test frames, of which 35 have Faro mesh-rendered reference depth. The independently
estimated camera component registered 296 images and supported 27 of those tests;
the supplied-pose track supported 34 matched tests. Test RGB images participated in
the reconstructions, and supplied poses also underlie the reference rendering. These
are single-scene, transductive comparisons, not independent generalization tests.

The initial Coffee Room `mono_first` and `stereo_first` rows used **our MVS**, not
MVSAnywhere. Corrected MVSA-fed experiments were subsequently run. On the same dense
reference-valid pixels, median frame-mean absolute-relative error for the independent
27-frame track was **1.78% raw MVSA, 1.87% MVSA mono-first, and 1.83% MVSA
stereo-first**. These are reference-calibrated measurements, not proof of absolute
scale recovery. MVSAnywhere's inference pose normalization also used a non-test
metric-model/SfM scale vote. Its historical checkpoint load had auxiliary-weight
warnings; the exact historical checkpoint identity was not fully verified.

DA3 was evaluated with distinct multi-view inputs and official input-pose alignment.
On the 27-view dense comparison its median frame-mean absolute-relative error was
**2.175%**, versus **1.779%** for MVSA; DA3 and the baselines had different calibration
procedures and native processing, so this is not an equal-prior model ranking. The
earlier unaligned DA3-context result is a different protocol and must not be substituted
for this pose-aligned result. Own MVS was sparse; its error on valid pixels cannot be
ranked directly against dense full-image scores.

The original R1 depth-alignment and splat-training code was also run for 30,000 steps
using reused camera and relative-depth inputs. Its rendered depth is a different kind
of output from an input prior, and that hybrid was not a full rerun of the original
pipeline. The Faro reference is rendered from a registered mesh rather than a direct
depth measurement at every pixel. Full metrics, masks and frame-level results remain
in the external evaluation artifacts under `outputs/evaluation/coffee_room_long/`.

## Code inventory and use

The retained experiment code is under `experiments/depth_experiments/`:

- `stereo/`: independent stereo-first and earlier mono-first/own-MVS comparisons.
- `coffee_room/`: MuSHRoom camera preparation, depth evaluation and corrected MVSA
  versus DA3/fusion comparisons; `coffee_room/mvsa_fusion_corrected/` contains the
  corrected MVSA-backed arms.
- `da3/`: earlier multi-scene DA3/MVSA benchmark, isolated uv dependency group and
  pinned-model validation.
- `provenance.json`: source revisions and hashes; `mvsa_provenance.py` and
  `mvsa_offline.py`: model-input provenance checks.

Experiment code requires the real external capture, model checkouts, compatible
environments and model weights. It does not include those files, model predictions,
videos, images or image-only generators. Niantic's MVSAnywhere license is
non-commercial; inspect the upstream license and checkpoint terms before use. The
existing Coffee Room runner has capture-specific dimensions and is not a general
dataset framework. Fresh full GPU inference has not been rerun after relocation.

From the repository root, run the CPU experiment tests with the existing SpaceGen
environment:

```bash
uv run --no-sync --project spacegen python -B -m pytest -p no:cacheprovider experiments/depth_experiments -q
```

The isolated DA3 dependencies are in `experiments/depth_experiments/da3/pyproject.toml`:

```bash
uv sync --project experiments/depth_experiments/da3 --locked --group da3
```

## Follow-up

Validate the final WP3 prior in a fresh real GPU training run and a complete
multi-block merge. Assess mirror and reflection geometry separately. Evaluation
code developed from `master` remains on its separate `evaluation` branch; its
cross-history integration into the R2 branch is deferred.
