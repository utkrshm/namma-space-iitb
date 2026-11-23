# Round 2 architecture: WP3 depth contract

This document records the frozen preprocessing and WP3 depth decisions. The wider
capture-to-navigation design remains in [ARCHITECTURE.md](ARCHITECTURE.md). This
contract applies to **splat training on `r2/surface`**; other work packages keep
their existing depth interfaces until they are integrated separately.

## Pipeline boundary

```text
capture → frozen preprocessing / SfM → relative DA2 + MVSAnywhere
    → WP3 splat depth target → splat training and block merge
```

Preprocessing is frozen for this work. Frame stems, source-frame records and image
transform metadata must be retained. MVSAnywhere is the selected stereo backend;
its separate model environment, source and weights are external dependencies.
Mirrors and reflective surfaces require another evaluation pass.

## WP3 depth input and output

The public implementation is `spacegen.depth_fusion.splat_depth_prior`, exported
from `spacegen`. Its inputs are:

| Input | Contract |
| --- | --- |
| `depth/mvsa/<stem>.npy` | MVSAnywhere camera-Z depth in the SfM scene's arbitrary units; a two-dimensional depth-grid array. Finite positive pixels are valid; zero, negative and non-finite pixels are invalid. The file may be absent. |
| `depth/<stem>.npy` | Optional DA2 relative inverse-depth grid, on the same grid as MVSA. It is used only to fill MVSA gaps. |
| `depth/alignment.json` | Optional per-frame SfM fit for the relative mono grid: affine `a,b`, optionally a non-null tilted fit `a,b,c,d`. No metric-monocular depth is required for this WP3 target. |
| RGB image | Optional matching frame, resized to the depth grid to estimate texture for the fallback. Frame stems must match. |

Camera coordinates use OpenCV axes: x right, y down, z forward. Depth is camera-Z,
not ray length, in SfM units; pixels use the native depth grid with integer-centre
conventions. MVSA and mono arrays must be two-dimensional and have identical shapes;
the loader does not silently resample them. A shape mismatch is an error.

The result is `SplatDepth`: `depth`, `confidence`, `stereo_mask`, `fallback_mask`,
and the Boolean `fallback_activated`. Every finite positive MVSA value is copied
unchanged. Only invalid MVSA pixels can be filled by the stereo-first DA2-guided
fallback; unresolved pixels have depth and confidence zero. If MVSA is absent,
the fallback may use a valid fitted mono guide without stereo support. If neither
source supplies a grid, the function returns `None`.

Fallback is silent. Each new training invocation writes `depth_diagnostics.json`
in its training output directory, keyed by frame stem, with `fallback_activated`,
raw, filled and unresolved pixel counts and the grid shape. A frame with no depth
grid is recorded with fallback activated and null grid/unresolved count. The flag
indicates that missing/invalid MVSA required the fallback path; it does not claim
that every missing pixel was filled. Completed runs reused from disk retain their
existing diagnostics; use a fresh output directory to exercise the new contract.

Depth and normal losses consume the selected target; normal stencils crossing
invalid pixels or depth discontinuities are excluded instead of smoothing raw MVSA.
WP3 transient masking, seed selection and partition surface ownership use this
same WP3 target. Own-MVS and mono-first alternatives are retained as experiment
code, not WP3 training choices. `splat.depth_fusion=true` and
`splat.stereo_source="auto"` or `"mvsanywhere"` select the WP3 path; in this path
`auto` is an alias for MVSA, not an own-MVS fallback. The incompatible legacy
`depth_fusion=false`, other stereo-source selections, and target-replacing
`planar_prior=true` settings are rejected. Other WP APIs retain their existing
behavior.

The `round2` preset disables the target-replacing planar prior to satisfy this
contract. Its separate depth-stage `stereo=auto` setting is unchanged: if MVSA
is not configured upstream, that stage may produce own-MVS maps instead. WP3 does
not treat those maps as MVSA; it records and uses the DA2-guided fallback where
possible. Configure the MVSA subprocess and verify `depth/mvsa/` when raw MVSA
supervision is required.

## Scope and validation

The experiment history and rationale are in [DEPTH_EXPERIMENTS-R2.md](DEPTH_EXPERIMENTS-R2.md).
Unit and real-data CPU checks exercise source selection, raw-value preservation,
fallback, missing inputs, diagnostics, seed and normal handling. A 20-step GPU
training smoke on saved M-block data completed; its three MVSA grids were fully
valid, so it did not exercise gap filling. Full GPU training, complete multi-block
merging, reflection behavior and fresh end-to-end MVSAnywhere inference must be
verified separately; tests alone do not establish those results.
