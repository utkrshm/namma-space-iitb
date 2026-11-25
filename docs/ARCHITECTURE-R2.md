# Round 2 architecture: WP3 depth contract

This document records the frozen preprocessing and WP3 depth decisions plus the
25-11-26 adopted WP4-to-WP3b handoff. The wider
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
The SILICA-based reflective-surface handoff below is adopted but not yet
integrated into this branch's production trainer.

## Adopted reflective-surface handoff to WP3b — implementation pending

Use SILICA's predicted glass/reflective mask and relative disparity; align its
disparity to available WP2 depth in predicted non-reflective pixels, not to test
references. On valid predicted reflective pixels, use the aligned **physical
surface camera-Z** as the depth-regularization target. Outside that mask, retain
the WP2 raw-MVSA and DA2-guided invalid-pixel fallback contract below. Record
failed fits, invalid pixels, source and transforms explicitly; the relative
output alone is not metric depth.

For RGB supervision, replace SILICA-masked reflective regions with consistent
grainy gray cells **2.5 cm (0.025 m)** wide, colors `#D3D3D3` and `#A9A9A9`.
Convert cell size using the documented scene scale; retain original images,
frame IDs, poses, timestamps and image-grid transforms. A model mask may miss
mirrors or include foreground objects, so visibility and mask correctness require
validation. This trades reflective appearance for a physical surface target.

Ensure WP3b consumes the selected target even where any plane prior would
otherwise overwrite it. Avoid introducing reflected SfM seeds or newly learned
ghost geometry. The WP4 3DRef splat trials were experimental and did not prove
that the gray target was faithfully reconstructed; full integration and
independent capture validation remain open.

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
and the Boolean `fallback_activated`. Within this existing WP2/WP3 loader,
every finite positive MVSA value is copied unchanged. Only invalid MVSA pixels
can be filled by the stereo-first DA2-guided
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

## Scope and validation

The experiment history and rationale are in [DEPTH_EXPERIMENTS-R2.md](DEPTH_EXPERIMENTS-R2.md).
Unit and real-data CPU checks exercise source selection, raw-value preservation,
fallback, missing inputs, diagnostics, seed and normal handling. A 20-step GPU
training smoke on saved M-block data completed; its three MVSA grids were fully
valid, so it did not exercise gap filling. Full GPU training, complete multi-block
merging, reflection behavior and fresh end-to-end MVSAnywhere inference must be
verified separately; tests alone do not establish those results.
