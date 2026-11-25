# Six missing-MVSA frames: frozen WP2 fallback

The six IDs are recorded in `six-frames.txt`, originally selected from the
earlier run's missing-file field, not its scores or masks. The source reconstruction uses supplied 3DRef poses;
`alignment.json` contains the accepted WP2 fits. WP2's `align_depth_maps` needs
at least 30 tracks observed in each camera, followed by its fit-quality gates.
All six have fewer than 30, so no fit is constructed and frozen
`splat_depth_prior` is invoked with no fit. Its `fallback_activated` flag only
means holes exist: see `filled_pixels` for actual output. SILICA alignment is
attempted only if the frozen fallback produces valid depth. No reference masks
or depths are read, and no previous scores are compared.

Run from `/home/utkarsh/r2-wt/depth/spacegen` using its WP2 environment:

```sh
uv run python /home/utkarsh/r2-wt/openings/experiments/mirror-seg-n-depth/silica/fallback_six.py
uv run python /home/utkarsh/r2-wt/openings/experiments/mirror-seg-n-depth/silica/test_fallback_six.py -v
```

The runner refuses to overwrite the named output directory. For a new run,
change `OUT` to a new directory first; preserve the existing results. If future
inputs produce a valid fallback, the existing SILICA fit uses predicted
segmentation only, 1000-to-500 nearest for disparity and segmentation, and
250-to-500 bilinear depth with invalid-neighbour rejection. Registration is
approximate. Output depth is camera Z in the supplied pose's metre scale;
invalid aligned values are NaN. No quality claim follows from fit availability.
