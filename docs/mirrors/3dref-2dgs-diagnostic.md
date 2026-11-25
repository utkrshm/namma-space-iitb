# 3DRef 2DGS diagnostic — intermediate checkpoint

The 30 training-view comparisons inspected for this diagnostic came from one
2DGS checkpoint, step **15,001**, SHA-256
`2108e83cfe5ecce1f8e511e961c0a4116818b49f75177408844ed0d2da8c3bbb`.
All use supplied camera poses and the saved per-frame training color correction.
Fifteen representative comparisons were sent; the temporary comparison images
are not retained. They are not held-out evaluations or the final checkpoint.

The visual check found broad softening outside reflective masks, large bright
and blurred splats around dark corridor walls, and failure to reproduce gray
masked glass on several views, e.g. `1689496440.828000` and
`1689496492.953000`. Frame `1689496474.453000` has no valid metric depth target
under the actual current prior and was included explicitly. In several cases,
rendered expected depth is smoother or differs from the training target; that
target is an estimate, not ground truth. The visual evidence alone does not
identify a unique root cause or establish final 2DGS quality.

Depth-grid trace: input RGB is 1000×1000; frozen WP2 DepthConfig sets
`downscale=4` and DA2 input/output contract is therefore 250×250 for these
frames. MVSA receives a 640-pixel input (`mvsanywhere_long_side`) and its
output is explicitly resized to the DA2/job depth grid, 250×250. SILICA native
outputs here are 1000×1000, and the experiment explicitly resamples them to
250×250 for fitting, fusion and supervision. The trainer renders RGB at
512×512 but downsamples rendered depth to the prior grid for depth loss.
This is an implementation/configuration and compatibility decision, not a
demonstrated hard limit of any of these models.

Floor probe: `wp-baseline/scene_frame.json` records `floor_found=false`,
20,354 SfM points, 0 dense points and 5,556 candidate points. Its seven
candidate layers were all rejected by the `MIN_CONTRAST=2.0` density rule;
the highest contrast was about 1.776. The baseline's `wp2.py` called
`estimate_frame(..., tracks=tracks)` without `dense` before MVSA inference.
This establishes why this call rejected all candidates, not the exact physical
cause of the insufficient contrast.

A separate read-only replay using `floor.dense_points` on the saved MVSA maps
(40,000 sampled predicted points plus the same SfM points) returned a candidate
floor with contrast 2.442, normal `[0.124610, 0.056746, 0.990582]`, offset
−1.18019 and camera height 1.851 scene units (metres under the supplied-pose
scale). The dense prior is model output, not independent ground truth, and the
candidate has not been independently validated as the real floor. Its normal
is about 0.92° from the original fallback-up vector.

The 2DGS viewer initializes with unlevelled captured camera pose 0. Relative
to the dense-derived candidate normal, the initial camera's projected up is
rolled about −7.54°; that value is conditional on the unverified candidate
normal. This is evidence of a likely viewer-horizon component, not proof that
the reconstructed floor itself is flat. Neither the saved scene frame nor
the original input capture was modified by the replay.
