# Six excluded cameras: supplied-pose MVSA

The isolated experiment does not change the full baseline or production WP2.
`load_solution(min_points=0)` retained 543 cameras after its continuity filter;
all six targets survived. Every retained camera pose was compared to the
`sfm/known_poses` supplied-pose model; maximum absolute matrix difference is
recorded in `selection.json`. These are OpenCV camera-to-world transforms in
the metric 3DRef coordinate system, with the baseline rigid frame transform and
one metre per unit. Intrinsics use the same pixel-corner adjustment as the
existing export adapter. The selection ranks shared triangulated tracks first,
then proximity to 0.2 m, among views 0.03–1 m apart and at most 30 degrees
between forward axes; source IDs, baseline, angles and shared counts are saved.
Pose proximity is not proof of overlapping visible surfaces; in particular one
target has no shared tracks with either source.

Niantic MVSA hero checkpoint (`5bd49bba0992aa56060e1aa3bb40b2150b04726f`
source, checkpoint SHA256 `00878bab903b1d384cd6bb9ea092e247a9036d429cb8bcc3d6dc81f67e556d`)
ran once on the otherwise idle RTX A4000, 640 long side, 2–6 source views.
The loader uses the existing depth checkout inference adapter. Its initialization
logged missing separate DA weights; the upstream inference loader subsequently
loads the pretrained MVSA checkpoint. See `infer.log`. MVSA takes RGB, intrinsics
and supplied poses only; no reference depth or segmentation is used. The
SILICA alignment uses its existing predicted glass mask and disparity, not any
reference label or depth. Approximate grid registration matches the earlier
experiment. No glass-specific accuracy claim follows from the fit.

Raw depth arrays are float16, 250×250 camera-Z metres; aligned SILICA arrays
are float32 500×500 camera-Z metres, with NaNs for nonpositive fitted disparity.
Each side-by-side PNG uses a shared per-frame color scale clipped at the 98th
percentile for display, not for the arrays. White is invalid. In the
1689496544.994667 map, the 11,041 invalid aligned pixels are apparent; inspect
the fit and treat its large extrapolations cautiously. These are predictions,
not ground truth; no reference depth was loaded or shown.

The comparison-baseline runtime environment was removed during cleanup. The
commands below show the intended handoff in the existing WP2 project environment;
**MVSA dependency compatibility in that environment has not been reverified**.
To reproduce without overwriting the original, choose a fresh output path (the
directory must not already exist), then run sequentially, with the GPU otherwise
idle:

```bash
export KNOWN_POSE_OUT=/home/utkarsh/r2-wt/openings/outputs/openings/silica/seq1/known-pose-mvsa-six-rerun
cd /home/utkarsh/r2-wt/depth/spacegen
uv run --no-sync python /home/utkarsh/r2-wt/openings/experiments/mirror-seg-n-depth/silica/known_pose_six.py prepare
uv run --no-sync python /home/utkarsh/r2-wt/openings/experiments/mirror-seg-n-depth/silica/known_pose_six.py infer
uv run --no-sync python /home/utkarsh/r2-wt/openings/experiments/mirror-seg-n-depth/silica/known_pose_six.py finish
uv run --no-sync pytest /home/utkarsh/r2-wt/openings/tests/mirrors/test_known_pose_six_outputs.py -q
```

The integration test checks the original output directory, not the rerun path;
it verifies six real outputs and recomputes their fits. The MVSA weights are
non-commercial; check upstream licensing before use. Repository-wide Ruff
currently reports unrelated pre-existing errors, including upstream checkouts;
the new script and integration test pass targeted Ruff checks.
