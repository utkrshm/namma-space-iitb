# Fresh-SfM 3DGS harness

This harness is deliberately a post-SfM handoff, not a replacement for the
actual project's `spacegen sfm` stage. It never reads the old known-pose
baseline, aligned SILICA depth, reference depth, or patched 2DGS renderer.

## Contract and current limitation

The SfM stage must export an undistorted image directory, its final camera
intrinsics and world-to-camera poses, and a scene scale record. Before any GPU
stage can be launched, a project-specific adapter must produce the JSON input
manifest described below. There is no committed adapter for the actual
spacegen/SfM output yet: the repository checkout and stage interfaces are not
present in this workspace. Consequently this harness can validate orchestration
and handoffs, but cannot honestly claim that MVSA, SILICA, floor estimation, or
3DGS training is ready to run end-to-end.

Manifest fields: `scene_id`, `sfm_dir`, `images_dir`, `intrinsics`, `poses`,
`scene_scale`, `commands` (ordered mapping of stage names to argument arrays).
Every command receives `--manifest <absolute-manifest-path>` appended. Commands
must be argument arrays, not shell strings. Stages should include `mvsa`,
`silica`, `align`, `floor`, `prepare`, and `train`; the harness checks these
names, but does not invent implementations for them. `scene_scale` must declare
units and provenance, including uncertainty; calibrated gray-cell dimensions
must use this gauge and report uncertainty.

The future `align` adapter must align fresh SILICA predictions to fresh MVSA
depth in the same fresh-SfM camera grid, fitting only finite positive samples
with valid confidence/logs outside predicted nonreflective regions. It must
record the RGB undistortion/resampling transform and either transform SILICA
inputs/predictions consistently or rerun inference on the undistorted RGB.
Floor estimation must combine SfM and dense depth in this same scene gauge.
Training must use the unpatched, proper 3DGS renderer and apply reflective
prior override only after plane priors. `all_registered` admission skips the
30-track cutoff but still excludes video-isolated poses when every frame has a
timestamp (as in video input). Image-folder input without timestamps does not
run continuity exclusion. Reference-depth training is not permitted.

## Safe validation and invocation

From this directory:

```bash
python3 run_pipeline.py --help
python3 -m unittest -v
python3 run_pipeline.py --manifest /path/to/fresh-run.json --validate-only
python3 run_pipeline.py --manifest /path/to/fresh-run.json
```

Execution waits while the protected GPU-owner PID is alive (default
1542308; configurable), does not signal it, writes one log per stage, and
stops on the first failed command. It is intentionally not run as part of
implementation or validation.
