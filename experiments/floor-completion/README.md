# Coffee Room floor completion experiment

This is a runnable comparison harness. It does not alter the capture or train a
Gaussian splat. The capture default is
`/home/utkarsh/data/room_datasets/coffee_room/iphone/long_capture`.

## Evidence rules

The comparison must retain frame IDs and record, per frame, the pose/depth source
and its provenance. Prefer `reference_depth` when present; it is rendered from
the reference mesh and is therefore an input/evidence source, not independent
ground truth. Otherwise use explicitly configured WP2 MVSA z-depth when available;
never synthesize absent maps or assume uncalibrated DA2 relative depth is metric.
Admit floor evidence only when source, validity,
and support are recorded. Any footprint must be bounded by admitted evidence,
not an unbounded convex hull. Compare supplied MuSHRoom poses and independent SfM
poses only after independently anchored Sim(3) alignment; report alignment
anchors and reference mesh/depth scoring separately.

No result should be described as validated when required inputs or independent
anchors are unavailable. Explicitly state missing inputs and evidence limits.

## Existing floor estimator

The floor baseline in this harness is the supplied-pose reference-depth cloud
passed to `spacegen.floor.estimate_floor`; the recovered candidate uses the
same estimator on the aligned independent-pose cloud. This compares pose/depth
agreement and is not an independent validation of WP3a.

## Run

The runner calls the local, pycolmap-4.2-compatible image-only `pipeline_sfm.py`
unless an existing independent COLMAP model is supplied. Outputs are created
once in a new run directory (existing paths are rejected):

```bash
./run_experiment.sh /home/utkarsh/namma-space-iitb-vyas/outputs/floor-completion/my-run \
  --max-frames 8 --anchor-threshold 0.08
```

Use `--sfm-model MODEL_DIR` to skip fresh SfM. Optional WP2 MVSAnywhere
z-depth maps can be provided with `--wp2-mvsa-dir DIR`; declare whether those
arrays use `--wp2-mvsa-units sfm` (default, scaled by the fitted Sim(3)) or
`meters`. For each frame, reference depth is preferred; MVSA is only a fallback,
and the selected identical map is used by both pose arms. Frames without either
source are dropped and counted. DA2 relative-depth maps are not admitted without
metric calibration. Set `SEND_TELEGRAM=1` to send only the floor-comparison
composites, common-basis footprint, and `report.md` to the inherited
`HERDR_PANE_ID`; raw masks are retained locally, not sent.

The benchmark prepares per-image reprojection evidence, strong anchors, and
continuity using the same rules as the production loader, then runs WP3a
`spacegen.sfm.solve.pose_admission` per SfM image. It reports those decisions
alongside the legacy `has_pose`/30-point baseline and uses evidence-admitted
cameras for a center-only Sim(3). Alignment inliers are not used to select
comparison frames. Real timestamps are used if the source metadata provides
them; the current Coffee Room transforms contain frame order but no timestamps,
so temporal continuity is reported unavailable rather than fabricated.
Supplied OpenGL camera-to-world transforms
are converted with `c2w @ diag(1,-1,-1,1)` and validated as finite homogeneous
poses. SfM camera models and intrinsics are checked for PINHOLE.

For identical selected valid frames and identical sampled reference-depth
depth-evidence pixels, the harness makes separate clouds under the supplied and
aligned SfM cameras, then calls real `spacegen.floor.estimate_floor` for both.
Reference depth stays in metres: Sim(3) gauge scale affects camera centers, not
reference depth. Optional MVSA z-depth in SfM units uses that scale identically
for both arms.
The fixed floor-only score subset is selected near the supplied-pose baseline
plane and reused for both scores; this is not an independent truth set. Cell
footprints keep only points near their estimated plane and share a common basis,
origin, and grid. Plane overlays are restricted to supported cells and are
occlusion-masked against measured depth. All figure masks and images are saved
under `figures/`; depth panels share 0.2–8 m limits.

Reference depth is mesh-rendered input evidence, not independent ground truth,
because both candidate clouds reuse the same maps. The supplied transform file
labels its camera as OPENCV but contains only fx/fy/cx/cy, so the reported
pinhole projection cannot apply lens distortion correction. WP2 depth is not
used when absent; unsupported frames are reported and dropped. This is not
held-out validation, surveyed metric truth, or evidence of continuous floor
coverage.

The end-to-end smoke test uses a temporary capture containing eight real frames
(`frame_00170`–`frame_00177`) and their real reference depths, then runs fresh
image-only feature extraction, sequential matching, mapping, and the benchmark.
It does not change the original capture or send Telegram messages.
