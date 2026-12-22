# M Block corridor — full-capture CLAHE run

**Outcome: stopped at the SfM quality gate.** The best completed full-capture model assigned poses to all 1,180 selected frames, but its camera path contains implausible jumps and displaced stretches. No downstream artifacts were generated from it.

## Input and visual review

- `data/videos/m-block-corridor.mp4`: 38,787 source frames over approximately 647 seconds. SpaceGen selected 1,180 keyframes and applied CLAHE to luminance after selecting and rotating the frames. Frame identities and timestamps are in the run's `frames/frames.json`.
- The preprocessing sheet compares five exact source frames with their CLAHE versions. In the darkest shown frame, median luma went from 19 to 33/255. Wall and stair-floor detail became more visible, as did grain. Brighter frames show stronger contrast on tile, wood and reflections. This was enough to try SfM but did not establish better correspondence accuracy on the full capture.
- The full Global COLMAP model contains 341,476 sparse points and has a mean reprojection error of 1.36 px. The native continuity check flagged 22 abrupt steps and 115 isolated or locally displaced poses. The largest flagged step was 27.6 times the median adjacent step over just 0.67 s of capture time. In the top-down plot, clusters of cameras sit well outside the main path and are connected to it by long straight jumps. The positions are not credible enough to fuse depth or place POIs, despite the apparently good coverage and reprojection error. A delegated independent review reached the same stop decision. Repetitive corridor structure is a possible contributor, not an established cause.
- The sequential-only reference also registered all 1,180 and showed large variations in neighboring pose steps. The incremental retry did not produce a completed alternative before the stop. The global model is preserved for diagnosis, not accepted for training.

## Run timings

| Stage | Wall time | What the number covers |
|---|---:|---|
| Frame selection and CLAHE export | ~1 h 23 min 38 s active | Initial attempt reached its 1-hour watchdog; checkpoint recovery took 1,417.9 s. Excludes idle time between attempts. |
| ALIKED extraction | 153.7 s | Exact logged time for 1,180 frames. |
| LightGlue matching | ~15 min 46 s | 18,002 candidate pairs; estimate from descriptor-cache and final pair-file timestamps, includes pair preparation and output writes. |
| COLMAP global reference mapping | 1,669.5 s | Sequential-only mapper call, excludes database verification. |
| COLMAP global main mapping | 1,418.3 s | Mapper call after loop filtering, excludes database verification. |
| SfM invocation through stop | ~1 h 35 min | Includes ALIKED, retrieval and matching, verification, both global mapper calls and the interrupted incremental retry. Rows above are included in this time. |
| Depth fusion, mesh, splat training, POI tagging, web export | Not run | Stopped at the camera-pose gate. |

## Evidence and next step

Run directory: `outputs/m-block-corridor/clahe-full/`. Raw logs are `01-ingest-sfm.log`, `01-ingest-recovery.log`, `02-sfm.log` and `log.txt`. See `review-ingest/corridor_ingest_review.jpg` and `review-sfm-provisional/corridor_global.jpg`; the latter plots the completed global solve, not the interrupted retry.

The next experiment should isolate pose failures before rerunning the expensive stages: solve shorter, well-tracked sections and validate their common cameras and corridor geometry, then test whether they can be joined without the implausible jumps. The earlier short CLAHE split showed that such a join can work when both models register the same overlap.
