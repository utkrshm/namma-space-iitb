# Architecture

The pipeline converts one smartphone walk-through video of an indoor space into a web digital twin: a
photoreal Gaussian splat to walk through, a collision mesh, labelled places to search for, and routes that go
around obstacles. Scope and required outcomes are in [GOALS.md](GOALS.md). The code is in
[`src/live_capture`](../src/live_capture/README.md), which lists every script, setting and contract.

![Video to camera poses](../src/live_capture/docs/flowchart_1.png)
![Extra frames, depth and the splat](../src/live_capture/docs/flowchart_2.png)
![Collision mesh, labels and the web scene](../src/live_capture/docs/flowchart_3.png)

## Stages and contracts

| # | Stage | Input | Output |
|---|---|---|---|
| 1 | Keyframe selection | `video.mp4` | sharp keyframes with frame ids and timestamps (`frames/frames.json`) |
| 2 | Features and retrieval | keyframes | ALIKED + LightGlue matches between neighbours, DINOv2 revisit pairs |
| 3 | Pair checks and calibration | matches | COLMAP database of verified pairs; calibrated intrinsics; false loop closures removed |
| 4 | Global solve | database | one connected sparse model (camera poses, 3D points) |
| 5 | Refinement (optional) | sparse model, `track.json` | poses corrected for drift with device motion and level floors |
| 6 | Extra keyframes | posed keyframes, video | the frame between every pair of keyframes, posed by PnP |
| 7 | Depth | posed frames | one fused depth map per frame (multi-view, glass, single-image), with confidence and source |
| 8 | Gaussian splat | frames, poses, depth | trained splat, poses refined against it, fine-tuned splat (`checkpoint.pt`) |
| 9 | Collision mesh | poses, depth | near + far TSDF mesh, double walls carved, walking path cleared, optional door panels |
| 10 | Labelled places | keyframes, poses | vision-language detections triangulated, verified and cleaned into labelled places |
| 11 | Scene bundle | splat, mesh, labels | compressed SOG splat, floor-frame GLB collider, navigation graph, walkable grid, minimap, labels |
| 12 | Web viewer | scene bundle | walkthrough, label search and obstacle-aware routing in the browser |

## Coordinate frames and units

- Stages 1 to 10 use COLMAP conventions: world-to-camera poses, OpenCV camera axes (x right, y down, z forward).
- The scene bundle is written in a floor frame: floor at height 0, gravity down, the walkable grid on the floor.
- Units are metres; the scale and gravity come from the device tracking log when one is present.

## Design choices

- **Global solve with pair filtering.** Retrieval pairs must be supported by neighbouring frames and agree with
  the sequential rotation chain, which stops repetitive corridors from closing false loops.
- **Device motion as a local prior only.** The phone's tracking drifts over long walks, so it constrains motion
  between neighbouring frames and gravity, never absolute positions.
- **Depth fusion before training and meshing.** One fused, multi-view consistent depth per frame drives both
  the splat's depth prior and the TSDF mesh, so the walkable geometry and the picture agree.
- **Single-block training, then pose refinement.** One splat for the whole space, then each camera is
  re-aligned against it and the splat is fine-tuned on the corrected poses.
- **Collision mesh separate from the splat.** The mesh is built from depth, not from Gaussians, so walls stay
  solid where the splat is thin.

## Earlier designs

The planned architecture from earlier rounds (VGGT perception, multi-view refinement) is kept in
[archive/ARCHITECTURE-planned.md](archive/ARCHITECTURE-planned.md) and [archive/REFINEMENT.md](archive/REFINEMENT.md).
