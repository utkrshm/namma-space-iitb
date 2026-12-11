# New Home volumetric experiment

The delayed workflow reuses the original registered SfM and frame assets, but writes
fresh MVSA, DA2, SILICA, training, surface-mesh, and full-volume outputs to a unique
run directory under `outputs/openings/`. Its UTC not-before gate is enforced inside
`run_pipeline.sh` before source-data checks or model/environment imports; the external
two-hour sleep is not the only protection.

## Evidence and comparison policy

This experiment is **transductive**, not an independent evaluation. All capture
images are input to the source SfM solve. Downstream source views come from the
`all_registered` loader: it bypasses the 30-track cutoff, but skips video-isolated
poses when every frame has a timestamp; unregistered frames and non-finite poses or
intrinsics are also unavailable. Thus only admitted cameras are eligible for MVSA
source-view selection. The five captured comparison
views are sampled from that full capture, so they are not independent holdouts or an
independent benchmark. The pipeline records the admitted source-camera count and this policy
in `report.json`.

The comparison renders five captured views with their original RGB references and
five synthetic novel camera poses. A novel view has no captured source RGB and is
explicitly labelled as synthetic, with no ground-truth interpretation. The camera
manifest records each view's source/provenance and the mesh-render approximation.

## Persisted volume and mesh

The official production mesh script is run through `splat_mesh_with_volume.py`, which
preserves the complete fused TSDF and weights:

- `mesh/volume.npz`: lossless full `tsdf` and `weight` arrays, including zero-weight
  unknown voxels (unknown TSDF values must not be interpreted as observations).
- `mesh/volume.json`: array shape/dtype, voxel box, coordinate transform, source
  paths, and source-script revision.
- `mesh/mesh.ply` and `mesh/mesh.json`: the extracted full surface mesh and checks.

The fusion settings are an 8 m per-camera depth range, 0.05 m voxel size, 0.15 m
truncation, and 0.5 m volume margin. TSDF input views are rendered at a 320 px long
side; comparison panels are 640×480. The pipeline validates the NPZ archive, both
array headers, metadata agreement, and mesh outputs before reporting a verified volume.

For CPU rendering, the view-comparison script simplifies the full mesh to a
100,000-face budget. This is a comparison-render approximation only: the full mesh
remains at `mesh/mesh.ply`, is used for alignment and novel-camera collision checks,
and is not replaced by the simplified render mesh. Comparison panels label the
simplified mesh and show its rendered/source face counts; `camera_manifest.json`
records the face budget and raw mesh path.

## Outputs and safe validation

The run report records the transductive evidence policy, five captured and five novel
views, full-volume paths/status, and mesh/fusion parameters. The comparison ZIP contains
all nested comparison artifacts and `camera_manifest.json`; selected panels and
captured RGB references are also delivered individually when the Herdr pane context is
available. A failure report distinguishes a missing, in-progress, and verified volume.

Safe local checks (no experiment execution):

```bash
bash -n experiments/new-home-volumetric/run_pipeline.sh
bash experiments/new-home-volumetric/test_run_pipeline.sh
```

The delayed queue should invoke `run_pipeline.sh` only after its scheduled wait; do not
run inference, training, mesh extraction, or rendering as part of these checks.
