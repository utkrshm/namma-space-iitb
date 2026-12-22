# Local project: Gaussian object editing, geometry and navigation

## What is actually supported today?

### Takeaway
The checked-out Gausswalk viewer has real splat picking (Spark raycast), and the broader browser viewer has manual POI/room selection and edits; these do **not** amount to selecting, moving or removing Gaussian objects. Separate worktree snapshots add a GLB triangle mesh that genuinely drives free-fly collision and floor/ceiling limits, but it is an auxiliary geometry asset, not an editable splat-derived object model. Treat persistent splat object editing and synchronized geometry/collision as new work.

### Cited Findings
- `/home/utkarsh/r2-wt/web-rooms/src/viewer.ts:79-90` defines `pick(clientX,clientY)` using `THREE.Raycaster` against Spark's `SplatMesh`; it returns only the hit point, not Gaussian identity, segmentation, or an editable object. The earlier main viewer at `/home/utkarsh/r2-wt/viewer-app/src/viewer.ts:48-77` loads/disposes one whole SplatMesh and has no pick method. [web-rooms viewer](file:///home/utkarsh/r2-wt/web-rooms/src/viewer.ts#L79-L90)
- `/home/utkarsh/r2-wt/web-rooms/src/rooms/collision.ts:1-17,57-80,85-158,255-280` implements a real sphere-vs-triangle collision collider, body band, 2D spatial buckets, floor/ceiling height limits and sliding movement. `/home/utkarsh/r2-wt/web-rooms/src/rooms/mesh.ts:1-8,10-30,54-76` loads GLB triangles and transforms floor frame into viewer space. The GLB is authoritative for the collider; the splat is explicitly only the picture per `/home/utkarsh/r2-wt/web-rooms/README.md:62-65`.
- Evidence is branch/worktree-specific: `/home/utkarsh/r2-wt/web-rooms` is branch `vyas-round-2-rooms`, HEAD `7713201`, with uncommitted modifications in `index.html`, `src/main.ts`, and `tools/scenes_r2.toml`; commits `4c20787` and `a54721a` introduce rooms/collision and free-fly collision, and `96710cf` adds the optional collision mesh scene contract. Another `web-site` snapshot is separately documented; do not assume every worktree/production pipeline contains the newer work. `/home/utkarsh/namma-r2` is branch `vyas-round-2-test`, HEAD `##` (git output identifies latest commit `96710cf`), and not the same branch/history as `r2-wt` root. Its dirty `r2env.sh` was left untouched.
- Selection already exists for semantic navigation entities: `/home/utkarsh/r2-wt/viewer-app/src/nav/index.ts:85-100,229-248,310-316` ray-selects POIs and `/home/utkarsh/r2-wt/viewer-app/src/nav/edits.ts:30-37,137-203` applies room/POI rename, add and delete edits in browser storage. `/home/utkarsh/r2-wt/web-rooms/src/rooms/layer.ts:86-112` selects/visualizes rooms. These are POI/room interactions, not scene-object segmentation or splat primitive edits.
- Object placement/movement flows are only POI analogues: `/home/utkarsh/r2-wt/web-rooms/src/poi/panel.ts:7,100,148-153` exposes browse/add/move tools; the core manual edit logic lives in `viewer-app/src/nav/edits.ts`. It edits labels and floor points in a navigation bundle; it neither changes source Gaussian parameters nor regenerates geometry.
- The repository's renderer/assets differ by app. The production `namma-r2/src/splatting/viewer.py:1-5,42-46,76-105` is a server-rendered Viser orbit viewer with capture-camera presets, and the docs call it an orbit viewer, not collision navigation (`namma-r2/docs/SPLATTING.md:510-537`). `r2-wt/web-rooms/README.md:71-75` describes Spark 2.3 + Three.js and PlayCanvas SOG; this app is not the Python/gsplat renderer.

### Inferences
- A ray hit can support a useful “click surface / propose region” UX, but a single point does not identify coherent real-world object extents or stable underlying splats. Picking needs depth/visibility policy and a segmentation-to-primitive map before destructive actions.
- Existing collision algorithms are reusable downstream of an editable GLB/mesh representation, not directly against the splat rendering. Rebuild/version the collider whenever geometry changes; visually moving or hiding splats alone leaves collision stale.

### Gaps
- No evidence in reviewed files of per-Gaussian pick indices, object masks, 3D instance segmentation, splat translation/deletion controls, history/undo for geometry, persistent splat edits or a supported mesh export from the active Gausswalk browser.
- Do not infer code/asset changes beyond the explicit two browser snapshots; untracked generated assets and separate sibling repositories may contain other capabilities.

## Which splat formats and renderers are supported, and what provenance is available?

### Takeaway
The Python pipeline trains/loads full-SH Gaussian PLY/checkpoint and can export compact view-independent `.splat`; the browser scenes use Spark with SOG assets (and one documented scene source uses full-SH PLY). Formats are lossy/incompatible in useful ways, and provenance is substantially richer in pipeline sidecars/manifests than in the browser's rendered splat. None of these assets alone is a collision-safe object representation.

### Cited Findings
- `/home/utkarsh/namma-r2/src/splatting/model.py:13-45` defines Gaussian means, log scales, quaternions, opacity logits and SH coefficient tensors. `/home/utkarsh/namma-r2/src/splatting/storage.py:1-2,54-87,90-149` writes/reads standard binary 3DGS PLY and `.pt` checkpoint; loading supports only `.ply` and `.pt`.
- `/home/utkarsh/namma-r2/src/splatting/web_export.py:1-14,27-60,63-75` writes the 32-byte `.splat` layout and explicitly reduces color to degree-zero SH, i.e. view independent. `/home/utkarsh/namma-r2/docs/SPLATTING.md:39-42,479-483,589-594` documents web export, PLY semantics and gsplat 1.5.3 references. This export is not equivalent to full-SH PLY.
- The browser docs state Spark 2.3/Three.js and PlayCanvas SOG including SH (`/home/utkarsh/r2-wt/web-rooms/README.md:71-75`); `/home/utkarsh/r2-wt/web-rooms/src/viewer.ts:53-77` constructs `SplatMesh` from a URL. `/home/utkarsh/r2-wt/web-site/README.md:53-54` notes one asset chooses a view-dependent PLY instead of `.splat` because `.splat` loses it; web-room scenes list SOG sizes and source PLY sizes (`web-rooms/README.md:33-45`).
- Pipeline source provenance is explicit: `/home/utkarsh/namma-r2/docs/SPLATTING.md:258-333,335-379,462-483` describes `scene.json`, frame IDs/timestamps/image paths, cameras, depth/points, masks, `source_to_image`, optional metadata, convention/units, input hashes, run/manifest sidecars and outputs. `/home/utkarsh/namma-r2/src/splatting/transfer.py:46-75,78-122,128-154` requires shared image/keypoint identities across COLMAP solves and performs a local similarity warp; docs report its held-out error (`SPLATTING.md:202-211`). This is a camera/reconstruction alignment warp, not object editing.
- Reconstruction PLY provenance is separately retained as an auxiliary NPZ: `/home/utkarsh/namma-r2/docs/RECONSTRUCTION.md:106-114,189-203,327-337,445-505` records frame/pixel IDs, confidence, camera/coordinate transforms and warns point clouds concatenate overlapping observations rather than fuse surfaces; meshing/navigation is downstream work.
- Web `SceneMeta`/asset contracts and nav bundle are distinct from these training manifests: `/home/utkarsh/r2-wt/web-site/docs/ASSETS.md:15-48` enumerates splat, walkable map and nav bundle metadata; `/home/utkarsh/r2-wt/web-rooms/src/rooms/model.ts:35-43` specifies a mesh URL and floor-frame tag. No reviewed contract provides object-to-source-frame Gaussian lineage.

### Inferences
- For non-destructive editing, keep full-fidelity source PLY/checkpoint and an edit sidecar keyed to stable primitive IDs or masks; SOG/`.splat` are delivery derivatives, and export round trips may lose SH fidelity/order. Neither format, by itself, preserves segmentation provenance.
- Preserve provenance through any mesh by recording source frame IDs, confidence and transform plus mesh generation settings; reconstruction's point-level observation provenance gives a possible basis, but does not prove Gaussian-to-mesh correspondence.

### Gaps
- Exact Spark SOG internal identity/mutability API and mapping from rendered hit to source Gaussian are not established by repository source; renderer package behavior needs a small test. No canonical on-disk editing schema currently exists.

## What segmentation/mesh/navigation building blocks are available?

### Takeaway
There are usable components for floor semantic segmentation, mesh collider loading and manual navigation corrections, but none is a general static-object segmentation/edit pipeline. A separate `web-rooms` snapshot genuinely navigates against GLB triangles; the previously reviewed main `viewer-app` has walkable-grid containment/floor-walker patterns. These pieces make a prototype feasible after a geometry asset and transforms are validated.

### Cited Findings
- Floor segmentation is shipped for a specific purpose: `/home/utkarsh/namma-r2/src/reconstruction/floor.py` is documented at `docs/RECONSTRUCTION.md:126-165`: SegFormer ADE floor/rug masks, confidence-filtered points and RANSAC planes support rigid/per-view floor alignment. It is not furniture instance segmentation; mask quality is expressly a hypothesis.
- The reconstruction route exports a million-point cloud and states “Outlier removal, meshing, scale calibration and navigation are downstream work” (`/home/utkarsh/namma-r2/docs/RECONSTRUCTION.md:91-104,488-504`). Its section-alignment product is still one owner section per frame, not spatially fused surfaces (`:315-337`).
- `web-rooms` mesh collision is implemented in `src/rooms/{mesh,collision}.ts`; README notes 0.25 m sphere, mesh walls/furniture collision, and walkable outline fallback (`README.md:62-65`). Contract says GLB floor frame, z-up, metres (`src/rooms/mesh.ts:1-4`, `rooms/model.ts:38-43`); the collider transforms triangles into viewer frame and derives thresholds/margins (`mesh.ts:54-76`).
- Main viewer's `viewer-app/src/walkable.ts:1-5,14-46,48-74` uses a binary top-down walkable grid and camera height clamp; `viewer-app/src/nav/floor-walker.ts:1-29` invokes `NavKit` floor transforms and nearest-walkable snapping. This limits camera position, not all 3D obstacles.
- Manual semantic navigation edits are implemented: `viewer-app/src/nav/edits.ts:30-67,143-203` persists room/POI add/delete/rename and floor coordinates in localStorage; export applies POI manual layer. These do not mutate mesh or splat.
- Mesh contract says all imported triangle meshes are collision candidates; collider filters only height/body band, not semantic class or confidence (`web-rooms/src/rooms/collision.ts:85-119`). Therefore incorrect/open/incomplete mesh can make a camera collide with artifacts or pass through holes. It has no unknown-space concept.

### Inferences
- Keep semantic segmentation masks as evidence labels attached to observations; derive object regions across views, then a mesh/occupancy representation separately. A floor-only ADE semantic model cannot identify arbitrary instances or support robust Gaussian removal.
- Collision should be generated from a conservative, quality-gated geometry branch, using a floor frame shared with nav and splat; floors/ceilings/overhangs require tested treatment. Existing mesh collider can be consumed as the first runtime safety layer, conditional on mesh validity and coherent transform.

### Gaps
- No inspected production code turns predicted masks into persistent 3D object instances or automatically exports `mesh_web.glb`; the newer mesh/nav process exists in the `r2-wt` web-rooms worktree, not evidence that it is wired into the `namma-r2` Python runner.

## Recommended phased architecture, experiments and constraints

### Takeaway
Start with a reversible browser prototype that selects a visible region and records a semantic edit, while maintaining separate appearance and collision geometry. Do not implement object dragging/removal as direct Gaussian mutation until multi-view segmentation, provenance, rendering and collider consistency are demonstrated. A paired benchmark should decide between direct depth fusion and splat-derived mesh, as the prior report recommends.

### Cited Findings
- The prior report recommends a parallel depth-to-volume and splat branch sharing validated poses, preserving free/occupied/unknown, and using a versioned transform; splat-derived depth/mesh is a second practical arm; structured planes/grids are targeted repair, not universal geometry ([prior report](file:///home/utkarsh/r2-wt/reports/Scaniverse%20pipeline%20and%20project%20comparison.md#L81-L95)).
- The prior report says test independent annotated obstacles/openings, relative geometry, navigation false-free/false-blocked and unknown space; choose body radius/height/margins before looking at results ([prior report](file:///home/utkarsh/r2-wt/reports/Scaniverse%20pipeline%20and%20project%20comparison.md#L97-L113)).
- Existing pipeline warns arbitrary scale in reconstruction outputs (`namma-r2/docs/RECONSTRUCTION.md:470-472`); splat pipeline scene units are shared but not inferred as metres (`namma-r2/docs/SPLATTING.md:352-365`). GLB collision config, by contrast, labels dimensions in metres (`web-rooms/src/rooms/mesh.ts:39-69`), so a scale/transform check is a hard integration prerequisite.
- Full-SH assets and compact viewer formats differ; SOG is used by browser and `.splat` drops view-dependent color (`web-rooms/README.md:71-75`, `web-site/README.md:53-54`, `namma-r2/src/splatting/web_export.py:1-14`). Object edits need to target a canonical high-fidelity representation, not only the compact viewer asset.

### Inferences
- **Phase 0 — establish asset contract:** choose a capture and pin repo/worktree/commit, full-SH source asset, viewer derivative, scene/frame coordinate transforms, scale policy and hashes. Verify SOG vs PLY render, ray hit, transform round trip, and whether Spark exposes stable primitive IDs. No user-facing delete action yet.
- **Phase 1 — reversible selection UX:** use existing Spark raycast to select a hit point; collect a brush/lasso across frames or allow a user mask/box, show uncertainty and reviewed bounds. Persist `selection/edit.json` with asset hash, coordinate frame, transform, selected source IDs or mask, operation, user/time and undo. First operation should be hide/show overlay, not destructive rewrite. Experiment: same static object clicked from multiple camera angles; measure hit repeatability and selection completeness/contamination against hand labels.
- **Phase 2 — object semantics and transforms:** construct multi-view instance candidates by linking 2D masks through posed depth/point observations; retain provenance and confidence. Move a static object via rigid transform of its attributed geometry only when evidence supports a coherent component; maintain original + edit overlay. Test object-relative geometry and held-out rendered views; reject if background/wall pixels move or object detaches. This is hypothetical architecture, not current support.
- **Phase 3 — geometry/collision synchronization:** generate/update a collision GLB or occupancy layer from the same reviewed edit state; transform into nav floor frame; rebuild `MeshCollider` and verify it against the altered visual scene. Mark geometry unknown rather than assume unobserved space is empty. Verify all collision-affecting edits have matching edit/version hash and reject mismatched bundle/collider.
- **Phase 4 — broader acceptance:** paired depth-fusion and splat-rendered-depth geometry branches; identical nav postprocess; report appearance, bidirectional geometry, completeness, doorway passability, false-free/blocked, route connectivity, edit time, mesh coverage and per-run failures. Test mirrors/glass, thin furniture/legs, floors/ceilings, hidden backsides, low texture and moving objects. A visually plausible splat is insufficient acceptance.
- Deleting all Gaussians within a brush sphere is unsafe: footprints overlap, view-dependent SH and alpha compositing are non-local, and Gaussian primitives do not correspond one-to-one to physical objects. Arbitrary moved Gaussians can expose holes, retain occluded/background primitives, or create collidable voids if geometry is not independently updated. Prefer reversible masks/overlay and geometry-specific controls.
- A direct GLB mesh collider from the `web-rooms` branch is an existing runtime capability only when the bundle supplies correct mesh and `viewer_from_floor`; it cannot certify mesh correctness or physical scale. The `namma-r2` point-cloud path explicitly leaves meshing/navigation downstream, so do not imply a universal active pipeline integration.

### Gaps
- No lightweight test executed for this task; findings are code/docs/history inspection only. No source changes or GPU runs made.
- Need a targeted Spark test of hit identity and format support; a small representative mesh-generation test using the current capture; and definitive inventory of which worktree/branch is intended for production integration before implementation.
