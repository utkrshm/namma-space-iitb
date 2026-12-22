# Plans and decisions

## 2026-12-14 — Local floors for tiered spaces; walkable.png is an outline

**Problem.** The Auditorium (tiered seating) dropped the viewer camera at 27% of the positions the
capture itself stood. Two causes: (1) navigation assumed one floor plane, so only the 132 m² band
at that height was walkable; (2) `walkable.png` held the strict walkable grid, while the viewer
treats it as the building outline and drops the camera on any non-walkable cell.

**Decision.** `bundle.floor_mode = "auto" | "plane" | "local"` (default auto). Local floors: the
lowest near-horizontal mesh surface under each camera, spread to every cell from the 8 nearest
cameras, search band -0.6/+0.25 m around it, obstacles from 0.25 to 1.8 m above each cell's own
floor, height jumps over 0.35 m split levels, and a camera only claims floor at its own level.
Auto picks local when the floor under the path spans over 0.5 m (10th-90th percentile).
`walkable.png` becomes walkable floor with gaps closed (0.6 m), enclosed holes filled and a
1.2 m rim (the viewer's own off-map distance).

**Evidence.** Auditorium: walkable 132 -> 225 m², capture positions off the map 27% -> 0.3%;
in Chrome, stepping off the path at six points (stage, front rows, rear walkway, middle aisle)
gave no drops. House (flat, from the site) and the live-30s room: auto keeps one plane, grids
identical to before. A synthetic tiered floor with a bed is in tests/test_bundle.py.

**Not changed.** The scene scale still assumes a 1.5 m camera height over the densest floor band;
the Auditorium's measured camera height over the floor below it is about 2.1-2.4 m in that scale,
so its metres are about 1.4x too large. The viewer still drops the camera more than 1.2 m from
walkable floor (src/fall.ts), e.g. over the middle of a seat block.

## 2026-12-14 (afternoon) — Floor heights and a start view in the bundle for local floors

**Problem.** In the Auditorium viewer the user walked through seats and the podium, and walking
forward changed the eye height over the floor. The viewer's collider measures everything from
one floor plane (floor frame z = 0, which here is the rear walkway): triangles wholly within
0.1 m of that plane or below it count as floor and are dropped, so seats and the podium on the
lower tiers (up to 2.3 m below it) are not obstacles, and free fly keeps a constant height while
the floor under it rises and falls. The viewer also started at the first capture frame.

**Decision.** When `floor_mode` resolves to local, labelling saves the full local floor surface
(`surface`, measured floor with every cell filled from the nearest measured one) and each camera's
floor (`camera_floor`) in navigation.npz. The bundle adds:
- `nav_bundle.json` `grid.floor`: that surface, smoothed (Gaussian, 0.3 m), int16 centimetres,
  base64, row-major like `clear`. The viewer measures collision, height limits and walking from it.
- `meta.json` `start`: the start view. Rule: the lowest floor level (walkable cells within 0.3 m of
  the 2nd-percentile floor height), its largest connected part, cells at least 1 m from that
  part's edge, and there the cell with the most capture cameras (standing on that level) within
  1.5 m. The view faces the higher floor (the centroid of walkable cells over 0.5 m above the
  start), level, at the capture's median camera height over the floor below it.
  `nav_bundle.json` `start_xy_m` is the same point.
Flat scenes (floor_mode plane) get neither field and keep starting at `start_t`.

**Why this start.** The user asked for the centre of the lowest floor, where splat density is
highest: in front of the seats and stairs, not on the stage or in the seats. The lowest level is
the front floor (the stage is raised above it), and the 1 m edge distance keeps away from the
stage edge, the front row and walls. Splat density was tried first and rejected: it peaks at
objects, and put the start at the stage edge beside the lectern (capture frames 172 and 179, a
metre away, look down on the seats from the stage). Where the capture camera stood most is the
best observed open floor: the start moved to the middle of the front floor, in front of the centre
aisle's stairs.

**Added the same day: the collider drops floating mesh pieces.** In Chrome the body stopped in an
open aisle: the Auditorium mesh has about 110k disconnected pieces (about 92k faces) whose lowest
point is over 1.2 m above the floor; about 39k of those faces hang below 2.7 m, the walking body's
reach. One 4,056-face sheet spans 10 m at 2.4-5.6 m over the front of the hall. `collider.glb` now
leaves out every connected piece other than the largest whose lowest point is over 1.0 m above the
floor under it (local floor, or z = 0); `mesh_web.glb` keeps every face. Furniture standing on the
floor is kept (its lowest point is near the floor).
