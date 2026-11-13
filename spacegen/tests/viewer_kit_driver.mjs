// Test driver for tests/test_viewer_kit.py: runs viewer_kit/navkit.js on a bundle and prints
// JSON. Usage: node viewer_kit_driver.mjs SPEC.json   (the spec lists the jobs, see the test).
import fs from "node:fs";
import {createNavKit} from "../viewer_kit/navkit.js";

const spec = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const bundle = JSON.parse(fs.readFileSync(spec.bundle, "utf8"));
const kit = createNavKit(bundle, {viewerFromWorld: spec.viewerFromWorld ?? null});

function rng(seed) {  // mulberry32
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

const out = {};
const g = kit.grid;
const walkableCells = [];
for (let i = 0; i < g.walk.length; i++) if (g.walk[i]) walkableCells.push(i);
const randomWalkable = (r) => { const i = walkableCells[Math.floor(r() * walkableCells.length)]; return [g.origin_xy[0] + ((i % g.nx) + 0.5) * g.cell, g.origin_xy[1] + (Math.floor(i / g.nx) + 0.5) * g.cell]; };

if (spec.routes) {
  out.routes = spec.routes.map(([a, b]) => {
    const r = kit.route(a, b);
    return r.found ? {found: true, length: r.length_m, poly: r.polyline, steps: r.steps.map((s) => s.text), turns: r.steps.map((s) => [s.go_m, s.turn, s.turn_deg]), viewer: r.polylineViewer}
      : {found: false, code: r.code, reason: r.reason};
  });
}
if (spec.searches) out.searches = spec.searches.map((q) => kit.search(q, 5).map((h) => [h.id, h.type, h.score, h.unmatched, h.item.id]));
if (spec.picks) out.picks = spec.picks.map((p) => { const r = kit.pick(p); return r ? [r.type, (r.poi ?? r.room).id, r.room ? r.room.id : null] : null; });
if (spec.nearest) out.nearest = spec.nearest.map((p) => { const r = kit.nearestWalkable(p); return r ? [r.xy, r.cell] : null; });
if (spec.frames) {
  out.frames = spec.frames.map((p) => ({floor: p, world: kit.floorToWorld(p), viewer: kit.floorToViewer(p), backFloor: kit.viewerToFloor(kit.floorToViewer(p)), backWorld: kit.viewerToWorld(kit.floorToViewer(p))}));
  out.exact = kit.exactViewerSpace;
  out.plan = kit.planAffine();
  out.eye = kit.eyeHeight();
}
if (spec.rays) out.rays = spec.rays.map(([o, d, h]) => kit.floorFromRay(o, d, h ?? 0));
if (spec.flyTo) out.flyTo = spec.flyTo.map((id) => kit.flyTo(id));
if (spec.clamp) {
  // Random roaming: many short moves, then long moves into walls. Every position is reported
  // so that the test checks them against its own grid.
  const r = rng(spec.clamp.seed), positions = [], longMoves = [];
  let pos = randomWalkable(r);
  for (let i = 0; i < spec.clamp.steps; i++) {
    const heading = r() * 2 * Math.PI, len = r() < 0.2 ? r() * 3 : r() * 0.25;
    const to = [pos[0] + Math.cos(heading) * len, pos[1] + Math.sin(heading) * len];
    const res = kit.clampMove(pos, to);
    positions.push(res.xy);
    if (!res.blocked) longMoves.push([pos, res.xy]);
    pos = res.xy;
  }
  out.clamp = {positions, straight: longMoves.slice(0, 300)};
  // Starting outside: must come back to a walkable cell or stay put.
  out.clampOutside = spec.clamp.outside.map((p) => kit.clampMove(p, [p[0] + 0.3, p[1]]));
  // Viewer-space variant keeps the height.
  const v = kit.floorToViewer([pos[0], pos[1], 1.4]);
  const w = kit.clampMoveViewer(v, [v[0] + 0.05, v[1], v[2]]);
  out.clampViewer = {height: kit.viewerToFloor(w.position)[2], xy: w.xy};
}
if (spec.walks) {
  out.walks = spec.walks.map(([a, b, options]) => {
    const r = kit.route(a, b);
    if (!r.found) return {found: false};
    const walk = kit.walk(r, options ?? {});
    const samples = [];
    let prev = null, maxSpeed = 0, maxTurn = 0, maxJump = 0;
    const dt = 0.02;
    for (let t = 0; t <= walk.duration_s + dt; t += dt) {
      const s = walk.at(t);
      samples.push(s.xy);
      if (prev) {
        const speed = Math.hypot(s.xy[0] - prev.xy[0], s.xy[1] - prev.xy[1]) / dt;
        maxSpeed = Math.max(maxSpeed, speed);
        let d = s.heading - prev.heading; d = ((d + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;
        maxTurn = Math.max(maxTurn, Math.abs(d) / dt);
        maxJump = Math.max(maxJump, Math.hypot(s.position[0] - prev.position[0], s.position[2] - prev.position[2]));
      }
      prev = s;
    }
    const end = walk.at(walk.duration_s + 5);
    return {found: true, duration: walk.duration_s, length: walk.length_m, routeLength: r.length_m, samples, maxSpeed, maxTurn, maxJump, end: end.xy, endDone: end.done, start: walk.at(0).xy, pathLength: walk.path.slice(1).reduce((s, p, i) => s + Math.hypot(p[0] - walk.path[i][0], p[1] - walk.path[i][1]), 0), first: walk.at(0), routeStart: r.polyline[0], routeEnd: r.polyline[r.polyline.length - 1]};
  });
}
if (spec.exports) out.exports = null;
console.log(JSON.stringify(out));
