// Type check of the public API as the viewer would use it (tsc --noEmit --strict).
import { createNavKit, loadBundle, type NavBundle, type NavKit, type Vec3 } from "../viewer_kit/navkit.js";
import { createBeacon, createPoiMarkers, createRoomOutlines, createRouteLine } from "../viewer_kit/navkit-three.js";
import type * as ThreeNamespace from "three";

declare const bundle: NavBundle;
declare const THREE: typeof ThreeNamespace;
declare const camera: ThreeNamespace.PerspectiveCamera;
declare const canvas: HTMLCanvasElement;
declare const viewerFromWorld: number[];

const kit: NavKit = createNavKit(bundle, { viewerFromWorld });
void loadBundle("/assets/x/nav_bundle.json", { viewerFromWorld });

const hits = kit.search("sofa near tv", 5);
const first = hits[0]?.item;
if (first) {
  const fly = kit.flyTo(first);
  const position: Vec3 | undefined = fly?.position;
  void position;
}

const ray = kit.floorFromRay([0, 1, 0], [0, -1, 0]);
const picked = ray ? kit.pick(ray) : null;
if (picked?.type === "poi") console.log(picked.poi.label, picked.room?.label);

const result = kit.route(kit.start_xy_m, "table-1");
if (result.found) {
  const length: number = result.length_m;
  const steps: string[] = result.steps.map((s) => s.text);
  const walk = kit.walk(result, { speed: 1.2 });
  const state = walk.at(2.5);
  void [length, steps, state.position, state.yaw, state.lookAt, state.done];
} else {
  const code: "start_unwalkable" | "goal_unwalkable" | "disconnected" | "no_standing_point" = result.code;
  void code;
}

const moved = kit.clampMoveViewer([0, 1, 0], [0.1, 1, 0]);
void moved.position;

const line = createRouteLine(THREE, kit, result);
const markers = createPoiMarkers(THREE, kit, { camera, domElement: canvas, onClick: (poi) => console.log(poi.id) });
const rooms = createRoomOutlines(THREE, kit);
const beacon = createBeacon(THREE);
line.update(null);
markers.update(camera);
rooms.setActive(null);
beacon.setPosition(null);
