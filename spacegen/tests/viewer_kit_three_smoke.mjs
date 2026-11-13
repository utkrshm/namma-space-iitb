// Runs viewer_kit/navkit-three.js against a real three.js build (argv[3]) and a bundle (argv[2]).
// Prints JSON for tests/test_viewer_kit.py. No WebGL is needed: only scene-graph objects are built.
import fs from "node:fs";
import {createNavKit} from "../viewer_kit/navkit.js";
import {createBeacon, createPoiMarkers, createRoomOutlines, createRouteLine} from "../viewer_kit/navkit-three.js";

const THREE = await import(process.argv[3]);
const bundle = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const kit = createNavKit(bundle);
const out = {};

const target = kit.pois.find((p) => p.standing_point && p.route_from_start?.found);
const r = kit.route(kit.start_xy_m, target.id);
const line = createRouteLine(THREE, kit, r);
const pos = line.object.children[0].geometry.getAttribute("position");
out.route = {vertices: pos.count, points: r.polyline.length, maxY: Math.max(...Array.from({length: pos.count}, (_, i) => pos.getY(i))), minY: Math.min(...Array.from({length: pos.count}, (_, i) => pos.getY(i)))};
// Every ribbon centre line vertex pair straddles the polyline: compare mid-points with polylineViewer.
out.route.midError = Math.max(...r.polylineViewer.map((p, i) => Math.hypot((pos.getX(2 * i) + pos.getX(2 * i + 1)) / 2 - p[0], (pos.getZ(2 * i) + pos.getZ(2 * i + 1)) / 2 - p[2])));
line.setProgress(r.length_m / 2);
line.update(null);
out.route.hiddenChildren = line.object.children.length;
line.update(r);
out.route.rebuilt = line.object.children.length;
line.dispose();

const rooms = createRoomOutlines(THREE, kit);
rooms.setActive(kit.rooms[0].id);
out.rooms = {children: rooms.object.children.length, expected: kit.rooms.length * 2};
rooms.dispose();

const beacon = createBeacon(THREE);
beacon.setPosition(r.polylineViewer.at(-1));
beacon.update(1.0);
out.beacon = {visible: beacon.object.visible, at: beacon.object.position.toArray()};
beacon.setPosition(null);
out.beacon.hidden = !beacon.object.visible;
beacon.dispose();

// Markers: project one label to the screen and click it.
const camera = new THREE.PerspectiveCamera(62, 1.6, 0.02, 400);
const stand = kit.floorToViewer([...target.standing_point.xy_m, 0]);
const eye = kit.eyeHeight();
camera.position.set(stand[0], eye, stand[2]);
const look = kit.flyTo(target.id);
camera.rotation.order = "YXZ";
camera.rotation.set(look.pitch, look.yaw, 0);
camera.updateMatrixWorld(true);
const element = new EventTarget();
element.getBoundingClientRect = () => ({left: 0, top: 0, width: 1600, height: 1000});
const events = {hover: [], click: []};
const markers = createPoiMarkers(THREE, kit, {
  camera, domElement: element, onHover: (p) => events.hover.push(p ? p.id : null), onClick: (p) => events.click.push(p.id),
  makeLabelTexture: () => ({texture: new THREE.Texture(), aspect: 3}),
});
markers.update(camera);
const sprite = markers.sprites.find((s) => s.userData.poiId === target.id);
const ndc = sprite.position.clone().project(camera);
const cx = (ndc.x + 1) / 2 * 1600, cy = (1 - ndc.y) / 2 * 1000;
const fire = (type, x, y) => { const e = new Event(type); e.clientX = x; e.clientY = y; element.dispatchEvent(e); };
fire("pointermove", cx, cy);
fire("pointerdown", cx, cy);
fire("pointerup", cx, cy);
fire("pointermove", 5, 5);
fire("pointerdown", cx, cy);
fire("pointerup", cx + 40, cy);  // dragged: not a click
markers.setSelected(target.id);
out.markers = {count: markers.sprites.length, visible: markers.sprites.filter((s) => s.visible).length, target: target.id, events, ndc: [ndc.x, ndc.y]};
markers.dispose();
console.log(JSON.stringify(out));
