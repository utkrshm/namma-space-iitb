"""Points of interest: objects found by semantic labels and depth, rooms, manual names.

Pipeline side of "click a place, search it, route to it". Everything is in the navigation
grid's **floor frame** (x, y metres on the floor, y up, z up in metres, floor z = 0;
``NavGrid.to_floor`` / ``to_world`` convert from / to world units).

Inputs: cameras (`Camera`, undistorted, world units), per frame a z-depth map with optional
confidence (`navmap.load_depth`) and a label map (uint8 on the depth grid: ADE20K class id
+ 1, 0 = none; `segment_labels` writes and reads this cache), the `navmap.NavGrid`, optional
opening planes (`navmap.load_openings`) and an optional manual layer (below).

**Objects.** Each labelled pixel (away from label and depth edges, confident, within range,
not behind a mirror or glass plane) is lifted to 3D. Per class the points go to a voxel grid
(``voxel`` m); a voxel counts when seen in ``min_voxel_frames`` frames; touching voxels
(gaps up to ``join_gap`` voxels bridged) form one instance, so two beds apart are two POIs
and one bed seen from many frames stays one. An instance is kept when seen in at least
``min_frames`` frames from camera positions spread ``min_camera_spread`` m apart, with a
footprint and height plausible for its class (`CLASSES`); anything else is dropped
(counted in ``stats``). Overlapping instances of one furniture group keep the larger.

**Names.** ``label`` in plain words; size words only when measured: a sofa 1.3–1.8 m long is
a "2-seater sofa", 1.8–2.6 m a "3-seater sofa", else "sofa"; a bed under 1.2 m wide a "single
bed", 1.35–2.2 m wide (and 1.7 m long) a "double bed", else "bed"; a table with two chairs
within 1.5 m (1.4 m long) or three chairs a "dining table". ``aliases`` and ``hints`` (what
one does there: sit, sleep) feed `pois_search`. Ids are the class and the centre on a 0.5 m
grid (``bed-x+3y-5``), so
they survive re-runs on other frames; manual edits find their POI by id, falling back to the
nearest POI of the class within 0.75 m of the position in the id.

**Standing point.** A walkable cell 0.5–2.5 m from the object's box with a clear line to it
(no obstacle cell between, so never behind a wall). Camera positions that saw the object are
tried first. Reachability is checked with `navmap.route` from the first camera position;
``route_from_start`` stores the answer and the length.

**Room names.** First from the objects inside (`pois_rooms.name_rooms`), then, with
``PoiConfig.room_names`` "photos" (default), from frames of each room labelled by a
vision-language model and voted in code (`spacegen.room_names`; object names become aliases);
manual room names win over both.

**Manual layer** (``pois_manual.json``, merged on every run; ids are never changed by it)::

    {"version": 1,
     "rename":  [{"id": "bed-x+3y-5", "label": "Master bed", "aliases": ["my bed"]}],
     "delete":  ["lamp-x+1y+2"],
     "add":     [{"label": "Reception", "xy": [1.0, 2.5], "category": "venue",
                  "aliases": [], "size_m": [1.0, 0.6, 1.1]},
                 {"label": "Meeting Room A sign", "frame": "00023", "pixel": [120, 200]}],
     "rooms":   [{"at": [1.0, 2.0], "label": "Meeting Room A", "aliases": ["MR A"]}]}

``rename`` and ``delete`` take ``id`` (or ``at``: [x, y] floor metres); a room takes ``id`` or
``at``. ``frame`` + ``pixel`` is a frame stem and a pixel of the undistorted image, lifted
through that frame's depth. Edits that match nothing are listed in ``manual.unmatched``.

Output (`build_pois`): the dict written to ``<out>/pois/pois.json`` by `pois_export`:
``pois``, ``rooms``, ``search`` (index for `pois_search`), ``frame`` and ``provenance``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from .config import PoiConfig
from .navmap import NavGrid, _edge_mask, _plane_hits, route
from .pois_rooms import RoomMap, finish_rooms, name_rooms, paint_footprints, split_rooms
from .pois_search import build_index

VERSION = 1
SEGMENTER_NAME = "facebook/mask2former-swin-large-ade-semantic"
KEY_Z = 64  # voxel keys: (ix * 10^8 + iy * 10^4 + iz + offset)
ID_CELL = 0.5  # metres: ids use the centre on this grid
SEATING = ("sofa", "armchair", "chair", "swivel chair", "bench", "stool", "ottoman")
GROUPS = {
    "seating": SEATING,
    "tables": ("table", "coffee table", "desk", "counter", "countertop", "kitchen island"),
    "storage": ("cabinet", "wardrobe", "chest of drawers", "bookcase", "shelf"),
    "screens": ("television receiver", "computer", "monitor", "screen", "painting", "mirror"),
}


@dataclass(frozen=True)
class ObjectClass:
    """What a segmenter class becomes: names, search words and plausible sizes (metres)."""

    label: str
    category: str
    aliases: tuple[str, ...]
    hints: tuple[str, ...]
    length: tuple[float, float]  # longest side of the footprint
    top: tuple[float, float]  # height of the top above the floor


def _c(label, category, aliases, hints, length, top):
    return ObjectClass(label, category, tuple(aliases), tuple(hints), length, top)


# Keys are ADE20K names (first synonym). Wall, floor, ceiling and outdoor classes are not here.
# fmt: off
CLASSES: dict[str, ObjectClass] = {
    "bed": _c("bed", "bedroom furniture", ["cot"], ["sleep", "rest"], (1.2, 2.8), (0.3, 2.1)),
    "sofa": _c("sofa", "seating", ["couch", "settee", "lounge"], ["sit", "seat", "relax"],
               (0.8, 3.5), (0.5, 1.4)),
    "armchair": _c("armchair", "seating", ["chair", "easy chair"], ["sit", "seat"],
                   (0.5, 1.4), (0.5, 1.3)),
    "chair": _c("chair", "seating", ["seat"], ["sit", "seat"], (0.3, 0.9), (0.4, 1.3)),
    "swivel chair": _c("office chair", "seating", ["chair", "swivel chair"], ["sit", "seat"],
                       (0.3, 0.9), (0.4, 1.3)),
    "bench": _c("bench", "seating", ["seat"], ["sit", "seat"], (0.6, 2.5), (0.3, 0.8)),
    "stool": _c("stool", "seating", ["seat"], ["sit", "seat"], (0.2, 0.7), (0.3, 0.9)),
    "ottoman": _c("ottoman", "seating", ["pouf", "footstool"], ["sit", "seat"],
                  (0.3, 1.2), (0.2, 0.7)),
    "table": _c("table", "table", [], ["eat", "work"], (0.5, 3.6), (0.4, 1.2)),
    "coffee table": _c("coffee table", "table", ["centre table", "tea table"], [],
                       (0.4, 1.6), (0.2, 0.7)),
    "desk": _c("desk", "table", ["study table", "writing table", "workstation"], ["work", "study"],
               (0.7, 2.5), (0.6, 1.3)),
    "cabinet": _c("cabinet", "storage", ["cupboard"], ["store"], (0.3, 3.5), (0.3, 2.6)),
    "wardrobe": _c("wardrobe", "storage", ["closet", "almirah", "cupboard"], ["clothes", "store"],
                   (0.5, 4.5), (1.2, 2.7)),
    "chest of drawers": _c("chest of drawers", "storage", ["dresser", "drawers"], ["store"],
                           (0.4, 1.8), (0.4, 1.5)),
    "bookcase": _c("bookshelf", "storage", ["bookcase", "shelves"], ["books", "store"],
                   (0.4, 3.5), (0.5, 2.6)),
    "shelf": _c("shelf", "storage", ["shelves", "rack"], ["store"], (0.4, 3.5), (0.5, 2.6)),
    "refrigerator": _c("refrigerator", "kitchen appliance", ["fridge"], ["food", "cold", "kitchen"],
                       (0.5, 1.2), (0.7, 2.3)),
    "sink": _c("sink", "kitchen or bathroom fixture", ["basin", "wash basin"], ["wash"],
               (0.3, 1.8), (0.6, 1.4)),
    "stove": _c("stove", "kitchen appliance", ["cooktop", "hob", "range"], ["cook", "kitchen"],
                (0.4, 1.2), (0.6, 1.4)),
    "oven": _c("oven", "kitchen appliance", [], ["cook", "kitchen"], (0.4, 1.0), (0.5, 2.0)),
    "microwave": _c("microwave", "kitchen appliance", ["microwave oven"], ["cook", "kitchen"],
                    (0.3, 0.8), (0.6, 2.0)),
    "dishwasher": _c("dishwasher", "kitchen appliance", [], ["wash", "kitchen"],
                     (0.4, 0.9), (0.6, 1.2)),
    "washer": _c("washing machine", "appliance", ["washer", "laundry"], ["wash", "clothes"],
                 (0.4, 1.0), (0.6, 1.4)),
    "counter": _c("kitchen counter", "kitchen furniture", ["counter", "worktop"], ["kitchen"],
                  (0.5, 5.0), (0.6, 1.3)),
    "countertop": _c("kitchen counter", "kitchen furniture", ["countertop", "worktop"],
                     ["kitchen"], (0.5, 5.0), (0.6, 1.3)),
    "kitchen island": _c("kitchen island", "kitchen furniture", ["island", "counter"],
                         ["kitchen"], (0.6, 4.0), (0.6, 1.3)),
    "toilet": _c("toilet", "bathroom fixture", ["wc", "commode", "restroom"], ["bathroom"],
                 (0.3, 1.0), (0.3, 1.2)),
    "bathtub": _c("bathtub", "bathroom fixture", ["bath", "tub"], ["bathroom", "wash"],
                  (0.9, 2.2), (0.3, 0.9)),
    "shower": _c("shower", "bathroom fixture", [], ["bathroom", "wash"], (0.6, 2.0), (1.4, 2.7)),
    "television receiver": _c("television", "electronics", ["tv", "telly"], ["watch"],
                              (0.4, 2.2), (0.4, 2.2)),
    "computer": _c("computer", "electronics", ["pc", "laptop", "desktop"], ["work"],
                   (0.2, 1.0), (0.4, 1.6)),
    "monitor": _c("monitor", "electronics", ["screen", "display"], ["work"],
                  (0.2, 1.0), (0.4, 1.6)),
    "lamp": _c("lamp", "lighting", ["light"], [], (0.1, 0.8), (0.3, 2.1)),
    "plant": _c("plant", "decor", ["houseplant", "pot plant"], [], (0.15, 1.5), (0.2, 2.5)),
    "fireplace": _c("fireplace", "fixture", [], [], (0.6, 2.5), (0.5, 2.0)),
    "door": _c("door", "feature", ["doorway", "entrance"], ["exit", "enter"],
               (0.6, 1.4), (1.6, 2.6)),
    "windowpane": _c("window", "feature", ["windowpane"], [], (0.4, 3.0), (0.6, 3.0)),
    "mirror": _c("mirror", "feature", [], [], (0.3, 2.0), (0.6, 2.4)),
    "painting": _c("painting", "decor", ["picture", "artwork"], [], (0.2, 2.5), (0.6, 2.8)),
}
# fmt: on


# --------------------------------------------------------------------------- label maps


def read_labels(cache_dir, stem: str) -> np.ndarray | None:
    """Cached label map of one frame (uint8: ADE20K class id + 1, 0 = none), or None."""
    path = Path(cache_dir) / f"{stem}.png"
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None


def segment_labels(image_paths, shapes: dict, cache_dir, device="cuda:0", log=print) -> int:
    """Segment frames without cached labels with the ADE20K segmenter (150 classes) and
    write ``<cache_dir>/<stem>.png`` (class id + 1 on the depth grid ``shapes[stem]`` =
    (rows, columns)). Returns how many frames were segmented. Needs the model on disk."""
    cache_dir = Path(cache_dir)
    todo = [p for p in image_paths if read_labels(cache_dir, Path(p).stem) is None]
    if not todo:
        return 0

    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    from .depth import read_rgb

    processor = AutoImageProcessor.from_pretrained(SEGMENTER_NAME)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(SEGMENTER_NAME)
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    model = model.to(device, dtype).eval()
    cache_dir.mkdir(parents=True, exist_ok=True)
    for path in todo:
        rgb = read_rgb(path, 640)
        with torch.no_grad():
            inputs = processor(images=rgb, return_tensors="pt").to(device)
            out = model(pixel_values=inputs["pixel_values"].to(dtype))
            labels = processor.post_process_semantic_segmentation(
                out, target_sizes=[shapes[Path(path).stem]]
            )[0]
        cv2.imwrite(
            str(cache_dir / f"{Path(path).stem}.png"), labels.cpu().numpy().astype(np.uint8) + 1
        )
    log(f"pois: segmented {len(todo)} frames")
    del model
    torch.cuda.empty_cache()
    return len(todo)


def class_names() -> dict[int, str]:
    """ADE20K id → first name, from the segmenter's config on disk (no weights loaded)."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(SEGMENTER_NAME)
    return {int(i): n.split(",")[0].strip() for i, n in config.id2label.items()}


# ------------------------------------------------------------------------------ objects


@dataclass
class Records:
    """Lifted labelled pixels of one class: voxel key, frame number, pixel (u, v)."""

    keys: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    u: list = field(default_factory=list)
    v: list = field(default_factory=list)


def _voxel_key(p: np.ndarray, voxel: float) -> np.ndarray:
    k = np.floor(p / voxel).astype(np.int64)
    return (k[:, 0] + 5000) * 10**8 + (k[:, 1] + 5000) * 10**4 + (k[:, 2] + KEY_Z)


def _voxel_cell(keys: np.ndarray) -> np.ndarray:
    iz = keys % 10**4 - KEY_Z
    iy = (keys // 10**4) % 10**4 - 5000
    ix = keys // 10**8 - 5000
    return np.column_stack((ix, iy, iz))


def _lift_frame(camera, depth, conf, labels, grid: NavGrid, cfg: PoiConfig, openings, wanted):
    """Per wanted class code: ``(keys, u, v)`` of the frame's labelled pixels in 3D (pixels of
    the depth grid, one per voxel)."""
    rows, cols = depth.shape
    if labels.shape != depth.shape:
        labels = cv2.resize(labels, (cols, rows), interpolation=cv2.INTER_NEAREST)
    cam = camera.resized(cols, rows)
    ok = (depth > 0) & ~_edge_mask(depth)
    if conf is not None:
        ok &= conf >= cfg.min_confidence
    m = cfg.label_margin
    if m > 0:
        size = 2 * m + 1
        ok &= ndimage.maximum_filter(labels, size) == ndimage.minimum_filter(labels, size)
    stride = np.zeros_like(ok)
    stride[:: cfg.pixel_stride, :: cfg.pixel_stride] = True
    ok &= stride & np.isin(labels, wanted)
    v, u = np.nonzero(ok)
    if len(u) == 0:
        return {}
    z = depth[v, u].astype(np.float64)
    k = cam.intrinsics
    rays = np.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(len(u))), -1)
    rays = rays @ cam.camera_to_world[:3, :3].T
    keep = np.ones(len(u), bool)
    if openings:
        stop = _plane_hits(cam.centre, rays, openings)
        keep &= ~(stop < 0.97 * z)  # a mirror or glass pane is in front of this depth
    point = grid.to_floor(cam.centre + rays * z[:, None])
    dist = np.linalg.norm(point - grid.to_floor(cam.centre), axis=1)
    keep &= (dist <= cfg.max_range) & (point[:, 2] > -0.15) & (point[:, 2] < 3.2)
    out = {}
    code = labels[v, u]
    for c in np.unique(code[keep]):
        sel = keep & (code == c)
        keys, first = np.unique(_voxel_key(point[sel], cfg.voxel), return_index=True)
        out[int(c)] = (keys, u[sel][first], v[sel][first])
    return out


def _class_label(spec_key: str, spec: ObjectClass, length: float, width: float) -> str:
    """Plain-word label; size words only when the measured size supports them."""
    if spec_key == "sofa":
        if 1.3 <= length < 1.8:
            return "2-seater sofa"
        if 1.8 <= length <= 2.6:
            return "3-seater sofa"
    if spec_key == "bed":
        if width < 1.2 and length >= 1.5:
            return "single bed"
        if 1.35 <= width <= 2.2 and length >= 1.7:
            return "double bed"
    return spec.label


def make_id(slug: str, x: float, y: float) -> str:
    return f"{slug}-x{round(x / ID_CELL):+d}y{round(y / ID_CELL):+d}"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "poi"


def _box_corners(centre, size, yaw) -> np.ndarray:
    """8 corners [8, 3] of an oriented box: centre (x, y, z), size (along, across, height),
    ``yaw`` radians about z (the along axis)."""
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    out = []
    for dz in (-0.5, 0.5):
        for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
            xy = rot @ np.array([dx * size[0], dy * size[1]])
            out.append([centre[0] + xy[0], centre[1] + xy[1], centre[2] + dz * size[2]])
    return np.array(out)


def _instances(recs: Records, key: str, spec: ObjectClass, cam_xy, cfg: PoiConfig, stats: dict):
    """Instances of one class from its lifted records (see the module docstring)."""
    keys = np.concatenate(recs.keys)
    frames = np.concatenate(recs.frames)
    us, vs = np.concatenate(recs.u), np.concatenate(recs.v)
    uniq, inverse, count = np.unique(keys, return_inverse=True, return_counts=True)
    solid = count >= cfg.min_voxel_frames
    if solid.sum() < cfg.min_voxels:
        return []
    cell = _voxel_cell(uniq)
    low = cell[solid].min(0) - cfg.join_gap - 1
    dims = cell[solid].max(0) - low + cfg.join_gap + 2
    dense = np.zeros(dims, bool)
    idx = cell[solid] - low
    dense[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    grown = ndimage.binary_dilation(dense, np.ones((3, 3, 3)), iterations=cfg.join_gap)
    comp_dense, n = ndimage.label(grown, structure=np.ones((3, 3, 3)))
    comp_of_voxel = np.zeros(len(uniq), np.int32)
    ci = cell - low
    inside = solid & (ci >= 0).all(1) & (ci < dims).all(1)
    comp_of_voxel[inside] = comp_dense[ci[inside, 0], ci[inside, 1], ci[inside, 2]]
    comp_of_rec = comp_of_voxel[inverse]

    out = []
    for c in range(1, n + 1):
        vox = np.nonzero(comp_of_voxel == c)[0]
        if len(vox) < cfg.min_voxels:
            continue
        rec = comp_of_rec == c
        fr, per_frame = np.unique(frames[rec], return_counts=True)
        seen = fr[per_frame >= 3]
        if len(seen) < cfg.min_frames:
            stats["dropped_few_frames"] += 1
            continue
        xy_cam = cam_xy[seen]
        if np.ptp(xy_cam, axis=0).max() < cfg.min_camera_spread:
            stats["dropped_few_frames"] += 1
            continue
        centres = (cell[vox] + 0.5) * cfg.voxel
        z0, z1 = np.percentile(centres[:, 2], [2, 98])
        z0, z1 = max(z0 - cfg.voxel / 2, 0.0), z1 + cfg.voxel / 2
        (cx, cy), (rw, rh), angle = cv2.minAreaRect(centres[:, :2].astype(np.float32))
        along, across = max(rw, rh) + cfg.voxel, min(rw, rh) + cfg.voxel
        yaw = math.radians(angle + (0 if rw >= rh else 90))
        if not (spec.length[0] <= along <= spec.length[1] and spec.top[0] <= z1 <= spec.top[1]):
            stats["dropped_size"] += 1
            continue
        out.append(
            {
                "key": key,
                "spec": spec,
                "centre": np.array([cx, cy, (z0 + z1) / 2]),
                "size": np.array([along, across, z1 - z0]),
                "yaw": yaw,
                "frames": seen,
                "frame_pixels": dict(zip(fr.tolist(), per_frame.tolist(), strict=True)),
                "voxels": len(vox),
                "footprint": {tuple(v) for v in cell[vox][:, :2]},
                "rec": rec,
                "us": us,
                "vs": vs,
                "frame_of_rec": frames,
            }
        )
    return out


def _suppress_overlaps(found: list[dict]) -> list[dict]:
    """Of two instances of one furniture group that mostly share a footprint, keep the one whose
    class comes first in ``GROUPS`` (a sofa before an armchair, a television before a painting);
    the segmenter often names one object twice."""
    rank = {k: (g, n) for g, keys in GROUPS.items() for n, k in enumerate(keys)}
    drop = set()
    order = sorted(
        (i for i, f in enumerate(found) if f["key"] in rank),
        key=lambda i: (rank[found[i]["key"]][1], -found[i]["voxels"]),
    )
    for a_pos, a in enumerate(order):
        if a in drop:
            continue
        for b in order[a_pos + 1 :]:
            fa, fb = found[a], found[b]
            if b in drop or rank[fa["key"]][0] != rank[fb["key"]][0]:
                continue
            smaller = max(min(len(fa["footprint"]), len(fb["footprint"])), 1)
            if len(fa["footprint"] & fb["footprint"]) / smaller >= 0.5:
                drop.add(b)
    return [f for i, f in enumerate(found) if i not in drop]


def discover_objects(
    cameras, depth_of, labels_of, grid: NavGrid, cfg: PoiConfig | None = None,
    openings=(), indices=None, names=None, log=print,
):  # fmt: skip
    """Object instances from labels + depth over the chosen frames.

    ``depth_of(i)`` → ``(depth, confidence | None)`` or None; ``labels_of(i)`` → label map
    (class id + 1) or None; ``names`` maps class id → ADE name (default: `class_names`).
    Returns ``(instances, stats)``; each instance is a dict with ``key`` (class name),
    ``centre``/``size``/``yaw`` (floor frame), the frames that saw it and the pixels of every
    lifted point as permille of the image (for `best_view`).
    """
    cfg = cfg or PoiConfig()
    names = names or class_names()
    code_of = {n: i + 1 for i, n in names.items() if n in CLASSES}
    name_of_code = {c: n for n, c in code_of.items()}
    wanted = np.array(sorted(code_of.values()), np.uint8)

    if indices is None:
        indices = np.unique(
            np.linspace(0, len(cameras) - 1, min(cfg.max_frames, len(cameras))).round().astype(int)
        )
    cam_xy = np.array([grid.to_floor(c.centre)[:2] for c in cameras])
    per_class: dict[str, Records] = {}
    used = 0
    for i in indices:
        got_depth, labels = depth_of(int(i)), labels_of(int(i))
        if got_depth is None or labels is None:
            continue
        found = _lift_frame(cameras[i], *got_depth, labels, grid, cfg, list(openings), wanted)
        for code, (keys, u, v) in found.items():
            rec = per_class.setdefault(name_of_code[code], Records())
            rec.keys.append(keys)
            rec.frames.append(np.full(len(keys), i, np.int32))
            rows, cols = got_depth[0].shape  # pixels are stored as permille of the image
            rec.u.append(np.round((u + 0.5) / cols * 1000).astype(np.int16))
            rec.v.append(np.round((v + 0.5) / rows * 1000).astype(np.int16))
        used += 1

    stats = {"frames_used": used, "dropped_few_frames": 0, "dropped_size": 0}
    found = []
    for key, rec in per_class.items():
        found += _instances(rec, key, CLASSES[key], cam_xy, cfg, stats)
    before = len(found)
    found = _suppress_overlaps(found)
    stats["dropped_overlap"] = before - len(found)
    log(f"pois: {len(found)} objects from {used} frames {stats}")
    return found, stats


def best_view(inst: dict) -> dict:
    """The frame that shows the instance best: most lifted points, a box clear of the image
    border preferred. ``bbox_norm`` = [x0, y0, x1, y1] as fractions of the image, padded."""
    best = None
    for frame, count in inst["frame_pixels"].items():
        if count < 3:
            continue
        sel = inst["rec"] & (inst["frame_of_rec"] == frame)
        u, v = inst["us"][sel] / 1000.0, inst["vs"][sel] / 1000.0
        box = [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
        touches = box[0] < 0.01 or box[1] < 0.01 or box[2] > 0.99 or box[3] > 0.99
        score = count * (0.5 if touches else 1.0)
        if best is None or score > best[0]:
            best = (score, frame, box)
    _, frame, box = best
    pad = 0.15 * max(box[2] - box[0], box[3] - box[1]) + 0.01
    box = [max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, 1), min(box[3] + pad, 1)]
    return {"frame": int(frame), "bbox_norm": [round(b, 4) for b in box]}


# ------------------------------------------------------------------- standing points


def _box_distance(xy: np.ndarray, centre, size, yaw) -> np.ndarray:
    """Distance (m) from points ``xy`` [N, 2] to the box footprint (0 inside)."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(xy, float) - np.asarray(centre[:2], float)
    lx, ly = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    return np.hypot(np.maximum(abs(lx) - size[0] / 2, 0), np.maximum(abs(ly) - size[1] / 2, 0))


def _nearest_box_point(xy, centre, size, yaw) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(xy, float) - np.asarray(centre[:2], float)
    lx, ly = d[0] * c + d[1] * s, -d[0] * s + d[1] * c
    lx, ly = np.clip(lx, -size[0] / 2, size[0] / 2), np.clip(ly, -size[1] / 2, size[1] / 2)
    return np.asarray(centre[:2], float) + np.array([lx * c - ly * s, lx * s + ly * c])


def line_clear(grid: NavGrid, a, b, ignore: np.ndarray | None = None) -> bool:
    """No obstacle cell on the straight line a → b (floor metres); ``ignore`` cells are free."""
    obstacle = grid.layers["obstacle"].astype(bool)
    n = max(int(np.hypot(*(np.asarray(b) - a)) / (grid.cell / 2)), 2)
    t = np.linspace(0, 1, n)[:, None]
    pts = np.asarray(a) + (np.asarray(b) - a) * t
    iy = np.floor((pts[:, 1] - grid.origin_xy[1]) / grid.cell).astype(int)
    ix = np.floor((pts[:, 0] - grid.origin_xy[0]) / grid.cell).astype(int)
    h, w = obstacle.shape
    inb = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
    hit = obstacle[iy[inb], ix[inb]]
    if ignore is not None:
        hit = hit & ~ignore[iy[inb], ix[inb]]
    return not hit.any()


def standing_point(grid: NavGrid, centre, size, yaw, camera_xy=(), cfg: PoiConfig | None = None):
    """A walkable cell near the box with a clear line to it, or None.

    Candidates: the given camera positions (where the object was seen) and every walkable
    cell 0.5–2.5 m from the box. Cost: distance from the preferred 1.2 m, a penalty near
    walls, a bonus for camera positions. Returns ``{"xy_m", "distance_m", "source"}``.
    """
    cfg = cfg or PoiConfig()
    walk = grid.walkable
    h, w = walk.shape
    reach = max(size[0], size[1]) / 2 + cfg.stand_max + 0.5
    iy0, ix0 = grid.cell_of((centre[0] - reach, centre[1] - reach))
    iy1, ix1 = grid.cell_of((centre[0] + reach, centre[1] + reach))
    iy0, ix0, iy1, ix1 = max(iy0, 0), max(ix0, 0), min(iy1 + 1, h), min(ix1 + 1, w)
    if iy0 >= iy1 or ix0 >= ix1:
        return None
    ys, xs = np.nonzero(walk[iy0:iy1, ix0:ix1])
    ys, xs = ys + iy0, xs + ix0
    xy = np.column_stack(
        (grid.origin_xy[0] + (xs + 0.5) * grid.cell, grid.origin_xy[1] + (ys + 0.5) * grid.cell)
    )
    clearance = grid.layers["clearance"][ys, xs].astype(float)
    cand = [(xy, clearance, "grid", 0.0)]
    cams = np.asarray(camera_xy, float).reshape(-1, 2)
    if len(cams):
        iyc = np.floor((cams[:, 1] - grid.origin_xy[1]) / grid.cell).astype(int)
        ixc = np.floor((cams[:, 0] - grid.origin_xy[0]) / grid.cell).astype(int)
        ok = (iyc >= 0) & (iyc < h) & (ixc >= 0) & (ixc < w)
        ok[ok] = walk[iyc[ok], ixc[ok]]
        if ok.any():
            cand.append(
                (cams[ok], grid.layers["clearance"][iyc[ok], ixc[ok]].astype(float), "camera", -0.3)
            )
    rows = []
    for pts, clr, source, bonus in cand:
        d = _box_distance(pts, centre, size, yaw)
        good = (d >= cfg.stand_min) & (d <= cfg.stand_max)
        cost = abs(d - cfg.stand_preferred) + np.where(clr < 4, 0.3, 0.0) + bonus
        rows += [(cost[i], pts[i], d[i], source) for i in np.nonzero(good)[0]]
    rows.sort(key=lambda r: r[0])

    # Cells within 15 cm of the box do not count as blocking: the object is an obstacle too.
    yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
    cells = np.column_stack(
        (
            grid.origin_xy[0] + (xx.ravel() + 0.5) * grid.cell,
            grid.origin_xy[1] + (yy.ravel() + 0.5) * grid.cell,
        )
    )
    ignore = np.zeros(walk.shape, bool)
    ignore[iy0:iy1, ix0:ix1] = (_box_distance(cells, centre, size, yaw) <= 0.15).reshape(yy.shape)
    for _, p, d, source in rows[:600]:
        target = _nearest_box_point(p, centre, size, yaw)
        direction = target - p
        norm = np.hypot(*direction)
        end = target - direction / max(norm, 1e-6) * min(0.1, norm / 2)
        if line_clear(grid, p, end, ignore):
            return {
                "xy_m": [round(float(p[0]), 3), round(float(p[1]), 3)],
                "distance_m": round(float(d), 2),
                "source": source,
            }
    return None


# --------------------------------------------------------------------------- POI records


def _world(grid: NavGrid, xyz) -> list[float]:
    return np.round(grid.to_world(np.asarray(xyz, float).reshape(1, 3))[0], 4).tolist()


def _box_record(grid: NavGrid, centre, size, yaw) -> dict:
    corners = _box_corners(centre, size, yaw)
    return {
        "centre_m": np.round(centre, 3).tolist(),
        "size_m": np.round(size, 3).tolist(),
        "yaw_rad": round(float(yaw), 4),
        "corners_m": np.round(corners, 3).tolist(),
        "corners_world": np.round(grid.to_world(corners), 4).tolist(),
        "footprint_m": np.round(corners[:4, :2], 3).tolist(),
    }


def _confidence(frames: int, voxels: int) -> float:
    """0.3 at three frames, 0.7 at ten, 0.9 at thirty; small clusters count less."""
    c = 0.3 + 0.65 * (1 - math.exp(-(frames - 2) / 8))
    return round(float(min(0.95, c * min(1.0, 0.5 + voxels / 40))), 2)


def poi_from_instance(inst: dict, grid: NavGrid, stems, cam_xy) -> dict:
    spec: ObjectClass = inst["spec"]
    size, centre = inst["size"], inst["centre"]
    label = _class_label(inst["key"], spec, size[0], size[1])
    aliases = list(spec.aliases)
    if label != spec.label:
        aliases.append(spec.label)
    view = best_view(inst)
    record = {
        "id": make_id(_slug(inst["key"]), centre[0], centre[1]),
        "label": label,
        "category": spec.category,
        "aliases": aliases,
        "hints": list(spec.hints),
        "kind": "object",
        "class": inst["key"],
        "confidence": _confidence(len(inst["frames"]), inst["voxels"]),
        "frames": len(inst["frames"]),
        "box": _box_record(grid, centre, size, inst["yaw"]),
        "centre_m": np.round(centre, 3).tolist(),
        "centre_world": _world(grid, centre),
        "best_frame": {
            "stem": stems[view["frame"]],
            "index": view["frame"],
            "bbox_norm": view["bbox_norm"],
        },
        "_camera_xy": cam_xy[inst["frames"]],
        "_frame_xy": cam_xy,
    }
    return record


def refine_by_context(pois: list[dict]) -> None:
    """A long table (1.4 m or more) with two chairs within 1.5 m of its edge, or any table with
    three, is also a "dining table"."""
    chairs = [p for p in pois if p.get("class") in ("chair", "swivel chair", "armchair")]
    for p in pois:
        if p.get("class") != "table" or p.get("named_by") == "manual":
            continue
        reach = 1.5 + max(p["box"]["size_m"][:2]) / 2
        near = [c for c in chairs if math.dist(c["centre_m"][:2], p["centre_m"][:2]) <= reach]
        if len(near) >= 3 or (len(near) >= 2 and max(p["box"]["size_m"][:2]) >= 1.4):
            p["label"] = "dining table"
            p["aliases"] = sorted({*p["aliases"], "table"})
            p["hints"] = sorted({*p["hints"], "dine", "dinner"})


def _unique_ids(pois: list[dict]) -> None:
    seen: dict[str, int] = {}
    for p in sorted(pois, key=lambda p: (p["id"], -p["confidence"])):
        n = seen.get(p["id"], 0)
        seen[p["id"]] = n + 1
        if n:
            p["id"] += "b" * n


# ------------------------------------------------------------------------- manual layer


def load_manual(path) -> dict:
    """Read ``pois_manual.json`` (see the module docstring); a missing file is an empty layer."""
    empty = {"version": 1, "rename": [], "delete": [], "add": [], "rooms": []}
    if path is None or not Path(path).exists():
        return empty
    value = json.loads(Path(path).read_text())
    unknown = set(value) - set(empty)
    if unknown:
        raise ValueError(f"pois_manual.json: unknown keys {sorted(unknown)}")
    return {**empty, **value}


def _parse_id(poi_id: str):
    m = re.fullmatch(r"(.+)-x([+-]\d+)y([+-]\d+)b*", poi_id)
    return (m[1], np.array([int(m[2]), int(m[3])]) * ID_CELL) if m else (None, None)


def match_poi(pois: list[dict], ref) -> dict | None:
    """The POI a manual edit means: exact id; else the nearest POI of the same class within
    0.75 m of the position in the id; else (``at``) the nearest POI within 0.5 m of its box."""
    ref = {"id": ref} if isinstance(ref, str) else ref
    for p in pois:
        if p["id"] == ref.get("id"):
            return p
    slug, pos = _parse_id(ref.get("id", ""))
    if slug is not None:
        near = [
            (math.dist(p["centre_m"][:2], pos), p) for p in pois if p["id"].startswith(slug + "-x")
        ]
        near = [t for t in near if t[0] <= 0.75]
        if near:
            return min(near, key=lambda t: t[0])[1]
    if "at" in ref:
        scored = []
        for p in pois:
            b = p["box"]
            d = _box_distance(
                np.array([ref["at"]], float), b["centre_m"], b["size_m"], b["yaw_rad"]
            )[0]
            scored.append((d, p))
        scored = [t for t in scored if t[0] <= 0.5]
        if scored:
            return min(scored, key=lambda t: t[0])[1]
    return None


def lift_pixel(camera, depth, grid: NavGrid, pixel) -> np.ndarray | None:
    """Floor-frame point (x, y, z metres) of a pixel of the undistorted image, via the
    median depth of its 5 × 5 neighbourhood; None without depth."""
    rows, cols = depth.shape
    cam = camera.resized(cols, rows)
    u = float(pixel[0]) * cols / camera.width
    v = float(pixel[1]) * rows / camera.height
    patch = depth[max(int(v) - 2, 0) : int(v) + 3, max(int(u) - 2, 0) : int(u) + 3]
    patch = patch[patch > 0]
    if len(patch) == 0:
        return None
    k = cam.intrinsics
    ray = np.array([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], 1.0])
    return grid.to_floor(cam.centre + (cam.camera_to_world[:3, :3] @ ray) * np.median(patch))


def apply_manual_pois(pois, manual, grid, lift, stems, log=print) -> list[dict]:
    """Apply ``rename`` / ``delete`` / ``add`` to the POI list (new list); return the edits
    that matched nothing in the second result. ``lift(stem, pixel)`` → floor point or None."""
    pois = list(pois)
    unmatched = []
    for edit in manual["delete"]:
        hit = match_poi(pois, edit)
        if hit is None:
            unmatched.append({"delete": edit})
        else:
            pois.remove(hit)
    for edit in manual["rename"]:
        hit = match_poi(pois, edit)
        if hit is None:
            unmatched.append({"rename": edit})
            continue
        hit.setdefault("auto_label", hit["label"])
        keep = [hit["label"], *hit["aliases"]]
        hit["label"] = edit.get("label", hit["label"])
        hit["aliases"] = sorted({*keep, *edit.get("aliases", [])} - {hit["label"]})
        hit["category"] = edit.get("category", hit["category"])
        hit["named_by"] = "manual"
    for edit in manual["add"]:
        if "xy" in edit:
            xy = np.array(edit["xy"], float)
        elif "frame" in edit and "pixel" in edit:
            point = lift(edit["frame"], edit["pixel"])
            xy = None if point is None else point[:2]
        else:
            xy = None
        if xy is None:
            unmatched.append({"add": edit})
            continue
        size = np.array(edit.get("size_m", [0.8, 0.8, 1.0]), float)
        yaw = math.radians(edit.get("yaw_deg", 0.0))
        centre = np.array([xy[0], xy[1], size[2] / 2])
        poi_id = make_id("manual-" + _slug(edit["label"]), xy[0], xy[1])
        pois.append(
            {
                "id": poi_id,
                "label": edit["label"],
                "category": edit.get("category", "place"),
                "aliases": list(edit.get("aliases", [])),
                "hints": list(edit.get("hints", [])),
                "kind": "manual",
                "class": None,
                "confidence": 1.0,
                "frames": 0,
                "box": _box_record(grid, centre, size, yaw),
                "centre_m": np.round(centre, 3).tolist(),
                "centre_world": _world(grid, centre),
                "best_frame": None,
                "named_by": "manual",
                "_camera_xy": np.zeros((0, 2)),
                "_frame_xy": None,
            }
        )
    if unmatched:
        log(f"pois: {len(unmatched)} manual edits matched nothing: {unmatched}")
    return pois, unmatched


def apply_manual_rooms(rooms, manual, grid, room_map) -> list[dict]:
    """Rename rooms (``rooms`` edits); returns the edits that matched nothing."""
    unmatched = []
    for edit in manual["rooms"]:
        hit = None
        if "at" in edit:
            n = room_map.room_index_at(grid, edit["at"])
            hit = rooms[n - 1] if n else None
        elif "id" in edit:
            hit = next((r for r in rooms if r["id"] == edit["id"]), None)
            m = re.fullmatch(r"room-x([+-]\d+)y([+-]\d+)b*", edit["id"])
            if hit is None and m:
                pos = (int(m[1]), int(m[2]))
                near = sorted(rooms, key=lambda r: math.dist(r["centre_m"], pos))
                hit = near[0] if near and math.dist(near[0]["centre_m"], pos) <= 1.5 else None
        if hit is None:
            unmatched.append({"rooms": edit})
            continue
        hit["auto_label"] = hit.get("label")
        hit["label"] = edit["label"]
        hit["aliases"] = sorted(set(edit.get("aliases", [])))
        hit["confidence"] = 1.0
        hit["named_by"] = "manual"
    return unmatched


# ----------------------------------------------------------------------------- the build


def _room_standing_point(grid: NavGrid, room_map: RoomMap, number: int):
    """The walkable cell of the room nearest its centre among the roomiest 60%."""
    mask = (room_map.labels == number) & grid.walkable
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    clear = grid.layers["clearance"][ys, xs].astype(float)
    ok = clear >= 0.6 * clear.max()
    xy = np.column_stack(
        (
            grid.origin_xy[0] + (xs[ok] + 0.5) * grid.cell,
            grid.origin_xy[1] + (ys[ok] + 0.5) * grid.cell,
        )
    )
    centre = np.array([xy[:, 0].mean(), xy[:, 1].mean()])
    p = xy[np.argmin(np.linalg.norm(xy - centre, axis=1))]
    return {
        "xy_m": [round(float(p[0]), 3), round(float(p[1]), 3)],
        "distance_m": 0.0,
        "source": "grid",
    }


def _route_record(grid: NavGrid, start, standing, limit: float) -> dict:
    if standing is None:
        return {"found": False, "length_m": None, "reason": "no standing point"}
    r = route(grid, start, standing["xy_m"])
    if r.polyline is None or r.length_m > limit:
        return {"found": False, "length_m": None, "reason": r.reason or "route too long"}
    return {"found": True, "length_m": round(r.length_m, 2), "reason": ""}


def _view_record(grid, poi, standing, eye_z, cam_centres):
    """Camera pose for a fly-to: the camera that saw the object when it is the standing
    point's source, else eye height above the standing point; looking at the box centre."""
    if standing is None:
        return None
    x, y = standing["xy_m"]
    pos = np.array([x, y, eye_z])
    look = np.array(poi["box"]["centre_m"], float)
    look[2] = min(look[2], 1.2)
    return {
        "position_m": np.round(pos, 3).tolist(),
        "position_world": _world(grid, pos),
        "look_at_m": np.round(look, 3).tolist(),
        "look_at_world": _world(grid, look),
    }


def build_pois(
    cameras, depth_of, labels_of, grid: NavGrid, cfg: PoiConfig | None = None,
    openings=(), manual=None, indices=None, names=None, frame_stems=None, log=print,
    room_namer=None,
):  # fmt: skip
    """The POI contract (a dict, see the module docstring) of one capture.

    ``room_namer(grid, room_map)`` (or None) renames the rooms after the object rule and before
    the manual edits, and returns statistics (`spacegen.room_names.photo_room_namer`).
    ``manual`` is a `load_manual` dict (or None). ``frame_stems`` default to the camera names
    without extension. Pure computation: no files are read or written, except through the
    callables.
    """
    t0 = time.time()
    cfg = cfg or PoiConfig()
    manual = manual or load_manual(None)
    stems = frame_stems or [Path(c.name).stem for c in cameras]
    names = names or class_names()
    cam_floor = np.array([grid.to_floor(c.centre) for c in cameras])
    cam_xy = cam_floor[:, :2]
    eye_z = float(np.median(cam_floor[:, 2]))
    doorways = [o for o in openings if o["kind"] == "doorway"]

    found, stats = discover_objects(
        cameras, depth_of, labels_of, grid, cfg, openings, indices, names, log
    )
    pois = [poi_from_instance(inst, grid, stems, cam_xy) for inst in found]
    refine_by_context(pois)

    def lift(stem, pixel):
        i = stems.index(stem) if stem in stems else None
        got = depth_of(i) if i is not None else None
        return None if got is None else lift_pixel(cameras[i], got[0], grid, pixel)

    pois, unmatched = apply_manual_pois(pois, manual, grid, lift, stems, log)
    _unique_ids(pois)

    room_map = split_rooms(grid, cfg, doorways)
    rooms = room_map.rooms
    start = grid.camera_path_xy[0] if len(grid.camera_path_xy) else cam_xy[0]
    numbers = [room_map.nearest_room_index(grid, p["centre_m"][:2]) for p in pois]
    paint_footprints(grid, room_map, [p["box"]["footprint_m"] for p in pois], numbers)
    finish_rooms(grid, room_map)
    for p, number in zip(pois, numbers, strict=True):
        p["room"] = rooms[number - 1]["id"] if number else None
    name_rooms(rooms, pois)
    room_names = room_namer(grid, room_map) if room_namer is not None else None
    unmatched += apply_manual_rooms(rooms, manual, grid, room_map)

    for p in pois:
        b = p["box"]
        stand = standing_point(
            grid, b["centre_m"], b["size_m"], b["yaw_rad"], p.pop("_camera_xy"), cfg
        )
        p.pop("_frame_xy")
        if stand is None and p["kind"] == "manual":
            from .navmap import snap

            cell = snap(grid, p["centre_m"][:2], 1.5)
            if cell is not None:
                xy = grid.centre_of(*cell)
                stand = {
                    "xy_m": [round(xy[0], 3), round(xy[1], 3)],
                    "distance_m": round(math.dist(xy, p["centre_m"][:2]), 2),
                    "source": "snap",
                }
        p["standing_point"] = (
            None if stand is None else {**stand, "xy_world": _world(grid, [*stand["xy_m"], 0.0])}
        )
        p["view"] = _view_record(grid, p, stand, eye_z, cam_floor)
        p["route_from_start"] = _route_record(grid, start, stand, cfg.route_ceiling)
    for number, room in enumerate(rooms, start=1):
        stand = _room_standing_point(grid, room_map, number)
        room["standing_point"] = (
            None if stand is None else {**stand, "xy_world": _world(grid, [*stand["xy_m"], 0.0])}
        )
        room["route_from_start"] = _route_record(grid, start, stand, cfg.route_ceiling)
        room["kind"] = "room"
        room["centre_world"] = _world(grid, [*room["centre_m"], 0.0])
        room["pois"] = [p["id"] for p in pois if p["room"] == room["id"]]
        room.pop("n", None)

    pois.sort(key=lambda p: (p["room"] or "", p["class"] or "", p["id"]))
    reach = [p for p in pois if p["standing_point"] is not None]
    stats.update(
        {
            "pois": len(pois),
            "rooms": len(rooms),
            "pois_with_standing_point": len(reach),
            "pois_routable": sum(p["route_from_start"]["found"] for p in pois),
            "room_names": room_names,
            "runtime_s": round(time.time() - t0, 1),
        }
    )
    return {
        "version": VERSION,
        "frame": {
            "description": "floor frame: x, y metres on the floor (y up), z up, floor z = 0",
            "origin_xy": list(grid.origin_xy),
            "cell_m": grid.cell,
            "shape_yx": list(grid.shape),
            "metres_per_unit": grid.mpu,
            "world_to_floor": {
                "rotation": np.asarray(grid.rotation).tolist(),
                "origin": np.asarray(grid.origin).tolist(),
                "formula": "floor = (world - origin) @ rotation.T * metres_per_unit",
            },
        },
        "start_xy_m": np.round(start, 3).tolist(),
        "pois": pois,
        "rooms": rooms,
        "search": {"docs": build_index(pois, rooms), "rules": "spacegen.pois_search docstring"},
        "manual": {"unmatched": unmatched},
        "stats": stats,
        "provenance": {
            "segmenter": SEGMENTER_NAME,
            "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
            "manual_sha1": hashlib.sha1(json.dumps(manual, sort_keys=True).encode()).hexdigest()[
                :12
            ],
        },
    }, room_map


def build_run(
    run, out_dir=None, config: PoiConfig | None = None, manual_path=None, nav_dir=None,
    device: str = "cuda:0", log=print,
):  # fmt: skip
    """POIs of a finished run folder (``sfm/``, ``frames/``, ``depth/``); files go to
    ``<out_dir or run>/pois/`` and ``nav_demo.html`` (see `pois_export`).

    The navigation grid is read from ``nav_dir``, else ``<out>/nav``, else ``<run>/nav``;
    when none exists it is built (CPU, minutes) into ``<out>/nav``. Frames without cached
    labels are segmented on ``device`` (cache ``<out>/pois/seg/``). The manual layer is
    ``manual_path``, else ``<out>/pois_manual.json``. Returns the contract.
    """
    from .navmap import build_run as build_nav
    from .navmap import load_depth, load_navgrid, load_openings
    from .pois_export import write_outputs
    from .room_names import photo_room_namer
    from .sfm import load_solution

    config = config or PoiConfig()
    run = Path(run)
    out = Path(out_dir) if out_dir is not None else run
    solution = load_solution(run / "sfm", run / "frames")
    cameras = solution.cameras
    stems = [p.stem for p in solution.image_paths]
    depth_dir = run / "depth"

    nav = next(
        (
            Path(d)
            for d in (nav_dir, out / "nav", run / "nav")
            if d and (Path(d) / "grid.json").exists()
        ),
        None,
    )
    if nav is None:
        build_nav(run, out, log=log)
        nav = out / "nav"
    grid = load_navgrid(nav)

    indices = np.unique(
        np.linspace(0, len(cameras) - 1, min(config.max_frames, len(cameras))).round().astype(int)
    )

    def depth_of(i):
        return load_depth(depth_dir, stems[i], solution.image_paths[i])

    first = depth_of(int(indices[0]))
    shapes = {stems[i]: first[0].shape for i in indices}
    seg_dir = out / "pois" / "seg"
    segment_labels([solution.image_paths[i] for i in indices], shapes, seg_dir, device, log)

    contract, room_map = build_pois(
        cameras, depth_of, lambda i: read_labels(seg_dir, stems[i]), grid, config,
        load_openings(depth_dir), load_manual(manual_path or out / "pois_manual.json"),
        indices, None, stems, log, photo_room_namer(solution, config, device, log),
    )  # fmt: skip
    contract["provenance"]["run"] = str(run)
    contract["provenance"]["navgrid"] = str(nav)
    write_outputs(contract, grid, room_map, out, lambda i: solution.image_paths[i])
    return contract
