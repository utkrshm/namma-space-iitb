"""Rooms and zones: the walkable grid split at doorway-like bottlenecks.

Input: a `navmap.NavGrid` (floor frame: x, y metres, z up; arrays ``[iy, ix]``, y up) and,
when present, opening planes of kind "doorway" (`navmap.load_openings`, world units).
Output: `RoomMap` with an integer ``labels`` raster on the grid (0 = no room, k = room k) and
one dict per room (``id``, ``centre_m``, ``elongation``; after `finish_rooms` ``polygon_m``,
``area_m2``, ``bbox_m``; after `name_rooms` ``label``, ``confidence``, ``aliases``). Cells
under POI footprints are added with `paint_footprints` before `finish_rooms`.

Method (watershed on the width of free space):

1. ``width`` = distance of each walkable cell to the nearest non-walkable cell plus the agent
   radius (the grid is already shrunk by it), in metres: half the clear width at that point.
   Cells of a doorway plane (when the capture has one) are set to 0.
2. Every local maximum of ``width`` is a seed; basins grow from the seeds by flooding from
   the highest cells down (priority flood), as in a watershed.
3. Neighbouring basins are merged when the lower of the two peaks is less than
   ``room_peak_height`` above the saddle between them (a doorway is much narrower than the
   rooms it joins; furniture bays are not). Basins whose peak is below ``room_peak_min``
   are merged into their widest neighbour; rooms smaller than ``room_min_area`` are dropped
   (the largest basin is always kept, so a capture of one small room has one room).
4. Labels spread over floor and obstacle cells within ``room_reach`` of the walkable area
   and over notches narrower than ``room_close`` (floor never seen under a bed), so a click
   on a sofa or bed resolves to its room; polygons are the outer contour of
   each label (simplified to ~5 cm).

Naming (`name_rooms`) uses the POIs inside: bathroom (toilet, bathtub, shower), kitchen
(refrigerator, stove, oven, microwave, dishwasher, or sink with a counter), bedroom (bed),
living room (sofa), dining area (a "dining table": long, with chairs around it), study (desk or
computer), corridor (no content, long and narrow), else "room N".
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from .config import PoiConfig
from .navmap import NavGrid

NEIGHBOURS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


@dataclass
class RoomMap:
    labels: np.ndarray  # int16 [iy, ix]; 0 = no room
    rooms: list[dict] = field(default_factory=list)  # room k is rooms[k - 1]

    def room_index_at(self, grid: NavGrid, xy) -> int:
        """Room number (1-based) at the point, 0 when outside every room."""
        iy, ix = grid.cell_of(xy)
        h, w = self.labels.shape
        return int(self.labels[iy, ix]) if 0 <= iy < h and 0 <= ix < w else 0

    def nearest_room_index(self, grid: NavGrid, xy, limit: float = 1.5) -> int:
        """Room number at the point, else of the nearest labelled cell within ``limit`` m."""
        here = self.room_index_at(grid, xy)
        if here:
            return here
        iy, ix = grid.cell_of(xy)
        r = math.ceil(limit / grid.cell)
        h, w = self.labels.shape
        y0, y1, x0, x1 = max(iy - r, 0), min(iy + r + 1, h), max(ix - r, 0), min(ix + r + 1, w)
        if y0 >= y1 or x0 >= x1:
            return 0
        ys, xs = np.nonzero(self.labels[y0:y1, x0:x1])
        if len(ys) == 0:
            return 0
        d = np.hypot(ys + y0 - iy, xs + x0 - ix) * grid.cell
        j = int(d.argmin())
        return int(self.labels[ys[j] + y0, xs[j] + x0]) if d[j] <= limit else 0


def _doorway_mask(grid: NavGrid, doorways: list[dict]) -> np.ndarray:
    """Cells under doorway planes (floor footprint of each plane's bounds, 10 cm wide)."""
    mask = np.zeros(grid.shape, np.uint8)
    for plane in doorways:
        n = np.asarray(plane["plane"][:3], float)
        d = float(plane["plane"][3])
        a0, a1 = (np.asarray(a, float) for a in plane["axes"])
        b = plane["bounds"]
        base = -d * n / (n @ n)
        corners = [base + u * a0 + v * a1 for u in b[:2] for v in b[2:]]
        xy = grid.to_floor(np.array(corners))[:, :2]
        extent = np.ptp(xy, axis=0).max()
        if not 0.5 <= extent <= 2.5:
            continue
        pts = ((xy - grid.origin_xy) / grid.cell).astype(np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(mask, hull, 1)
        cv2.polylines(mask, [hull], True, 1, thickness=max(1, round(0.1 / grid.cell)))
    return mask.astype(bool)


def _flood(width: np.ndarray, walk: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Priority flood from labelled seeds, highest ``width`` first (watershed)."""
    h, w = walk.shape
    labels = seeds.copy()
    heap = [(-width[y, x], y, x) for y, x in zip(*np.nonzero(seeds), strict=True)]
    heapq.heapify(heap)
    while heap:
        _, y, x = heapq.heappop(heap)
        for dy, dx in NEIGHBOURS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and walk[ny, nx] and labels[ny, nx] == 0:
                labels[ny, nx] = labels[y, x]
                heapq.heappush(heap, (-width[ny, nx], ny, nx))
    return labels


def _saddles(width: np.ndarray, labels: np.ndarray) -> dict[tuple[int, int], float]:
    """Highest pass between each pair of touching basins: max over borders of min(width)."""
    out: dict[tuple[int, int], float] = {}
    for sl_a, sl_b in [
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
    ]:
        la, lb = labels[sl_a], labels[sl_b]
        edge = (la > 0) & (lb > 0) & (la != lb)
        for a, b, v in zip(
            la[edge], lb[edge], np.minimum(width[sl_a], width[sl_b])[edge], strict=True
        ):
            key = (int(min(a, b)), int(max(a, b)))
            out[key] = max(out.get(key, 0.0), float(v))
    return out


def _merge_basins(width, labels, cfg: PoiConfig) -> np.ndarray:
    parent = {int(k): int(k) for k in np.unique(labels) if k}
    peak = {k: float(width[labels == k].max()) for k in parent}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    saddles = sorted(_saddles(width, labels).items(), key=lambda kv: -kv[1])
    for (a, b), saddle in saddles:
        ra, rb = root(a), root(b)
        if ra != rb and min(peak[ra], peak[rb]) - saddle < cfg.room_peak_height:
            parent[rb] = ra
            peak[ra] = max(peak[ra], peak[rb])

    # Narrow leftovers (a doorway's own basin, a nook) join their widest neighbour.
    for (a, b), _ in saddles:
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        low, high = (ra, rb) if peak[ra] < peak[rb] else (rb, ra)
        if peak[low] < cfg.room_peak_min:
            parent[low] = high
    lookup = np.zeros(labels.max() + 1, np.int32)
    for k in parent:
        lookup[k] = root(k)
    return lookup[labels]


def _spread(labels: np.ndarray, grid: NavGrid, cfg: PoiConfig) -> np.ndarray:
    """Give floor / obstacle cells near a room that room's label (nearest labelled cell)."""
    lay = grid.layers
    solid = (lay["floor_seen"] == 1) | (lay["obstacle"] == 1) | (lay["camera_path"] == 1)
    dist, (iy, ix) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    near = solid & (labels == 0) & (dist * grid.cell <= cfg.room_reach)
    out = labels.copy()
    out[near] = labels[iy[near], ix[near]]

    # Floor never seen (under a bed, behind a sofa) inside a notch of the room is the room's.
    radius = max(round(cfg.room_close / grid.cell), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    for number in np.unique(labels[labels > 0]):
        closed = cv2.morphologyEx((out == number).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        out[(closed > 0) & (out == 0)] = number
    return out


def _polygon(mask: np.ndarray, grid: NavGrid) -> list[list[float]]:
    mask = ndimage.binary_fill_holes(mask).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    contour = cv2.approxPolyDP(contour, 1.0, True)[:, 0, :]
    return [
        [round(grid.origin_xy[0] + (x + 0.5) * grid.cell, 3),
         round(grid.origin_xy[1] + (y + 0.5) * grid.cell, 3)]
        for x, y in contour
    ]  # fmt: skip


def split_rooms(grid: NavGrid, cfg: PoiConfig | None = None, doorways=()) -> RoomMap:
    """Rooms of a navigation grid (see the module docstring)."""
    cfg = cfg or PoiConfig()
    walk = grid.walkable
    if not walk.any():
        return RoomMap(np.zeros(grid.shape, np.int16))

    agent = float(grid.params.get("agent_radius", 0.25))
    width = (ndimage.distance_transform_edt(walk) * grid.cell + agent) * walk
    width = ndimage.gaussian_filter(width, 1.0) * walk
    if len(doorways):
        width[_doorway_mask(grid, list(doorways))] = 0.0

    peaks = (width == ndimage.maximum_filter(width, size=5)) & (width > 0) & walk
    seeds, _ = ndimage.label(peaks, structure=np.ones((3, 3)))
    basins = _flood(width, walk, seeds.astype(np.int32))
    merged = _merge_basins(width, basins, cfg)

    # Keep each room's largest connected piece; small pieces join the nearest room.
    labels = np.zeros(grid.shape, np.int16)
    keep = []
    for k in np.unique(merged):
        if k == 0:
            continue
        comp, n = ndimage.label(merged == k)
        sizes = ndimage.sum(np.ones_like(comp), comp, range(1, n + 1))
        keep.append((int(sizes.max()), k, comp == (1 + int(np.argmax(sizes)))))
    keep.sort(key=lambda t: -t[0])
    keep = [t for i, t in enumerate(keep) if i == 0 or t[0] * grid.cell**2 >= cfg.room_min_area]
    for number, (_, _, mask) in enumerate(keep, start=1):
        labels[mask] = number
    labels = _spread(labels, grid, cfg)

    rooms = []
    for number in range(1, len(keep) + 1):
        mask = labels == number
        ys, xs = np.nonzero(mask)
        pts = np.column_stack((xs, ys)).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_side, short_side = max(rw, rh) * grid.cell, max(min(rw, rh), 1) * grid.cell
        walk_xy = np.column_stack(np.nonzero(mask & walk))[:, ::-1]
        centre_cell = walk_xy.mean(0) if len(walk_xy) else np.array([xs.mean(), ys.mean()])
        centre = (
            grid.origin_xy[0] + (centre_cell[0] + 0.5) * grid.cell,
            grid.origin_xy[1] + (centre_cell[1] + 0.5) * grid.cell,
        )
        rooms.append(
            {
                "n": number,
                "centre_m": [round(centre[0], 3), round(centre[1], 3)],
                "elongation": round(float(long_side / short_side), 2),
                "short_side_m": round(float(short_side), 2),
            }
        )
    # Stable ids: the room's centre on a 1 m grid; numbers in reading order (x, then y).
    taken: set[str] = set()
    for room in sorted(rooms, key=lambda r: (r["centre_m"][0], r["centre_m"][1])):
        qx, qy = (round(v) for v in room["centre_m"])
        rid = f"room-x{qx:+d}y{qy:+d}"
        while rid in taken:
            rid += "b"
        taken.add(rid)
        room["id"] = rid
    return RoomMap(labels, rooms)


def paint_footprints(grid: NavGrid, room_map: RoomMap, footprints: list, numbers: list) -> None:
    """Give unlabelled cells under each footprint (floor polygon, metres) its room number, so a
    click on a bed whose floor was never seen still resolves to the bed's room."""
    for polygon, number in zip(footprints, numbers, strict=True):
        if not number:
            continue
        pts = ((np.asarray(polygon, float) - grid.origin_xy) / grid.cell).astype(np.int32)
        mask = np.zeros(grid.shape, np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        room_map.labels[(mask > 0) & (room_map.labels == 0)] = number


def finish_rooms(grid: NavGrid, room_map: RoomMap) -> None:
    """Add ``polygon_m``, ``area_m2`` and ``bbox_m`` (from the final label raster) to the rooms."""
    for number, room in enumerate(room_map.rooms, start=1):
        mask = room_map.labels == number
        ys, xs = np.nonzero(mask)
        room["polygon_m"] = _polygon(mask, grid)
        room["area_m2"] = round(float(mask.sum() * grid.cell**2), 2)
        room["bbox_m"] = [
            round(grid.origin_xy[0] + xs.min() * grid.cell, 3),
            round(grid.origin_xy[1] + ys.min() * grid.cell, 3),
            round(grid.origin_xy[0] + (xs.max() + 1) * grid.cell, 3),
            round(grid.origin_xy[1] + (ys.max() + 1) * grid.cell, 3),
        ]


def _name_from_contents(classes: list[str], room: dict) -> tuple[str | None, float]:
    """``(name, confidence)`` from the classes inside and the room's shape, or (None, 0)."""
    have = set(classes)
    if have & {"toilet", "bathtub", "shower"}:
        return "bathroom", 0.8
    if have & {"refrigerator", "stove", "oven", "microwave", "dishwasher"}:
        return "kitchen", 0.8
    if "sink" in have and have & {"counter", "countertop", "kitchen island"}:
        return "kitchen", 0.6
    if "bed" in have:
        return "bedroom", 0.8
    if "sofa" in have:
        return "living room", 0.8 if "television receiver" in have else 0.6
    if "dining table" in have:
        return "dining area", 0.5
    if have & {"desk", "computer"}:
        return "study", 0.5
    if room["elongation"] >= 3.0 and room["short_side_m"] <= 1.8:
        return "corridor", 0.4
    return None, 0.0


def name_rooms(rooms: list[dict], pois: list[dict]) -> None:
    """Set ``label``, ``confidence``, ``aliases``, ``contents`` of each room, in place.

    ``pois`` carry ``class`` and ``room`` (room id). Rooms of the same name are numbered in
    reading order; rooms with no content are "room 1", "room 2", ...
    """
    ordered = sorted(rooms, key=lambda r: (r["centre_m"][0], r["centre_m"][1]))
    names = {}
    for room in ordered:
        inside = [p for p in pois if p.get("room") == room["id"]]
        classes = [p["class"] for p in inside if p.get("class")]
        classes += [p["label"] for p in inside if p["label"] == "dining table"]
        room["contents"] = sorted(set(classes))
        names[room["id"]] = _name_from_contents(classes, room)
    totals: dict[str, int] = {}
    for name, _ in names.values():
        if name:
            totals[name] = totals.get(name, 0) + 1
    seen: dict[str, int] = {}
    blank = 0
    for room in ordered:
        name, conf = names[room["id"]]
        base = name
        if name is None:
            blank += 1
            name, conf = f"room {blank}", 0.3
        elif totals[name] > 1:
            seen[name] = seen.get(name, 0) + 1
            name = f"{name} {seen[name]}"
        room["label"], room["confidence"] = name, conf
        room["aliases"] = [base] if base and base != name else []
