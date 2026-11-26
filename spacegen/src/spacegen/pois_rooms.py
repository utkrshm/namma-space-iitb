"""Rooms and zones: the walkable grid split at doorway-like bottlenecks.

Input: a `navmap.NavGrid` (floor frame: x, y metres, z up; arrays ``[iy, ix]``, y up) and,
when present, opening planes of kind "doorway" (`navmap.load_openings`, world units).
Output: `RoomMap` with an integer ``labels`` raster on the grid (0 = no room, k = room k) and
one dict per room (``id``, ``label``, ``centre_m``, ``elongation``; after `finish_rooms`
``polygon_m``, ``area_m2``, ``bbox_m``). Cells under POI footprints are added with
`paint_footprints` before `finish_rooms`. `find_doorways` lists the doorway between each pair
of touching rooms; `room_images` picks camera frames taken inside each room.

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

Names: rooms are not named from their contents. They get generic ids "Room A", "Room B", ...
in order of area, largest first (cells of the final label raster; ties by x then y of the
centre), so a viewer can offer a list and the user names the rooms. ``label`` equals ``id``.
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
    # Generic ids by area, largest first; the raster is renumbered so room k is rooms[k - 1].
    order = sorted(
        range(len(rooms)),
        key=lambda i: (
            -int((labels == i + 1).sum()),
            rooms[i]["centre_m"][0],
            rooms[i]["centre_m"][1],
        ),
    )
    lookup = np.zeros(len(rooms) + 1, np.int16)
    for new, old in enumerate(order, start=1):
        lookup[old + 1] = new
    labels = lookup[labels]
    rooms = [rooms[old] for old in order]
    for number, room in enumerate(rooms, start=1):
        room["n"] = number
        room["id"] = room["label"] = room_name(number - 1)
        room["aliases"], room["confidence"] = [], 1.0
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


def room_name(index: int) -> str:
    """ "Room A" for 0, "Room B" for 1, ... "Room Z", then "Room AA", "Room AB", ..."""
    letters = ""
    n = index + 1
    while n:
        n, rest = divmod(n - 1, 26)
        letters = chr(ord("A") + rest) + letters
    return f"Room {letters}"


def find_doorways(grid: NavGrid, room_map: RoomMap, openings=(), snap_m: float = 0.6) -> list[dict]:
    """The doorway between each pair of touching rooms.

    Two walkable cells (8-neighbours) with different room labels lie on the boundary between
    the watershed basins, which is where the free width is smallest. Boundary cells of one
    pair that touch each other form one doorway (two separate groups: two doorways).

    Each doorway: ``id`` ("door-A-B", "-2" for a second one), ``rooms`` (two room ids),
    ``centre_m`` ([x, y, 0], floor frame, metres, z up), ``width_m`` (extent of the boundary
    cells along their principal axis plus one cell), ``source``. ``openings`` are the opening
    planes (`navmap.load_openings`); when one of kind "doorway" has its floor footprint within
    ``snap_m`` of the boundary centre, that plane's footprint centre and length replace the
    boundary values (``source`` "reflector"), since it was measured, not inferred.
    """
    labels = room_map.labels
    walk = grid.walkable
    by_pair: dict[tuple[int, int], np.ndarray] = {}
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        h, w = labels.shape
        ya, yb = (slice(0, h - dy), slice(dy, h))
        xa, xb = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
        la, lb = labels[ya, xa], labels[yb, xb]
        both = walk[ya, xa] & walk[yb, xb] & (la > 0) & (lb > 0) & (la != lb)
        for iy, ix in zip(*np.nonzero(both), strict=True):
            a, b = int(la[iy, ix]), int(lb[iy, ix])
            key = (min(a, b), max(a, b))
            mask = by_pair.setdefault(key, np.zeros(labels.shape, bool))
            mask[iy + ya.start, ix + xa.start] = True
            mask[iy + yb.start, ix + xb.start] = True

    planes = []
    for plane in (o for o in openings if o["kind"] == "doorway"):
        n = np.asarray(plane["plane"][:3], float)
        base = -float(plane["plane"][3]) * n / (n @ n)
        a0, a1 = (np.asarray(a, float) for a in plane["axes"])
        b = plane["bounds"]
        corners = [base + u * a0 + v * a1 for u in b[:2] for v in b[2:]]
        xy = grid.to_floor(np.array(corners))[:, :2]
        if 0.5 <= np.ptp(xy, axis=0).max() <= 2.5:
            planes.append(xy)

    out = []
    for (a, b), mask in sorted(by_pair.items()):
        pieces, count = ndimage.label(mask, structure=np.ones((3, 3)))
        for piece in range(1, count + 1):
            ys, xs = np.nonzero(pieces == piece)
            xy = np.column_stack(
                (
                    grid.origin_xy[0] + (xs + 0.5) * grid.cell,
                    grid.origin_xy[1] + (ys + 0.5) * grid.cell,
                )
            )
            centre = xy.mean(0)
            axis = np.linalg.svd(xy - centre, full_matrices=False)[2][0]
            width = float(np.ptp((xy - centre) @ axis)) + grid.cell
            source = "watershed"
            near = [p for p in planes if np.linalg.norm(p.mean(0) - centre) <= snap_m]
            if near:
                best = min(near, key=lambda p: np.linalg.norm(p.mean(0) - centre))
                centre, width, source = best.mean(0), float(np.ptp(best, axis=0).max()), "reflector"
            out.append(
                {
                    "rooms": [room_map.rooms[a - 1]["id"], room_map.rooms[b - 1]["id"]],
                    "centre_m": [round(float(centre[0]), 3), round(float(centre[1]), 3), 0.0],
                    "width_m": round(width, 2),
                    "source": source,
                }
            )
    seen: dict[str, int] = {}
    for door in out:
        base = "door-" + "-".join(r.removeprefix("Room ") for r in door["rooms"])
        seen[base] = seen.get(base, 0) + 1
        door["id"] = base if seen[base] == 1 else f"{base}-{seen[base]}"
    return out


def room_images(rooms: list[dict], frames: list[dict], limit: int = 12) -> dict[str, list[dict]]:
    """Frames taken inside each room, up to ``limit`` spread along the walk.

    ``frames``: dicts with ``name``, ``centre_m`` (camera centre [x, y(, z)], floor metres)
    and ``t_s``, in capture order. A frame belongs to the room whose ``polygon_m`` holds its
    camera centre. Returns ``{room id: [{"frame", "t_s", "centre_m"}, ...]}`` in capture
    order; when more than ``limit`` frames qualify, ``limit`` evenly spaced ones (by order)
    are kept.
    """
    out: dict[str, list[dict]] = {}
    for room in rooms:
        contour = np.asarray(room["polygon_m"], np.float32).reshape(-1, 1, 2)
        inside = [
            f
            for f in frames
            if cv2.pointPolygonTest(
                contour, (float(f["centre_m"][0]), float(f["centre_m"][1])), False
            )
            >= 0
        ]
        if len(inside) > limit:
            pick = np.linspace(0, len(inside) - 1, limit).round().astype(int)
            inside = [inside[i] for i in pick]
        out[room["id"]] = [
            {
                "frame": f["name"],
                "t_s": round(float(f["t_s"]), 2),
                "centre_m": [round(float(v), 3) for v in f["centre_m"][:2]],
            }
            for f in inside
        ]
    return out
