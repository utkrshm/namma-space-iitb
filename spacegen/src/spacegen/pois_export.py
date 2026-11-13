"""Files of a POI run: ``pois.json``, ``rooms.png``, ``thumbs/``, ``search_demo.json`` and
the self-contained ``nav_demo.html``.

Layout under ``<out>/``: ``pois/pois.json`` (the contract of `spacegen.pois`; floor frame,
metres), ``pois/rooms.png`` (north up, 4 px per 5 cm cell: rooms tinted, POIs as dots with
labels), ``pois/thumbs/<id>.jpg`` (crop of each POI's best frame, longest side 240 px),
``pois/search_demo.json`` (queries with their results, from `pois_search.search`) and
``nav_demo.html`` (no external requests: contract, walkable grid, map picture and thumbnails
are embedded; the page repeats the search ranking and the route planner in JavaScript).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from .contracts import write_text_atomic
from .navmap import NavGrid
from .pois_rooms import RoomMap
from .pois_search import search

TEMPLATE = Path(__file__).parent / "templates" / "nav_demo.html"
SCALE = 4  # pixels per grid cell in rooms.png
TINTS = [
    (120, 170, 235),
    (130, 200, 120),
    (235, 170, 110),
    (190, 130, 210),
    (110, 205, 205),
    (225, 200, 100),
    (170, 170, 170),
    (230, 140, 160),
]  # fmt: skip (BGR)
DEMO_QUERIES = [
    "sofa", "couch", "3 seater sofa", "bed", "double bed", "fridge", "tv", "wardrobe",
    "where can I sit", "table", "kitchen", "bedroom", "bed in bedroom", "sofa near tv",
    "refridgerator", "quantum",
]  # fmt: skip


def base_picture(grid: NavGrid, scale: int = SCALE) -> np.ndarray:
    """BGR picture of the grid, north up: unknown dark, floor light, walkable lighter,
    obstacles dark grey. ``scale`` pixels per cell."""
    lay = grid.layers
    img = np.full((*grid.shape, 3), 40, np.uint8)
    img[lay["floor_seen"] == 1] = (150, 150, 150)
    img[lay["walkable"] == 1] = (235, 235, 235)
    img[lay["obstacle"] == 1] = (90, 90, 90)
    img = np.ascontiguousarray(img[::-1])
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def _px(grid: NavGrid, xy, scale: int = SCALE) -> tuple[int, int]:
    return (
        round((xy[0] - grid.origin_xy[0]) / grid.cell * scale),
        round((grid.shape[0] - (xy[1] - grid.origin_xy[1]) / grid.cell) * scale),
    )


def rooms_picture(contract: dict, grid: NavGrid, room_map: RoomMap) -> np.ndarray:
    """``rooms.png``: the base picture with tinted rooms, outlines, POI dots and labels."""
    img = base_picture(grid)
    tint = img.copy()
    labels = np.kron(room_map.labels[::-1], np.ones((SCALE, SCALE), np.int16))
    for number in range(1, len(contract["rooms"]) + 1):
        tint[labels == number] = TINTS[(number - 1) % len(TINTS)]
    img = cv2.addWeighted(img, 0.55, tint, 0.45, 0)
    for room in contract["rooms"]:
        pts = np.array([_px(grid, p) for p in room["polygon_m"]], np.int32)
        cv2.polylines(img, [pts], True, (60, 60, 60), 2, cv2.LINE_AA)
        cv2.putText(img, f"{room['label']} ({room['area_m2']:.0f} m2)", _px(grid, room["centre_m"]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)  # fmt: skip
    for poi in contract["pois"]:
        at = _px(grid, poi["centre_m"])
        colour = (0, 120, 255) if poi["kind"] == "object" else (200, 60, 160)
        cv2.circle(img, at, 6, colour, -1, cv2.LINE_AA)
        cv2.circle(img, at, 6, (255, 255, 255), 1, cv2.LINE_AA)
        if poi["standing_point"]:
            cv2.line(img, at, _px(grid, poi["standing_point"]["xy_m"]), colour, 1, cv2.LINE_AA)
        cv2.putText(img, poi["label"], (at[0] + 8, at[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 1, cv2.LINE_AA)  # fmt: skip
    cv2.circle(img, _px(grid, contract["start_xy_m"]), 8, (0, 0, 220), 2, cv2.LINE_AA)
    return img


def write_thumbnails(contract: dict, image_path_of, out_dir: Path, size: int = 240) -> int:
    """Crop each POI's best frame (``best_frame.bbox_norm``) to ``thumbs/<id>.jpg``.
    ``image_path_of(index)`` → path of the undistorted frame image. Returns how many."""
    thumbs = Path(out_dir) / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    count = 0
    for poi in contract["pois"]:
        best = poi.get("best_frame")
        poi["thumbnail"] = None
        if not best:
            continue
        image = cv2.imread(str(image_path_of(best["index"])))
        if image is None:
            continue
        h, w = image.shape[:2]
        x0, y0, x1, y1 = best["bbox_norm"]
        crop = image[
            int(y0 * h) : max(int(y1 * h), int(y0 * h) + 2),
            int(x0 * w) : max(int(x1 * w), int(x0 * w) + 2),
        ]
        scale = size / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(thumbs / f"{poi['id']}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
        poi["thumbnail"] = f"thumbs/{poi['id']}.jpg"
        count += 1
    return count


def search_demo(contract: dict, queries=DEMO_QUERIES, k: int = 5) -> list[dict]:
    index = contract["search"]["docs"]
    return [{"query": q, "results": search(index, q, k)} for q in queries]


def _data_uri(data: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def nav_demo_html(contract: dict, grid: NavGrid, out_dir: Path) -> str:
    """The page text: template with the contract, grid, map picture and thumbnails embedded."""
    walk = grid.layers["walkable"].astype(np.uint8)
    clearance = grid.layers["clearance"].astype(np.uint8)
    slim = []
    for p in contract["pois"]:
        slim.append(
            {k: p[k] for k in ("id", "label", "category", "kind", "confidence", "centre_m", "room")}
            | {"standing_point": p["standing_point"], "route_from_start": p["route_from_start"]}
        )
    rooms = [
        {k: r[k] for k in ("id", "label", "confidence", "centre_m", "polygon_m", "area_m2")}
        | {
            "kind": "room",
            "standing_point": r["standing_point"],
            "route_from_start": r["route_from_start"],
        }
        for r in contract["rooms"]
    ]
    thumbs = {}
    for p in contract["pois"]:
        path = Path(out_dir) / "pois" / (p.get("thumbnail") or "")
        if p.get("thumbnail") and path.exists():
            thumbs[p["id"]] = _data_uri(path.read_bytes(), "image/jpeg")
    ok, png = cv2.imencode(".png", base_picture(grid, 3))
    assert ok
    data = {
        "pois": slim,
        "rooms": rooms,
        "index": contract["search"]["docs"],
        "start_xy_m": contract["start_xy_m"],
        "thumbs": thumbs,
        "map_png": _data_uri(png.tobytes(), "image/png"),
        "grid": {
            "origin_xy": list(grid.origin_xy),
            "cell": grid.cell,
            "ny": grid.shape[0],
            "nx": grid.shape[1],
            "params": {
                "snap_limit": grid.params.get("snap_limit", 0.5),
                "clearance_weight": grid.params.get("clearance_weight", 2.0),
                "clearance_preferred": grid.params.get("clearance_preferred", 0.5),
            },
            "walk": base64.b64encode(walk.tobytes()).decode(),
            "clear": base64.b64encode(clearance.tobytes()).decode(),
        },
    }
    text = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.read_text().replace("__DATA__", text)


def write_outputs(contract: dict, grid: NavGrid, room_map: RoomMap, out_dir, image_path_of) -> Path:
    """Write every file listed in the module docstring; returns ``<out>/pois``."""
    out_dir = Path(out_dir)
    folder = out_dir / "pois"
    folder.mkdir(parents=True, exist_ok=True)
    write_thumbnails(contract, image_path_of, folder)
    cv2.imwrite(str(folder / "rooms.png"), rooms_picture(contract, grid, room_map))
    demo = search_demo(contract)
    write_text_atomic(folder / "search_demo.json", json.dumps(demo, indent=1) + "\n")
    write_text_atomic(folder / "pois.json", json.dumps(contract, indent=1) + "\n")
    write_text_atomic(out_dir / "nav_demo.html", nav_demo_html(contract, grid, out_dir))
    return folder
