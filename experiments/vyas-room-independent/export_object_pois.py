"""Generate object-only Vyas POIs and export the Gausswalk site contract.

Run with the shared spacegen environment:
  /home/utkarsh/namma-space-iitb-vyas/spacegen/.venv/bin/python /home/utkarsh/r2-wt/openings/experiments/vyas-room-independent/export_object_pois.py

This runs the real spacegen object tagger, then adapts its generated bundle. It refuses
to overwrite the destination; all input scene and navigation artifacts are read-only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

SCENE = "vyas-room-r2"
RUN = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/vyas_room_r2")
NAV = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/r2/wp5/round2/vyas_room_r2/nav")
TARGET_BUNDLE = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/r2/viewer_kit/vyas_room_r2/nav_bundle.json")
SITE_POI_EXPORT = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/r2/rooms_v2/screens/vyas-room-r2-pois.json")
OUTPUT = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/vyas-room-mcmc-direct-20261128/pois-job")
SPACEGEN = Path("/home/utkarsh/r2-wt/integ/spacegen")
PYTHON = Path("/home/utkarsh/namma-space-iitb-vyas/spacegen/.venv/bin/python")
FRAME_TOLERANCE = 1e-9


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def assert_matching_frame(nav_grid: dict[str, Any], target_bundle: dict[str, Any]) -> None:
    """Reject navigation frames that would misplace POIs in the target site scene."""
    grid_transform = nav_grid.get("world_to_floor")
    grid_scale = nav_grid.get("metres_per_unit")
    target_transform = target_bundle.get("transforms", {}).get("world_to_floor")
    if not grid_transform or grid_scale is None or not target_transform:
        raise ValueError("Navigation grid or target site bundle is missing its world_to_floor frame")
    target_scale = target_transform.get("metres_per_unit")
    if target_scale is None:
        raise ValueError("Target site bundle is missing world_to_floor.metres_per_unit")

    for part in ("rotation", "origin"):
        left = grid_transform.get(part)
        right = target_transform.get(part)
        if left is None or right is None or len(left) != len(right):
            raise ValueError(f"Navigation and site {part} shapes do not match")
        left_values = [value for row in left for value in row] if part == "rotation" else left
        right_values = [value for row in right for value in row] if part == "rotation" else right
        if len(left_values) != len(right_values) or any(
            abs(float(a) - float(b)) > FRAME_TOLERANCE for a, b in zip(left_values, right_values)
        ):
            raise ValueError(f"Navigation grid {part} does not match the target site frame")

    if abs(float(grid_scale) - float(target_scale)) > FRAME_TOLERANCE:
        raise ValueError("Navigation grid scale does not match the target site frame")


def distance_to_polygon(point: list[float], polygon: list[list[float]]) -> float:
    """Match the site's navkit distanceToPolygon rule, including polygon edges."""
    x, y = point
    inside = False
    best = math.inf
    for index, (x0, y0) in enumerate(polygon):
        x1, y1 = polygon[(index + 1) % len(polygon)]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            inside = not inside
        dx, dy = x1 - x0, y1 - y0
        t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(x - x0 - t * dx, y - y0 - t * dy))
    return 0.0 if inside else best


def site_room_at(rooms: list[dict[str, Any]], point: list[float]) -> dict[str, Any] | None:
    """Match web-site navkit.roomAt: smallest-area containing polygon, otherwise none."""
    containing = [room for room in rooms if distance_to_polygon(point, room["polygon_m"]) == 0]
    return min(containing, key=lambda room: room["area_m2"]) if containing else None


def assert_site_rooms_match_target(site_export: dict[str, Any], target_bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Use site room IDs/names, but require their polygons to match target bundle geometry."""
    if site_export.get("scene") != SCENE:
        raise ValueError(f"Room export is for scene {site_export.get('scene')!r}, not {SCENE!r}")
    target_rooms = target_bundle.get("rooms", [])
    site_rooms = site_export.get("rooms", [])
    if not target_rooms or not site_rooms:
        raise ValueError("Target bundle or site POI export has no rooms")
    for site_room in site_rooms:
        if not any(site_room.get("polygon_m") == target_room.get("polygon_m") for target_room in target_rooms):
            raise ValueError(f"Site room {site_room.get('id')!r} polygon differs from target bundle geometry")
    return site_rooms


def assert_consistent_export(export: dict[str, Any]) -> None:
    room_ids = {room["id"] for room in export["rooms"]}
    poi_ids = {poi["id"] for poi in export["pois"]}
    if any(poi["room"] is not None and poi["room"] not in room_ids for poi in export["pois"]):
        raise ValueError("Export contains a POI association to a room outside the exported site rooms")
    for room in export["rooms"]:
        expected = [poi["id"] for poi in export["pois"] if poi["room"] == room["id"]]
        if room["pois"] != expected:
            raise ValueError(f"Room {room['id']!r} POI list does not match POI room references")
    docs = export["search"]["docs"]
    docs_by_id = {doc["id"]: doc for doc in docs}
    if len(docs_by_id) != len(docs) or set(docs_by_id) != poi_ids | room_ids:
        raise ValueError("Search documents do not cover exported POIs and rooms exactly once")
    for poi in export["pois"]:
        if docs_by_id[poi["id"]].get("room") != poi["room"]:
            raise ValueError(f"Search document for {poi['id']!r} has stale room association")


def export_contract(bundle: dict[str, Any], target_rooms: list[dict[str, Any]]) -> dict[str, Any]:
    """Adapt the real spacegen POI file to the site's PoiExport shape."""
    pois = bundle.get("pois")
    if not isinstance(pois, list) or not pois:
        raise ValueError("Generated backend bundle has no object POIs")
    if any(poi.get("kind") != "object" for poi in pois):
        raise ValueError("Object-only export unexpectedly contains a non-object POI")

    backend_frame = bundle.get("frame", {})
    transform = backend_frame.get("world_to_floor")
    scale = backend_frame.get("metres_per_unit")
    if not transform or not transform.get("rotation") or not transform.get("origin") or scale is None:
        raise ValueError("Generated backend frame is missing its measured world_to_floor transform or scale")

    required_poi_fields = {"id", "label", "confidence", "centre_m"}
    if any(not required_poi_fields.issubset(poi) for poi in pois):
        raise ValueError("Generated POI is missing a required site field")

    site_pois = []
    for poi in pois:
        matched_room = site_room_at(target_rooms, poi["centre_m"][:2])
        site_pois.append({
            "id": poi["id"],
            "label": poi["label"],
            "category": poi.get("category"),
            "aliases": poi.get("aliases", []),
            "hints": poi.get("hints", []),
            "kind": "object",
            "confidence": poi["confidence"],
            "room": matched_room["id"] if matched_room else None,
            "centre_m": poi["centre_m"],
            "box": {key: poi["box"][key] for key in ("centre_m", "size_m", "yaw_rad", "footprint_m") if key in poi.get("box", {})},
            "standing_point": ({key: poi["standing_point"][key] for key in ("xy_m", "distance_m")
                                if key in poi["standing_point"]} if poi.get("standing_point") else None),
            "view": ({"position_m": poi["view"]["position_m"], "look_at_m": poi["view"]["look_at_m"]}
                     if poi.get("view") else None),
            "thumbnail": poi.get("thumbnail"),
            "route_from_start": poi.get("route_from_start"),
        })

    frame = {
        "description": "floor frame: x, y metres on the floor (y up), z up, floor z = 0",
        "world_to_floor": transform,
        "scale": scale,
        "provenance": {"source": "spacegen.pois.build_run", **bundle.get("provenance", {})},
    }
    return {
        "version": 1,
        "exported_by": "gausswalk",
        "scene": SCENE,
        "frame": frame,
        "pois": site_pois,
        "rooms": [
            {key: room[key] for key in (
                "id", "label", "aliases", "confidence", "polygon_m", "area_m2", "centre_m",
                "standing_point", "route_from_start",
            )} | {
                "standing_point": ({"xy_m": room["standing_point"]["xy_m"]}
                                   if room.get("standing_point") else None),
                "pois": [poi["id"] for poi in site_pois if poi["room"] == room["id"]],
            }
            for room in target_rooms
        ],
        "search": {"docs": []},
        "manual": {"version": 1, "rename": [], "delete": [], "add": [], "rooms": []},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--nav", type=Path, default=NAV)
    parser.add_argument("--target-bundle", type=Path, default=TARGET_BUNDLE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    destination = args.out / "pois.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to replace existing output: {destination}")
    if not args.run.is_dir() or not args.nav.is_dir():
        raise FileNotFoundError(f"Input run or nav folder missing: {args.run}, {args.nav}")
    target_bundle = read_json(args.target_bundle)
    nav_frame = read_json(args.nav / "grid.json")
    assert_matching_frame(nav_frame, target_bundle)
    if not PYTHON.is_file():
        raise FileNotFoundError(f"Expected shared spacegen interpreter: {PYTHON}")
    if not (SPACEGEN / "src/spacegen/pois.py").is_file():
        raise FileNotFoundError(f"spacegen checkout is missing: {SPACEGEN / 'src/spacegen/pois.py'}")

    backend_output = args.out / "backend"
    command = [
        str(PYTHON), str(SPACEGEN / "scripts/pois.py"), str(args.run),
        "--out", str(backend_output), "--nav", str(args.nav),
        "--room-names", "objects", "--device", args.device,
    ]
    environment = os.environ.copy()
    source_path = str(SPACEGEN / "src")
    environment["PYTHONPATH"] = source_path + os.pathsep + environment.get("PYTHONPATH", "")
    check_segmenter = (
        "import transformers; from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation; "
        "from huggingface_hub import try_to_load_from_cache; "
        "from spacegen.pois import SEGMENTER_NAME; "
        "files = ('config.json', 'preprocessor_config.json', 'model.safetensors'); "
        "missing = [name for name in files if not try_to_load_from_cache(SEGMENTER_NAME, name)]; "
        "assert not missing, f'Mask2Former cache is incomplete: {missing}'"
    )
    subprocess.run(
        [str(PYTHON), "-c", check_segmenter],
        cwd=SPACEGEN,
        env=environment,
        check=True,
    )

    # Reserving this unique output folder before starting prevents concurrent jobs from
    # sharing or clobbering an in-progress backend run.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(exist_ok=False)
    subprocess.run(command, cwd=SPACEGEN, env=environment, check=True)

    backend_bundle = read_json(backend_output / "pois" / "pois.json")
    assert_matching_frame(
        {"world_to_floor": backend_bundle.get("frame", {}).get("world_to_floor"),
         "metres_per_unit": backend_bundle.get("frame", {}).get("metres_per_unit")},
        target_bundle,
    )
    backend_thumbnails = backend_output / "pois" / "thumbs"
    if not backend_thumbnails.is_dir():
        raise FileNotFoundError(f"Tagger did not write expected thumbnails: {backend_thumbnails}")
    site_thumbnails = args.out / "thumbs"
    shutil.copytree(backend_thumbnails, site_thumbnails, dirs_exist_ok=False)
    missing_thumbnails = [
        poi["thumbnail"] for poi in backend_bundle.get("pois", [])
        if poi.get("thumbnail") and not (args.out / poi["thumbnail"]).is_file()
    ]
    if missing_thumbnails:
        raise FileNotFoundError(f"Generated POI thumbnails missing from export: {missing_thumbnails}")
    from spacegen.pois_search import build_index

    target_rooms = assert_site_rooms_match_target(read_json(SITE_POI_EXPORT), target_bundle)
    site_rows = export_contract(backend_bundle, target_rooms)
    site_rows["search"] = {"docs": build_index(site_rows["pois"], site_rows["rooms"])}
    export = site_rows
    assert_consistent_export(export)
    with destination.open("x", encoding="utf-8") as target:
        json.dump(export, target, indent=2)
        target.write("\n")
    (args.out / "README.txt").write_text(
        "Vyas object POI export\n"
        "======================\n"
        "pois.json is a standalone Gausswalk POI export. It was generated for review and was not\n"
        "copied into or deployed to the website. Keep the sibling thumbs/ directory with pois.json\n"
        "to resolve its relative thumbnail paths.\n\n"
        "Room IDs and labels come from the saved site POI export. Its polygons were checked against\n"
        "the target site nav_bundle.json before use. Each generated object's\n"
        "centre_m is assigned with the site's navkit.roomAt polygon rule; objects outside every\n"
        "room have room=null. Room membership lists and search docs are rebuilt from those final\n"
        "associations.\n\n"
        "Import warning: web-site/src/poi/io.ts imports by POI id and centre. It ignores exported\n"
        "room-ID differences when a POI centre is unchanged; room edits rename only room IDs that\n"
        "already exist in the base bundle. If an exported ID already exists but its centre differs,\n"
        "the importer treats it as moved and clears that base POI's view, thumbnail, and route.\n"
        "This is a standalone review export, not a site deployment or safe replacement for site data.\n"
        "Keep thumbs/ beside pois.json to resolve its relative thumbnail paths.\n",
        encoding="utf-8",
        errors="strict",
    )
    print(f"Wrote {destination} ({len(export['pois'])} generated object POIs)")


if __name__ == "__main__":
    main()
