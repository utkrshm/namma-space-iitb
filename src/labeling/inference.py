"""Contextual room voting and depth-localized, deduplicated object detections."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.bundle.geometry import (
    estimate_frame,
    navigation,
    read_mesh,
    save_geometry,
    transform,
)
from src.bundle.navigation import NavigationSettings
from src.labeling.model import DEFAULT_MODEL_ID, PhotoNamer

PROMPT = """The images are nearby capture frames of the same physical space, in capture order.
Use the earlier images as context; report the zone and key features for the LAST image only.
Name its functional room/zone in plain words appropriate to the actual building (for example
corridor, lift lobby, stairwell, lecture hall, office cabin, laboratory, reception). Use unknown
when not identifiable. Do not limit names to household room types.
Report ONLY these key navigation features, and nothing else:
- fire exit: a fire exit or emergency exit sign, or the exit door it marks (fire
  extinguishers, hose reels and alarms are NOT fire exits)
- stairs: a staircase (one box for the whole flight)
- lectern: a lectern or podium
- reception: a reception or front desk
- floor number: a sign stating the floor you are on, e.g. "4" or "4th Floor" (a lift sign
  listing the floors a lift serves is NOT a floor number)
- room name: a plate or sign naming or numbering one specific room, office, lab, hall or
  person's cabin, e.g. "405A", "Dr. A. Kumar", "Homi Bhabha Gallery" (notices and
  instructions such as "Silence please" are NOT room names)
- cabin: an enclosed individual office cabin
Never report anything else: no floor tiles, walls, ceilings, doors, door handles, switches,
windows, pipes, posters, notices, furniture, bins or decorations. One detection per physical
feature; most images have no key features and an empty detections list.
Read signs exactly, without guessing missing text; skip a floor number or room name whose
text you cannot read clearly. For each detection give category exactly as
named above, a tight full-image bbox [left,top,right,bottom] in 0..1000, the exact readable text
(floor number, room name or sign text) or null, confidence high/medium/low and evidence in at most
eight words. Return one line of minified JSON only: {"zone":"functional name","sign_text":null,
"detections":[{"category":"stairs","bbox":[0,0,100,100],"text":null,"confidence":"high",
"evidence":"..."}]}.
"""

# Canonical key-feature category -> other names the model may use for it. Any detection whose
# category is not one of these is dropped, so the viewer only shows key navigation features.
KEY_FEATURES = {
    "fire exit": (
        "emergency exit",
        "fire exit sign",
        "exit sign",
        "emergency exit sign",
        "fire escape",
    ),
    "stairs": ("staircase", "stairway", "stairwell", "stair", "steps"),
    "lectern": ("podium",),
    "reception": ("front desk", "reception desk", "help desk"),
    "floor number": ("floor sign", "floor number sign", "floor plate", "floor indicator"),
    "room name": (
        "room sign",
        "room number",
        "room name sign",
        "door sign",
        "name plate",
        "nameplate",
    ),
    "cabin": ("office cabin", "cabin door"),
}
_KEY_FEATURE_NAMES = {
    alias: name for name, aliases in KEY_FEATURES.items() for alias in (name, *aliases)
}
CONFIDENCE = {"high": 0.9, "medium": 0.6, "low": 0.3}
TEXT_FEATURES = {"room name", "floor number"}


NOTICE_WORDS = (
    "silence",
    "please",
    "quiet",
    "no smoking",
    "do not",
    "keep ",
    "caution",
    "only",
    "capacity",
    "allowed",
)
EQUIPMENT_WORDS = ("extinguisher", "hose", "alarm", "hydrant")
# A room-name sign has a number, a person's title or one of these words (room types and job
# titles on cabin nameplates); slogans and brand
# names on walls have none of them.
ROOM_WORDS = (
    "room",
    "lab",
    "hall",
    "gallery",
    "toilet",
    "washroom",
    "restroom",
    "office",
    "library",
    "cabin",
    "class",
    "theatre",
    "theater",
    "studio",
    "canteen",
    "cafeteria",
    "pantry",
    "store",
    "department",
    "dept",
    "centre",
    "center",
    "lounge",
    "auditorium",
    "reception",
    "chamber",
    # job titles on cabin nameplates
    "counsel",
    "director",
    "dean",
    "hod",
    "professor",
    "faculty",
    "coordinator",
    "registrar",
)
PERSON_TITLE = re.compile(r"\b(dr|prof|mr|mrs|ms|shri|smt)\b\.?", re.IGNORECASE)


def key_feature(category):
    """Canonical key-feature name for a model category, or None for anything else."""
    name = re.sub(r"\s+", " ", str(category or "").strip().lower().replace("_", " "))
    return _KEY_FEATURE_NAMES.get(name)


def checked_feature(category, text):
    """Final (category, text) for a detection, or (None, None) to drop it.

    Rules for mistakes the model makes despite the prompt (checked on SJT frames):
    - fire safety equipment (extinguisher, hose reel, alarm) is not a fire exit or room;
    - any sign reading "fire exit" / "emergency exit" is a fire exit;
    - fire exits, stairs, cabins, lecterns and receptions are shown by category, so their
      text is dropped (sightings then merge by position alone);
    - a room name or floor number needs readable text; 1-2 digits is a floor plate, three or
      more digits a room number; a floor number names one floor, not the list a lift serves;
    - long "room names" are notice boards; notices ("Silence please", "Staff only") are not rooms;
      a room name needs a number, a person's title (Dr., Prof.) or a room word (lab, gallery).
    """
    category = key_feature(category)
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    lower = text.lower()
    if category is None or any(word in lower for word in EQUIPMENT_WORDS):
        return None, None
    if "fire exit" in lower or "emergency exit" in lower or lower == "exit":
        category = "fire exit"
    if category not in TEXT_FEATURES:
        return category, None
    if not text:
        return None, None
    if re.fullmatch(r"\d{1,2}", text):
        category = "floor number"
    elif re.fullmatch(r"\d{3,}[a-z]?", lower):
        category = "room name"
    if category == "floor number" and re.search(r"[,&]|\band\b", text):
        return None, None
    if category == "room name" and (
        len(text) > 40
        or any(w in lower for w in NOTICE_WORDS)
        or not (
            re.search(r"\d", text)
            or PERSON_TITLE.search(text)
            or any(w in lower for w in ROOM_WORDS)
        )
    ):
        return None, None
    return category, text


DEFAULT_MAX_MESH_TRIANGLES = 2_000_000


def estimate_scene_frame(scene, cameras, vertices, depth_config):
    """Use metric coordinates only when the current SfM manifest declares them."""
    sfm = Path(scene) / "sfm"
    manifest_path = sfm / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest.get("coordinate_frame") == "pockettrack_floor_anchor_meters":
        report_path = sfm / "pockettrack_report.json"
        if (
            not report_path.is_file()
            or json.loads(report_path.read_text()).get("status") != "passed"
        ):
            raise ValueError("PocketTrack metric SfM requires a passed pockettrack_report.json")
        if depth_config.get("metres_per_unit", 1.0) != 1.0:
            raise ValueError("PocketTrack metric poses require depth.metres_per_unit = 1")
        return estimate_frame(cameras, vertices, metric=True, up=[0, 1, 0])
    return estimate_frame(cameras, vertices)


def build_prompt(special_instructions):
    """Append caller text verbatim at the end of the actual model question."""
    if not isinstance(special_instructions, str):
        raise TypeError("special_instructions must be a string")
    return PROMPT + special_instructions


def normalized_name(value):
    name = re.sub(r"\s+", " ", str(value or "").strip().lower().replace("_", " "))
    return {
        "corridor": "hallway or corridor",
        "hallway": "hallway or corridor",
        "restroom": "bathroom",
        "washroom": "bathroom",
        "dustbin": "bin",
        "trash bin": "bin",
        "extinguisher": "fire extinguisher",
    }.get(name, name or "unknown")


def vote(zones):
    """Unrestricted contextual votes: low-confidence unknowns remain in denominator."""
    counts = Counter(normalized_name(z) for z in zones)
    counts.pop("unknown", None)
    if not counts:
        return {"label": "unknown", "category": "unknown", "confidence": 0.0, "counts": {}}
    ranked = sorted(counts, key=lambda z: (-counts[z], z))
    winner = ranked[0]
    share = counts[winner] / max(1, len(zones))
    secondary = [z for z in ranked[1:] if counts[z] >= max(2, 0.25 * len(zones))]
    return {
        "label": " + ".join([winner, *secondary]),
        "category": winner,
        "confidence": share,
        "counts": dict(counts),
    }


def valid_box(value):
    try:
        box = np.asarray(value, dtype=float)
    except (ValueError, TypeError):
        return None
    if box.shape != (4,) or not np.isfinite(box).all():
        return None
    x0, y0, x1, y1 = box
    return box if 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000 else None


def load_depth(scene, path):
    target = scene / "depth" / "selected" / f"{path.stem}.npz"
    with np.load(target, allow_pickle=False) as data:
        depth = np.asarray(data["depth"], float)
        confidence = data["confidence"] if "confidence" in data else np.ones_like(depth)
    if depth.ndim != 2 or confidence.shape != depth.shape:
        raise ValueError(f"Invalid selected camera-Z depth: {target}")
    return np.where(np.isfinite(depth) & (depth > 0) & (confidence > 0), depth, 0)


def image_zones(answers, floor_centers):
    """Group consecutive matching image labels; polygons approximate camera coverage only."""
    groups = []
    current = None
    assignments = {}
    for index in sorted(answers):
        label = normalized_name(answers[index]["zone"])
        if label == "unknown":
            current = None
            assignments[index] = None
            continue
        if current is None or current["label"] != label:
            current = {"label": label, "indices": []}
            groups.append(current)
        current["indices"].append(index)

    rooms = []
    for number, group in enumerate(groups, 1):
        indices = group["indices"]
        points = np.asarray(floor_centers)[indices, :2]
        lo, hi = points.min(axis=0) - 0.25, points.max(axis=0) + 0.25
        center = points.mean(axis=0)
        room_id = f"room-{number}"
        assignments.update({i: room_id for i in indices})
        rooms.append(
            {
                "id": room_id,
                "label": group["label"],
                "aliases": [],
                "confidence": 1.0,
                "polygon_m": [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]],
                "area_m2": float(np.prod(hi - lo)),
                "centre_m": center.tolist(),
                "standing_point": {"xy_m": center.tolist()},
                "route_from_start": None,
                "pois": [],
                "room_images": [],
                "boundary_source": (
                    "approximate camera-path bounding box, not physical room boundary"
                ),
            }
        )
    return rooms, assignments


def same_sign(a, b):
    """Whether two sign readings name the same sign, allowing small misreadings.

    Room numbers must match exactly (405 and 405A are different rooms); names may differ by a
    few letters ("Dr. Vikas Vijayvargiya" / "Dr.Vikas vijayargiya") or one may contain the other.
    """
    a = re.sub(r"[^a-z0-9]", "", str(a or "").lower())
    b = re.sub(r"[^a-z0-9]", "", str(b or "").lower())
    if a == b:
        return True
    if not a or not b or sum(c.isalpha() for c in a + b) < 8:
        return False
    if min(len(a), len(b)) >= 6 and (a in b or b in a):
        return True
    return SequenceMatcher(None, a, b).ratio() >= 0.85


def deduplicate(predictions, radius=0.45):
    """Merge nearby same-category/sign detections, retaining every source observation."""
    merged = []
    for item in predictions:
        other = next(
            (
                p
                for p in merged
                if p["category"] == item["category"]
                and same_sign(p.get("text"), item.get("text"))
                and np.linalg.norm(np.array(p["centre_m"]) - item["centre_m"]) <= radius
            ),
            None,
        )
        if other is None:
            merged.append(dict(item, evidence=list(item["evidence"])))
        else:
            other["evidence"].extend(item["evidence"])
            observations = np.array([e["position_world"] for e in other["evidence"]])
            # Linear averaging commutes with the common world→floor transform.
            other["position"] = np.mean(observations, axis=0).tolist()
            n = len(other["evidence"])
            other["centre_m"] = (
                (np.array(other["centre_m"]) * (n - 1) + item["centre_m"]) / n
            ).tolist()
            other["confidence"] = max(other["confidence"], item["confidence"])
            if "box" in other:
                other["box"]["centre_m"] = other["centre_m"]
            if other.get("view"):
                other["view"]["look_at_m"] = other["centre_m"]
    for index, item in enumerate(merged):
        item["id"] = f"poi-{index + 1:05d}"
    return merged


def _ask_with_retry(model, images, prompt, retry_prompt, max_new_tokens, invalid_file, logger):
    """Transformers backend: one retry on the labelled image alone after invalid JSON."""
    try:
        return model.ask(images, prompt, max_new_tokens)
    except ValueError as error:
        if not str(error).startswith("Label model did not return valid JSON:"):
            raise
        invalid_file.write_text(str(error))
        logger.warning("Invalid JSON for %s; retrying with current image only", images[-1].name)
        return model.ask(images[-1:], retry_prompt, max_new_tokens)


def predict_frames(ctx, config):
    from src.labeling import project_box_to_world

    scene, output = Path(ctx.output_root), ctx.stage_dir("labeling")
    solution = ctx.load_solution()
    if not solution.cameras:
        raise ValueError("Label inference requires registered cameras")
    existing_only = config.get("existing_answers_only", False)
    nav_file = output / "navigation.npz"
    # Answers-only runs reuse the saved frame and grid, unless the grid predates local floor
    # heights (bundle/navigation.py): navigation needs only the mesh, never the label model.
    reuse_grid = False
    if existing_only and nav_file.is_file():
        with np.load(nav_file, allow_pickle=False) as data:
            grid = dict(data)
        reuse_grid = "floor" in grid
    if reuse_grid:
        frame = json.loads((output / "scene_frame.json").read_text())
    else:
        mesh_path = scene / "geometry" / "mesh.ply"
        ctx.logger.info("loading labeling geometry: %s", mesh_path)
        vertices, faces, _ = read_mesh(mesh_path)
        ctx.logger.info(
            "loaded labeling mesh: %s vertices, %s triangles",
            f"{len(vertices):,}",
            f"{len(faces):,}",
        )
        max_triangles = config.get("max_mesh_triangles", DEFAULT_MAX_MESH_TRIANGLES)
        if type(max_triangles) is not int or max_triangles <= 0:
            raise ValueError("labeling.max_mesh_triangles must be a positive integer")
        if len(faces) > max_triangles:
            raise ValueError(
                f"Labeling mesh has {len(faces):,} triangles; navigation rasterization "
                "is limited to "
                f"{max_triangles:,} by labeling.max_mesh_triangles. Increase that setting or "
                "regenerate a smaller geometry mesh."
            )
        frame_file = output / "scene_frame.json"
        frame = (
            json.loads(frame_file.read_text())
            if existing_only and frame_file.is_file()
            else estimate_scene_frame(
                scene, solution.cameras, vertices, ctx.config.get("depth", {})
            )
        )
    centers = np.array([np.linalg.inv(c.world_to_camera)[:3, 3] for c in solution.cameras])
    floor_centers = transform(centers, frame["floor_from_world"])
    if not reuse_grid:
        ctx.logger.info("rasterizing floor and navigation geometry")
        bundle_config = ctx.config.get("bundle", {})
        grid = navigation(
            transform(vertices, frame["floor_from_world"]),
            faces,
            floor_centers,
            float(bundle_config.get("nav_cell", 0.1)),
            NavigationSettings.from_config(bundle_config.get("navigation")),
        )
        save_geometry(output, frame, grid)
    paths = list(map(Path, solution.image_paths))
    (output / "answers").mkdir(exist_ok=True)
    (output / "pois_thumbs").mkdir(exist_ok=True)
    (output / "room_thumbs").mkdir(exist_ok=True)
    prompt = build_prompt(config.get("special_instructions", ""))
    model = None
    backend = config.get("backend", "transformers")
    if backend not in ("transformers", "vllm"):
        raise ValueError("labeling.backend must be 'transformers' or 'vllm'")
    if not existing_only and backend == "transformers":
        ctx.logger.info("loading label model %s", config.get("model", DEFAULT_MODEL_ID))
        model = PhotoNamer(
            config.get("model", DEFAULT_MODEL_ID),
            config.get("four_bit", True),
            ctx.config.get("runtime", {}).get("device", "cuda:0"),
            int(config.get("long_side", 1024)),
        )
    previous_coverage = {}
    if (existing_only or config.get("reuse_answers", False)) and (
        output / "coverage.json"
    ).exists():
        previous_coverage = {
            row["frame"]: row for row in json.loads((output / "coverage.json").read_text())
        }
    if existing_only:
        for i, path in enumerate(paths):
            answer_file = f"answers/{i:06d}.json"
            if path.name not in previous_coverage and (output / answer_file).is_file():
                previous_coverage[path.name] = {
                    "answer": answer_file,
                    "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
    predictions, answers, coverage = [], {}, []
    try:
        stride = max(1, int(config.get("frame_stride", 1)))
        frame_indices = [
            i
            for i in range(0, len(paths), stride)
            if not existing_only or paths[i].name in previous_coverage
        ]
        if existing_only and not frame_indices:
            raise ValueError("No existing recorded image answers to export")
        min_confidence = CONFIDENCE[config.get("min_confidence", "medium")]
        retry_prompt = (
            prompt + "\nRespond briefly with valid complete JSON; use null for unreadable text."
        )

        def reusable(i):
            previous = previous_coverage.get(paths[i].name)
            answer_file = f"answers/{i:06d}.json"
            return (
                previous
                and previous.get("image_sha256")
                == hashlib.sha256(paths[i].read_bytes()).hexdigest()
                and previous.get("answer") == answer_file
                and (output / answer_file).is_file()
            )

        # vLLM answers every frame needing inference in one batched run before the loop below.
        batched, batched_raw = {}, {}
        if backend == "vllm" and not existing_only:
            from src.labeling.model import resolve_model_path
            from src.labeling.vllm_backend import run_vllm

            jobs = [
                {
                    "key": i,
                    "images": [str(paths[j]) for j in range(max(0, i - 2), i + 1)],
                    "prompt": prompt,
                    "retry_prompt": retry_prompt,
                }
                for i in frame_indices
                if not reusable(i)
            ]
            if jobs:
                model_path = resolve_model_path(config.get("model", DEFAULT_MODEL_ID))
                batched, batched_raw = run_vllm(jobs, output, model_path, config, ctx.logger)
        for i in tqdm(
            frame_indices, total=len(frame_indices), desc="Label inference", unit="frame"
        ):
            path, camera = paths[i], solution.cameras[i]
            depth = load_depth(scene, path)
            context = list(range(max(0, i - 2), i))
            ctx.logger.info("label inference frame %d/%d: %s", i + 1, len(paths), path.name)
            answer_file = f"answers/{i:06d}.json"
            if reusable(i):
                answer = json.loads((output / answer_file).read_text())
                ctx.logger.info("reusing previously recorded answer for %s", path.name)
            else:
                if existing_only:
                    raise ValueError(f"Existing answer missing or image hash mismatch: {path.name}")
                if i in batched:
                    answer = batched[i]
                    if answer is None:
                        # Still invalid after the single-image retry: keep the text, label nothing.
                        (output / f"answers/{i:06d}.invalid.txt").write_text(batched_raw[i])
                        ctx.logger.warning(
                            "Invalid JSON for %s after retry; no detections", path.name
                        )
                        answer = {"zone": "unknown", "sign_text": None, "detections": []}
                    answer["raw"] = batched_raw[i]
                else:
                    answer = _ask_with_retry(
                        model,
                        [paths[j] for j in context] + [path],
                        prompt,
                        retry_prompt,
                        int(config.get("max_new_tokens", 1536)),
                        output / f"answers/{i:06d}.invalid.txt",
                        ctx.logger,
                    )
                (output / answer_file).write_text(
                    json.dumps(answer, indent=2, allow_nan=False) + "\n"
                )
            if "detections" not in answer and isinstance(answer.get("detection"), list):
                answer["detections"] = answer.pop("detection")  # common model misspelling
            if not isinstance(answer.get("detections"), list) or not isinstance(
                answer.get("zone"), str
            ):
                ctx.logger.warning("Malformed label answer for %s; no detections", path.name)
                answer = dict(answer, zone=str(answer.get("zone") or "unknown"), detections=[])
            answers[i] = answer
            row = {
                "frame": path.name,
                "answer": answer_file,
                "detections": len(answer["detections"]),
                "key_features": 0,
                "localized": 0,
                "unlocalized": [],
                "room": None,
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            coverage.append(row)
            for number, detection in enumerate(answer["detections"]):
                if not isinstance(detection, dict):
                    raise ValueError(f"Non-object detection in {answer_file}")
                category, text = checked_feature(detection.get("category"), detection.get("text"))
                confidence = CONFIDENCE.get(detection.get("confidence"), 0.3)
                if category is None or confidence < min_confidence:
                    continue  # not a key navigation feature (or too unsure): never shown
                row["key_features"] += 1
                box = valid_box(detection.get("bbox"))
                if box is None:
                    row["unlocalized"].append({"detection": number, "reason": "invalid bbox"})
                    continue
                h, w = depth.shape
                pixel_box = box * np.array([w, h, w, h]) / 1000
                k = np.asarray(camera.resized(w, h).intrinsics, float)
                localized = project_box_to_world(
                    pixel_box,
                    depth,
                    dict(fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2]),
                    np.linalg.inv(camera.world_to_camera),
                )
                if localized is None:
                    row["unlocalized"].append(
                        {"detection": number, "reason": "insufficient valid depth"}
                    )
                    continue  # retained in raw evidence and coverage, never fabricated
                position = localized["position"]
                floor = transform(position, frame["floor_from_world"]).tolist()
                bounds = np.asarray(localized["bounds_world"])
                size = (
                    np.abs(np.asarray(frame["floor_from_world"])[:3, :3]) @ (bounds[1] - bounds[0])
                ).tolist()
                thumb = f"pois_thumbs/{i:06d}-{number:03d}.jpg"
                with Image.open(path) as image:
                    crop_box = box * np.array([image.width, image.height] * 2) / 1000
                    crop = image.convert("RGB").crop(tuple(crop_box))
                    crop.thumbnail((384, 384))
                    crop.save(output / thumb)
                evidence = {
                    "frame": path.name,
                    "answer": answer_file,
                    "bbox_0_1000": box.tolist(),
                    "thumbnail": thumb,
                    "position_world": position,
                    "visible_evidence": detection.get("evidence"),
                    **localized,
                }
                predictions.append(
                    {
                        "label": str(text or category),
                        "category": category,
                        "text": text,
                        "kind": "object",
                        "position": position,
                        "centre_m": floor,
                        "confidence": confidence,
                        "aliases": [category] if text else [],
                        "hints": [],
                        "room": None,
                        "box": {"centre_m": floor, "size_m": size, "yaw_rad": 0.0},
                        "standing_point": {"xy_m": floor_centers[i, :2].tolist()},
                        "view": {"position_m": floor_centers[i].tolist(), "look_at_m": floor},
                        "thumbnail": thumb,
                        "route_from_start": None,
                        "evidence": [evidence],
                    }
                )
                row["localized"] += 1
    finally:
        if model is not None:
            model.close()
        (output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    rooms, assignments = image_zones(answers, floor_centers)
    by_name = {path.name: i for i, path in enumerate(paths)}
    for row in coverage:
        row["room"] = assignments.get(by_name[row["frame"]])
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    for prediction in predictions:
        prediction["room"] = assignments.get(by_name[prediction["evidence"][0]["frame"]])
    predictions = deduplicate(predictions, float(config.get("dedup_radius_m", 2.5)))
    # A key feature seen in one frame only is usually a misread or a passing glimpse.
    min_sightings = int(config.get("min_sightings", 2))
    predictions = [p for p in predictions if len(p["evidence"]) >= min_sightings]
    for index, item in enumerate(predictions):
        item["id"] = f"poi-{index + 1:05d}"
    stamps = {}
    manifest = scene / "ingest" / "frames.json"
    if manifest.exists():
        stamps = {r["name"]: r["timestamp_s"] for r in json.loads(manifest.read_text())["frames"]}
    for room in rooms:
        own = [i for i in answers if assignments.get(i) == room["id"]]
        room.update(vote([answers[i]["zone"] for i in own]))
        room["photo_evidence"] = {
            "frames": [paths[i].name for i in own],
            "zones": [answers[i]["zone"] for i in own],
        }
        room["aliases"] = sorted(
            {str(answers[i]["sign_text"]) for i in own if answers[i].get("sign_text")}
        )
        room["pois"] = [p["id"] for p in predictions if p["room"] == room["id"]]
        for i in np.array_split(own, min(12, len(own))) if own else []:
            index = int(i[len(i) // 2])
            thumb = f"room_thumbs/{index:06d}.jpg"
            with Image.open(paths[index]) as image:
                image = image.convert("RGB")
                image.thumbnail((448, 448))
                image.save(output / thumb)
            room["room_images"].append(
                {
                    "frame": paths[index].name,
                    "t_s": float(stamps.get(paths[index].name, index / 2)),
                    "centre_m": floor_centers[index, :2].tolist(),
                    "thumbnail": thumb,
                }
            )
    counts = Counter(r["label"] for r in rooms)
    seen = Counter()
    for room in rooms:
        base = room["label"]
        if counts[base] > 1:
            seen[base] += 1
            room["aliases"].append(base)
            room["label"] = f"{base} {seen[base]}"
    (output / "rooms.json").write_text(json.dumps({"rooms": rooms}, indent=2) + "\n")
    (output / "predictions.json").write_text(
        json.dumps({"predictions": predictions}, indent=2) + "\n"
    )
    return predictions
