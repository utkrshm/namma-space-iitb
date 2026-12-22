"""Contextual room voting and depth-localized, deduplicated object detections."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.bundle.geometry import (
    estimate_frame,
    navigation,
    read_mesh,
    room_records,
    save_geometry,
    transform,
)
from src.labeling.model import DEFAULT_MODEL_ID, PhotoNamer

PROMPT = """The images are nearby capture frames of the same physical space, in capture order.
Use the earlier images as context; report detections and the visible zone for the LAST image only.
Name its functional room/zone in plain words appropriate to the actual building (public,
commercial, industrial, outdoor or residential). Use unknown when not identifiable. Do not
limit names to household room types. Read signs exactly, without guessing missing text.
List every visible useful navigation landmark, facility, sign, entrance, furniture group or
distinctive object separately. Give a tight full-image bbox [left,top,right,bottom] in 0..1000,
category, exact sign text or null, confidence high/medium/low and brief visible evidence.
Return JSON only: {"zone":"functional name", "sign_text":null,
"objects":["decisive visible objects"], "detections":[{"category":"...",
"bbox":[0,0,100,100],"text":null,"confidence":"high","evidence":"..."}]}.
An image with no visible landmarks has an empty detections list.
"""

MAX_LABEL_TRIANGLES = 2_000_000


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


def frame_room(camera, depth, frame, grid):
    """Assign by what a camera sees, not just where it stands (sparse depth votes)."""
    h, w = depth.shape
    yy, xx = np.mgrid[0 : h : max(1, h // 32), 0 : w : max(1, w // 32)]
    z = depth[yy, xx].ravel()
    k = np.asarray(camera.resized(w, h).intrinsics, float)
    xyz = np.column_stack(
        [(xx.ravel() - k[0, 2]) * z / k[0, 0], (yy.ravel() - k[1, 2]) * z / k[1, 1], z]
    )
    floor = transform(
        transform(xyz[z > 0], np.linalg.inv(camera.world_to_camera)), frame["floor_from_world"]
    )
    ij = ((floor[:, :2] - grid["origin"]) / grid["cell"]).astype(int)
    ny, nx = grid["rooms"].shape
    ij = ij[(ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)]
    votes = grid["rooms"][ij[:, 1], ij[:, 0]]
    votes = votes[votes > 0]
    if len(votes):
        return int(np.bincount(votes).argmax())
    center = transform(np.linalg.inv(camera.world_to_camera)[:3, 3], frame["floor_from_world"])
    ij = np.clip(((center[:2] - grid["origin"]) / grid["cell"]).astype(int), 0, [nx - 1, ny - 1])
    return int(grid["rooms"][ij[1], ij[0]])


def deduplicate(predictions, radius=0.45):
    """Merge nearby same-category/sign detections, retaining every source observation."""
    merged = []
    for item in predictions:
        other = next(
            (
                p
                for p in merged
                if p["category"] == item["category"]
                and p.get("text") == item.get("text")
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


def predict_frames(ctx, config):
    from src.labeling import project_box_to_world

    scene, output = Path(ctx.output_root), ctx.stage_dir("labeling")
    solution = ctx.load_solution()
    if not solution.cameras:
        raise ValueError("Label inference requires registered cameras")
    mesh_path = scene / "geometry" / "mesh.ply"
    ctx.logger.info("loading labeling geometry: %s", mesh_path)
    vertices, faces, _ = read_mesh(mesh_path)
    ctx.logger.info(
        "loaded labeling mesh: %s vertices, %s triangles", f"{len(vertices):,}", f"{len(faces):,}"
    )
    if len(faces) > MAX_LABEL_TRIANGLES:
        raise ValueError(
            f"Labeling mesh has {len(faces):,} triangles; navigation rasterization is limited to "
            f"{MAX_LABEL_TRIANGLES:,}. Increase geometry.voxel_size and rerun geometry and "
            "downstream stages so the mesh is regenerated at a manageable resolution."
        )
    frame = estimate_frame(solution.cameras, vertices)
    centers = np.array([np.linalg.inv(c.world_to_camera)[:3, 3] for c in solution.cameras])
    floor_centers = transform(centers, frame["floor_from_world"])
    ctx.logger.info("rasterizing floor and navigation geometry")
    grid = navigation(
        transform(vertices, frame["floor_from_world"]),
        faces,
        floor_centers,
        float(ctx.config.get("bundle", {}).get("nav_cell", 0.1)),
        floor_mode=str(ctx.config.get("bundle", {}).get("floor_mode", "auto")),
    )
    save_geometry(output, frame, grid)
    rooms = room_records(grid)
    paths = list(map(Path, solution.image_paths))
    assignments = [
        frame_room(c, load_depth(scene, path), frame, grid)
        for c, path in tqdm(
            zip(solution.cameras, paths, strict=True),
            total=len(paths),
            desc="Assigning camera rooms",
            unit="frame",
        )
    ]
    # Temporal majority suppresses single-frame doorway flips while preserving public-space names.
    assignments = [
        Counter(assignments[max(0, i - 4) : i + 5]).most_common(1)[0][0]
        for i in range(len(assignments))
    ]
    (output / "answers").mkdir(exist_ok=True)
    (output / "pois_thumbs").mkdir(exist_ok=True)
    (output / "room_thumbs").mkdir(exist_ok=True)
    prompt = build_prompt(config.get("special_instructions", ""))
    ctx.logger.info("loading label model %s", config.get("model", DEFAULT_MODEL_ID))
    model = PhotoNamer(
        config.get("model", DEFAULT_MODEL_ID),
        config.get("four_bit", True),
        ctx.config.get("runtime", {}).get("device", "cuda:0"),
        int(config.get("long_side", 1024)),
    )
    predictions, answers, coverage = [], {}, []
    try:
        stride = max(1, int(config.get("frame_stride", 1)))
        frame_indices = range(0, len(paths), stride)
        for i in tqdm(
            frame_indices, total=len(frame_indices), desc="Label inference", unit="frame"
        ):
            path, camera = paths[i], solution.cameras[i]
            depth = load_depth(scene, path)
            context = [j for j in range(max(0, i - 2), i) if assignments[j] == assignments[i]]
            ctx.logger.info("label inference frame %d/%d: %s", i + 1, len(paths), path.name)
            answer = model.ask(
                [paths[j] for j in context] + [path],
                prompt,
                int(config.get("max_new_tokens", 1536)),
            )
            answer_file = f"answers/{i:06d}.json"
            (output / answer_file).write_text(json.dumps(answer, indent=2, allow_nan=False) + "\n")
            if not isinstance(answer.get("detections"), list) or not isinstance(
                answer.get("zone"), str
            ):
                raise ValueError(f"Malformed label model answer for {path.name}: {answer_file}")
            answers[i] = answer
            row = {
                "frame": path.name,
                "answer": answer_file,
                "detections": len(answer["detections"]),
                "localized": 0,
                "unlocalized": [],
                "room": f"room-{assignments[i]}",
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            coverage.append(row)
            for number, detection in enumerate(answer["detections"]):
                if not isinstance(detection, dict):
                    raise ValueError(f"Non-object detection in {answer_file}")
                box = valid_box(detection.get("bbox"))
                if box is None or not detection.get("category"):
                    raise ValueError(f"Invalid detection box/category in {answer_file}")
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
                category = normalized_name(detection["category"])
                text = detection.get("text") or None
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
                        "confidence": {"high": 0.9, "medium": 0.6, "low": 0.3}.get(
                            detection.get("confidence"), 0.3
                        ),
                        "aliases": [category] if text else [],
                        "hints": [],
                        "room": f"room-{assignments[i]}" if assignments[i] else None,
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
        model.close()
        (output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    predictions = deduplicate(predictions, float(config.get("dedup_radius_m", 0.45)))
    stamps = {}
    manifest = scene / "ingest" / "frames.json"
    if manifest.exists():
        stamps = {r["name"]: r["timestamp_s"] for r in json.loads(manifest.read_text())["frames"]}
    for room in rooms:
        own = [i for i in answers if f"room-{assignments[i]}" == room["id"]]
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
