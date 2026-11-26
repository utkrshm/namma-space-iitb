"""Room names from photos: a small vision-language model labels frames inside each room one by
one, and a vote in code names the room.

Runs inside the ``pois`` stage (`spacegen.pois.build_run`), after the splat is trained, while the
splat is converted to a mesh; it needs the camera solve, the navigation grid and the rooms of
`spacegen.pois_rooms`, never the splat. GPU: about 4 GB with the default 4-bit model.

Inputs
    ``solution``  `spacegen.sfm.Solution`: cameras in capture order, their images, the SfM points
                  (world) and, per point, the cameras that see it.
    ``grid``      `spacegen.navmap.NavGrid` (floor frame: x, y metres on the floor, z up).
    ``room_map``  `spacegen.pois_rooms.RoomMap` after `finish_rooms`; room k is ``rooms[k - 1]``.

Output, set in place on each room dict (`name_rooms_from_photos`)
    ``label``             e.g. "bedroom", "living room + dining room" (open plan), numbered when
                          two rooms share a name ("bedroom 1", "bedroom 2", reading order).
    ``category``          the winning zone (one of `ZONES`).
    ``confidence``        0.9 / 0.6 / 0.3 for ``confidence_level`` high / medium / low.
    ``aliases``           the other zones of an open-plan label, the object-rule name of
                          `pois_rooms.name_rooms` and a door sign when one was read.
    ``sign``              text of a door sign or nameplate, or None.
    ``names_from``        "photos", or "objects" when the room has no frames.
    ``photo_evidence``    {``frames``: [frame names], ``zones``: [zone per frame], ``counts``}.

Method
1. Frame → room: every SfM point a frame sees is dropped onto the floor plan; the frame belongs to
   the room most of its points land in (within 1 m of a room cell), that is, what it looks at, not
   where it stands. A 9-frame majority filter in capture order, then runs shorter than 6 frames take
   their neighbours' room.
2. Per room, ``frames`` frames spread over its frames in capture order (the frame whose points fall
   most in the room, from each stretch), at 448 pixels on the long side.
3. The model answers per image: up to 8 decisive objects and one zone from `ZONE_RULES`.
4. `vote` names the room (rule in its docstring).
5. The two frames before the room's first frame and the two after its last (doorways) are asked
   for a door sign. A sign is kept as ``sign`` and an alias, never as the label.

Chosen on 26-11-26 against LFM3-VL-2B, Qwen3.5-4B bf16 and Gemma 4 E4B on new_home and Coorg (see
``docs/PLANS.md``): Qwen3.5-4B in 4-bit NF4 names as well as bf16 at a third of the memory.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

ZONES = [
    "bathroom", "kitchen", "bedroom", "dining room", "living room", "study or office",
    "dressing room", "balcony", "entrance or foyer", "storage or utility",
    "hallway or corridor", "unknown",
]  # fmt: skip
PASSAGES = {"hallway or corridor"}
# Private rooms are closed off, so their fixture (a bed, a toilet) names the room even when other
# frames show a desk or a TV. Kitchens are often open to the dining or living area, so a kitchen
# counts like any other zone and shows up as part of an open-plan label instead.
ENCLOSED = {"bedroom", "bathroom"}
CONFIDENCE = {"high": 0.9, "medium": 0.6, "low": 0.3}

ZONE_RULES = """This photo was taken inside a home during a video walk.

List up to 8 decisive objects you can actually see in THIS photo (each once, no guesses), and the
zone it shows, using these definitions (first matching rule wins):
  bathroom:            toilet, shower, bathtub, or washbasin in a small tiled room
  kitchen:             cooking hob/stove, chimney/range hood, kitchen sink in a counter, or a row of
                       kitchen cabinets with a fridge or microwave
  bedroom:             a bed or mattress (any size), even if a wardrobe, desk or TV is also there
  dining room:         a dining table with chairs around it, and no sofa in the same image
  living room:         a sofa, sectional, armchairs around a coffee table, or a TV unit facing \
seating
  study or office:     a desk with a computer, monitor or bookshelves, and no bed
  dressing room:       wardrobes or a dresser as the main furniture, and no bed visible anywhere
  balcony:             outdoors: railing, open sky, outdoor plants, outdoor floor
  entrance or foyer:   the main entrance door, a shoe rack, or a small space just inside the \
front door
  storage or utility:  washing machine, water heater, shelves of supplies, cleaning tools
  hallway or corridor: a narrow passage of walls, doors and floor with no furniture group
  unknown:             only blank walls, floor, ceiling, doors or close-ups with no decisive object

Answer with JSON only: {"objects": ["..."], "zone": "one zone name from the list above"}"""

SIGN_QUESTION = """These photos were taken at the doorways of one room of a home, just before the \
camera
entered it and just after it left. Is there a sign, nameplate, room number or written label on or
next to a door? Copy the text exactly as written. Do not describe the room or guess a name.
NOT signs: clock faces and their digits, posters, paintings, magazines, book covers, product
logos, appliance labels, switches. If you are not sure, answer null.
Answer with JSON only: {"sign_text": "the exact text" or null, "image": the image number or null}"""


def vote(zones: list[str]) -> dict:
    """Room category from per-image zones ("unknown" and unlisted answers are ignored).

    1. A bedroom or bathroom seen in at least 2 images and 20% of them is the room: one misread
       image cannot flip a room, but a bedroom filmed partly from its corridor stays a bedroom.
    2. A corridor only when most images show one: frames taken while walking in and out of a room
       look like corridors.
    3. Otherwise the most common room zone. Other room zones in at least 2 images and 25% of them
       make it an open-plan space (``label`` "dining room + kitchen").

    Shares are of ALL images, "unknown" included, so images the model could not read lower the
    confidence: high when the winner has >= 60% of them, medium >= 35%, low below or on a tie.
    """
    known = [z for z in zones if z in ZONES and z != "unknown"]
    if not known:
        return {
            "category": "unknown", "label": "unknown", "open_plan": [], "secondary": None,
            "confidence_level": "low", "counts": {},
        }  # fmt: skip

    total = len(zones)
    counts = {z: known.count(z) for z in set(known)}
    ranked = sorted(counts, key=lambda z: (-counts[z], z))
    rooms = [z for z in ranked if z not in PASSAGES]
    corridor = sum(counts[z] for z in counts if z in PASSAGES)

    enclosed = [z for z in rooms if z in ENCLOSED and counts[z] >= max(2, 0.2 * total)]
    if enclosed:
        category = enclosed[0]
    elif corridor > len(known) / 2 or not rooms:
        category = next(z for z in ranked if z in PASSAGES)
    else:
        category = rooms[0]

    also = [z for z in ranked if z != category and counts[z] >= max(2, 0.25 * total)]
    plain = category not in PASSAGES | ENCLOSED
    open_plan = [z for z in also if z not in PASSAGES | ENCLOSED] if plain else []

    share = counts[category] / total
    tied = category not in enclosed and any(
        counts[z] == counts[category] for z in rooms if z != category
    )
    if category in enclosed:
        level = "high" if counts[category] >= max(3, 0.3 * total) else "medium"
    else:
        level = "low" if tied else "high" if share >= 0.6 else "medium" if share >= 0.35 else "low"
    return {
        "category": category,
        "label": " + ".join([category, *open_plan]),
        "open_plan": open_plan,
        "secondary": next((z for z in ranked if z != category), None),
        "confidence_level": level,
        "counts": counts,
    }


def frame_rooms(solution, grid, room_map, reach_m: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Room number per frame (0 = none) before smoothing, and the share of the frame's points in
    that room (its purity). A point votes for the room within ``reach_m`` of it."""
    floor = grid.to_floor(np.asarray(solution.points, np.float64))
    point_room = np.array(
        [room_map.nearest_room_index(grid, xy, reach_m) for xy in floor[:, :2]], np.int64
    )
    votes = np.zeros((len(solution.cameras), len(room_map.rooms) + 1), np.int64)
    for room, views in zip(point_room, solution.point_views, strict=True):
        if len(views):
            np.add.at(votes, (np.asarray(views, np.int64), room), 1)

    inside = votes[:, 1:]
    labels = inside.argmax(1) + 1
    labels[inside.sum(1) == 0] = 0
    purity = inside.max(1) / np.maximum(inside.sum(1), 1)
    return labels, purity


def smooth(labels: np.ndarray, window: int = 9, min_run: int = 6) -> np.ndarray:
    """Majority filter over ``window`` frames in capture order (rooms only, 0 ignored), then each
    run shorter than ``min_run`` frames takes the room of the run before it (the one after it at
    the start)."""
    out = labels.copy()
    half = window // 2
    for i in range(len(labels)):
        part = labels[max(0, i - half) : i + half + 1]
        part = part[part > 0]
        if len(part):
            out[i] = np.bincount(part).argmax()

    changed = True
    while changed:
        changed = False
        starts = np.flatnonzero(np.r_[True, out[1:] != out[:-1]])
        ends = np.r_[starts[1:], len(out)]
        if len(starts) == 1:
            break
        for s, e in zip(starts, ends, strict=True):
            if e - s < min_run:
                out[s:e] = out[s - 1] if s > 0 else out[e]
                changed = True
                break
    return out


def pick_frames(indices: np.ndarray, purity: np.ndarray, count: int) -> list[int]:
    """``count`` frames spread over ``indices`` (capture order), the purest of each stretch."""
    chunks = np.array_split(np.asarray(indices), min(count, len(indices)))
    return [int(c[np.argmax(purity[c])]) for c in chunks if len(c)]


class PhotoNamer:
    """A vision-language model from Hugging Face that answers one JSON object per question.

    Qwen3.5 thinks before answering by default; thinking is turned off so it answers directly.
    ``four_bit`` loads NF4 weights (bitsandbytes, extra ``rooms``) with bfloat16 compute.
    """

    def __init__(
        self, model_id: str, four_bit: bool = True, device: str = "cuda:0", long_side: int = 448
    ):
        import torch
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.long_side = long_side
        self.processor = AutoProcessor.from_pretrained(model_id)
        thinks = AutoConfig.from_pretrained(model_id).model_type.startswith("qwen3")
        self.template_args = {"enable_thinking": False} if thinks else {}

        if four_bit:
            from transformers import BitsAndBytesConfig

            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, quantization_config=quantization, device_map=device
            ).eval()
        else:
            self.model = (
                AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16)
                .eval()
                .to(device)
            )

    def close(self) -> None:
        """Free the GPU memory."""
        del self.model
        self.torch.cuda.empty_cache()

    def _image(self, path: Path) -> dict:
        from PIL import Image

        image = cv2.imread(str(path))
        scale = self.long_side / max(image.shape[:2])
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return {"type": "image", "image": Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))}

    def ask(self, paths: list[Path], text: str, max_new_tokens: int) -> dict:
        """The model's JSON answer to ``text`` about the images; ``parse_error`` when it gave
        none. ``raw`` holds the full reply. Greedy decoding with a repetition penalty (small
        models otherwise list the same object until the token limit)."""
        content = [self._image(p) for p in paths] + [{"type": "text", "text": text}]
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            **self.template_args,
        ).to(self.model.device)  # fmt: skip

        with self.torch.no_grad():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1
            )
        raw = self.processor.batch_decode(
            output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0].strip()

        raw = raw.split("</think>")[-1].strip()
        try:
            answer = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
        except ValueError:
            answer = {"parse_error": True}
        if not isinstance(answer, dict):
            answer = {"parse_error": True}
        answer["raw"] = raw
        return answer

    def zone(self, path: Path) -> dict:
        """{"zone": one of `ZONES`, "objects": [...]} for one photo."""
        answer = self.ask([path], ZONE_RULES, 120)
        zone = str(answer.get("zone", "unknown")).strip().lower()
        return {"zone": zone if zone in ZONES else "unknown", "objects": answer.get("objects")}

    def sign(self, paths: list[Path]) -> str | None:
        """Text of a door sign or nameplate in the photos, or None."""
        text = self.ask(paths, SIGN_QUESTION, 80).get("sign_text")
        text = str(text).strip() if text is not None else ""
        return None if text.lower() in ("", "none", "null") else text


def name_rooms_from_photos(
    solution, grid, room_map, namer: PhotoNamer, frames: int = 6, log: Callable = print
) -> dict:
    """Name ``room_map.rooms`` in place from photos (fields in the module docstring); returns
    statistics. Rooms without frames keep the names of `pois_rooms.name_rooms`."""
    labels = np.zeros(len(solution.cameras), np.int64)
    raw, purity = frame_rooms(solution, grid, room_map)
    if (raw > 0).any():
        labels = smooth(raw)
    paths = solution.image_paths

    named = 0
    for number, room in enumerate(room_map.rooms, start=1):
        own = np.flatnonzero(labels == number)
        room["names_from"] = "objects"
        room["sign"] = None
        if not len(own):
            continue

        inside = pick_frames(own, purity, frames)
        answers = [namer.zone(paths[i]) for i in inside]
        result = vote([a["zone"] for a in answers])
        first, last = int(own.min()), int(own.max())
        doorway = [i for i in (first - 12, first - 4, last + 4, last + 12) if 0 <= i < len(paths)]
        sign = namer.sign([paths[i] for i in doorway]) if doorway else None

        # The object rule's name without its number ("kitchen 2" → "kitchen"); "room N" is empty.
        object_name = (room.get("aliases") or [room.get("label")])[0]
        if object_name and object_name.startswith("room "):
            object_name = None
        if result["category"] == "unknown":
            room["photo_evidence"] = {"frames": [paths[i].name for i in inside], "zones": []}
            continue
        aliases = [*result["open_plan"], object_name, sign]
        room.update(
            {
                "label": result["label"],
                "category": result["category"],
                "confidence": CONFIDENCE[result["confidence_level"]],
                "confidence_level": result["confidence_level"],
                "aliases": sorted({a for a in aliases if a and a != result["label"]}),
                "sign": sign,
                "names_from": "photos",
                "photo_evidence": {
                    "frames": [paths[i].name for i in inside],
                    "zones": [a["zone"] for a in answers],
                    "objects": [a["objects"] for a in answers],
                    "counts": result["counts"],
                },
            }
        )
        named += 1
        log(f"room_names: {room['id']} → {result['label']} ({result['confidence_level']})")

    _number_duplicates(room_map.rooms)
    return {"rooms_named_from_photos": named, "frames_in_rooms": int((labels > 0).sum())}


def _number_duplicates(rooms: list[dict]) -> None:
    """Rooms named from photos that share a label become "bedroom 1", "bedroom 2" in reading
    order (x, then y), as `pois_rooms.name_rooms` numbers its names."""
    ordered = sorted(rooms, key=lambda r: (r["centre_m"][0], r["centre_m"][1]))
    photo = [r for r in ordered if r.get("names_from") == "photos"]
    totals: dict[str, int] = {}
    for room in photo:
        totals[room["label"]] = totals.get(room["label"], 0) + 1
    seen: dict[str, int] = {}
    for room in photo:
        base = room["label"]
        if totals[base] > 1:
            seen[base] = seen.get(base, 0) + 1
            room["label"] = f"{base} {seen[base]}"
            room["aliases"] = sorted({*room["aliases"], base})


def photo_room_namer(solution, cfg, device: str = "cuda:0", log: Callable = print):
    """The ``room_namer`` callable for `spacegen.pois.build_pois` (``cfg``: `PoiConfig`), or None
    when ``cfg.room_names`` is "objects". The model is loaded when called and freed afterwards. When
    it cannot be loaded (no CUDA, missing extra ``rooms`` or weights) the rooms keep the object
    names and the reason is logged and returned in the statistics."""
    if cfg.room_names != "photos":
        return None

    def namer(grid, room_map) -> dict:
        try:
            model = PhotoNamer(cfg.room_names_model, cfg.room_names_4bit, device)
        except Exception as error:  # any load failure falls back to the object names
            reason = f"{type(error).__name__}: {error}"
            log(f"room_names: model not loaded ({reason}); object names kept")
            return {"rooms_named_from_photos": 0, "model_error": reason}
        try:
            return name_rooms_from_photos(
                solution, grid, room_map, model, cfg.room_names_frames, log
            )
        finally:
            model.close()

    return namer
