"""Clean the viewer's landmarks: fix categories from the sign text, merge duplicates, drop non-places, space labels apart.

Why: the first export had 174 labels, 107 of them within 0.75 m of another (the same door or sign labelled several
times), "fire exit" labels whose text says "Fire Extinguisher", floor signs ("1F") and notices that are not places,
and 43 labels from fewer than 5 frames.

Rules (no positions or scene-specific values; every threshold is per category):
  0. second look (labeling/verify_requests.py + worker.py): the VLM describes the boxed object on clear crops; the
     description decides the category (its yes/no is not used: the 4B model often says "no" while naming the right
     thing, e.g. "exit sign" for a fire exit). Descriptions outside the requested categories (curtain, speaker,
     cardboard box, socket, hose cabinet) drop the landmark. A stage is a surface larger than any crop, so the crop
     check cannot judge it; a stage is only dropped when described as another object type (desk, counter);
  1. category from the sign text when it names one (extinguisher, shaft, toilet/gents/ladies, exit, floor numbers);
     notices ("keep the way clear", "do not use lift") and other signs are dropped; only the requested categories stay;
  2. floor signs are dropped; room signs that are numbers name the nearest door (within 2 m); other signs dropped;
  3. minimum evidence: MIN_VIEWS frames (small objects need more, large unique ones fewer);
  4. same-category duplicates merged within MERGE_M (horizontal distance, and height within 1.2 m);
  5. a fire exit, restroom or electrical shaft sign within 2 m of a door becomes that door's label (placed at the door);
  6. of two labels within 0.5 m (two readings of the same spot), the one seen in fewer frames is dropped;
  7. extinguishers must sit at reachable height (0.3-2.1 m above the local floor);
  8. each thumbnail is re-cut from a clear view: the whole box inside the frame, 1-4 m away, padded for context
     (the first export used the closest view, mostly a blurred close-up of a wall edge).

Inputs: viewer/pois_world.json (build_pois.py: views per landmark) and the scene's pois.json + nav_bundle.json
(export_scene.py, floor frame: metres, z up). The originals are kept as pois.raw.json / nav_bundle.raw.json.
Usage: python clean_pois.py <scene dir>
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

scene = Path(sys.argv[1])
world = json.loads((scene.parent / "pois_world.json").read_text())["pois"]
raw_pois, raw_nav = scene / "pois.raw.json", scene / "nav_bundle.raw.json"
if not raw_pois.exists():
    shutil.copy(scene / "pois.json", raw_pois)
    shutil.copy(scene / "nav_bundle.json", raw_nav)
pois = json.loads(raw_pois.read_text())["pois"]
nav = json.loads(raw_nav.read_text())
assert len(pois) == len(world), "pois.json and pois_world.json must come from the same build"
for p, w in zip(pois, world):
    p["views"] = w["views"]
PRIORITY = ["stage", "podium", "lift", "fire exit", "restroom", "electrical shaft", "fire extinguisher", "door"]
MIN_VIEWS = {"door": 5, "fire extinguisher": 5, "fire exit": 5}
MERGE_M = {"door": 1.0, "fire extinguisher": 1.5, "fire exit": 2.0, "restroom": 0.9, "electrical shaft": 0.9,
           "podium": 3.0, "stage": 8.0, "lift": 2.5}
DOOR_SIGNS = ("fire exit", "restroom", "electrical shaft")  # a sign of these within 2 m of a door labels that door
TEXT_RULES = [  # (pattern on the sign text, category; None = drop)
    (r"keep the way clear|do not use lift", None),
    (r"extinguisher", "fire extinguisher"),
    (r"shaft", "electrical shaft"),
    (r"toilet|washroom|restroom|gents|ladies|\bmen\b|women", "restroom"),
    (r"hose\s*reel|fire alarm|break glass|call point|evacuation|stair", None),
    (r"fire exit|^exit$|push bar", "fire exit"),
    (r"floor|^\d+\s*f$|^f$", "floor sign"),
]


def recategorise(p):
    text = (p.get("text") or "").strip().lower()
    for pattern, category in TEXT_RULES:
        if text and re.search(pattern, text):
            return category
    return p["category"]


verdicts = {}
vfile = Path("/home/utkarsh/final_capture/labeling/verify/results.jsonl")
if vfile.exists():
    for line in vfile.read_text().splitlines():
        r = json.loads(line)
        verdicts[r["key"]] = (r.get("answer") or {})
    WHAT_RULES = [(r"exit sign|emergency exit|fire exit|exit door", "fire exit"), (r"restroom|toilet|washroom|gents|ladies", "restroom"),
                  (r"elevator|\blift", "lift"), (r"shaft", "electrical shaft"), (r"hose|alarm|call point", None),
                  (r"extinguisher", "fire extinguisher"), (r"podium|lectern", "podium"), (r"stage|platform", "stage"), (r"door", "door")]
    changed = dropped = 0
    for k in sorted(verdicts):
        what = str(verdicts[k].get("what") or "").lower()
        cat = next((c for pat, c in WHAT_RULES if re.search(pat, what)), None)
        original = pois[k]["category"]
        by_text = recategorise(pois[k])
        if (cat is None and re.search(r"\bsign\b|plate|label", what) or cat == "door") and by_text in ("restroom", "electrical shaft", "fire exit"):
            cat = by_text  # a generic description ("room sign", "wooden door"): the sign's own text names what it is
        if cat is None and original == "stage":
            if re.search(r"desk|counter|table|cabinet", what):
                pois[k]["rejected"] = True
                dropped += 1
            continue
        if cat == "door" and original in ("fire exit", "restroom", "electrical shaft"):
            pois[k]["verified_category"] = True
            continue  # the door a sign marks
        if cat is None:
            pois[k]["rejected"] = True
            dropped += 1
        elif cat != original:
            pois[k]["category"], pois[k]["text"] = cat, pois[k].get("text") if cat in ("restroom", "electrical shaft", "fire exit") else None
            pois[k]["verified_category"] = True
            changed += 1
        else:
            pois[k]["verified_category"] = True
    print(f"second look: {len(verdicts)} described, {dropped} dropped, {changed} re-categorised", flush=True)

# The categories the user asked for (17 Dec), most important first; everything else is dropped.
log = {"in": len(pois)}
kept, room_numbers = [], []
for p in pois:
    if p.pop("rejected", False):
        continue
    cat = p["category"] if p.get("verified_category") else recategorise(p)
    if cat is None or cat == "floor sign":
        continue
    if cat == "room sign":
        if re.fullmatch(r"[a-z]?\d{2,4}[a-z]?", (p.get("text") or "").strip().lower()):
            room_numbers.append(p)
        continue
    if cat not in PRIORITY or p["views"] < MIN_VIEWS.get(cat, 3):
        continue
    if cat == "fire extinguisher" and not 0.3 <= p["centre_m"][2] <= 2.1:
        continue
    p["category"] = cat
    kept.append(p)
log["after_text_and_evidence"] = len(kept)


def xy(p): return np.asarray(p["centre_m"][:2])
def z(p): return p["centre_m"][2]


def merge(group):
    """One landmark from duplicates: view-weighted centre, the best-seen member's thumbnail and text."""
    w = np.array([m["views"] for m in group], float)
    best = max(group, key=lambda m: m["views"])
    out = dict(best)
    out["centre_m"] = ((np.array([m["centre_m"] for m in group]) * w[:, None]).sum(0) / w.sum()).tolist()
    out["position"] = ((np.array([m["position"] for m in group]) * w[:, None]).sum(0) / w.sum()).tolist()
    out["views"] = int(w.sum())
    out["confidence"] = max(m["confidence"] for m in group)
    out["evidence"] = sorted(sum((m["evidence"] for m in group), []), key=lambda e: e.get("depth_median", 9))[:12]
    out["thumb_evidence"] = best.get("thumb_evidence", best["evidence"])  # the member that decided the label
    out["aliases"] = sorted({a for m in group for a in m.get("aliases", [])})
    return out


# 4. same-category duplicates (union-find)
merged = []
for cat in PRIORITY:
    group = [p for p in kept if p["category"] == cat]
    parent = list(range(len(group)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(group)):
        for j in range(i + 1, len(group)):
            if np.linalg.norm(xy(group[i]) - xy(group[j])) < MERGE_M[cat] and abs(z(group[i]) - z(group[j])) < 1.2:
                parent[find(i)] = find(j)
    clusters = {}
    for i in range(len(group)):
        clusters.setdefault(find(i), []).append(group[i])
    merged += [merge(c) for c in clusters.values()]
log["after_duplicates"] = len(merged)

# 5. door signs (fire exit, restroom, electrical shaft) + nearby door -> one label at the door
doors = [p for p in merged if p["category"] == "door"]
used_doors = set()
for p in sorted(merged, key=lambda q: -q["views"]):
    if p["category"] not in DOOR_SIGNS:
        continue
    near = [(np.linalg.norm(xy(d) - xy(p)), k) for k, d in enumerate(doors) if k not in used_doors and abs(z(d) - z(p)) < 2.0]
    if near and min(near)[0] < 2.0:
        k = min(near)[1]
        used_doors.add(k)
        p["centre_m"], p["position"] = doors[k]["centre_m"], doors[k]["position"]
        extra = {"fire exit": {"exit door", "emergency exit"}, "restroom": {"toilet", "washroom"}, "electrical shaft": {"shaft"}}[p["category"]]
        p["aliases"] = sorted(set(p.get("aliases", [])) | extra)
absorbed = {id(doors[k]) for k in used_doors}
merged = [p for p in merged if id(p) not in absorbed]
log["signs_on_doors"] = len(used_doors)

# room numbers name their door
for r in room_numbers:
    near = sorted((np.linalg.norm(xy(d) - xy(r)), id(d), d) for d in merged if d["category"] == "door" and abs(z(d) - z(r)) < 2.0)
    if near and near[0][0] < 2.0:
        d = near[0][2]
        d["label"] = f"door {r['text'].strip()}"
        d["aliases"] = sorted(set(d.get("aliases", [])) | {f"room {r['text'].strip()}"})

# 6. spacing: fold labels within 1 m of a higher-priority (then better-seen) label into it
merged.sort(key=lambda p: (-p["views"], PRIORITY.index(p["category"])))  # evidence first: a weakly seen label must not hide a well-seen one
final = []
for p in merged:
    host = next((q for q in final if np.linalg.norm(np.asarray(q["centre_m"]) - np.asarray(p["centre_m"])) < 0.5
                 and {q["category"], p["category"]} != {"door", "fire extinguisher"}), None)  # extinguishers hang beside door frames
    if host is None:
        final.append(p)  # a folded neighbour adds no alias: "fire exit" on the lift made a search for exits find the lift
log["final"] = len(final)

# ids, labels, standing points, search docs
cams = np.asarray(nav["camera_path_xy_m"])
words = lambda t: [w for w in re.split(r"[^a-z0-9]+", (t or "").lower()) if w]
docs = []
for n, p in enumerate(final, 1):
    p["id"] = f"poi-{n:05d}"
    text = (p.get("text") or "").strip()
    if p["label"].startswith("door "):
        pass
    elif p["category"] == "restroom" and re.search(r"gents|ladies|\bmen\b|women", text.lower()):
        p["label"] = f"restroom ({text.title()})"
    elif p["category"] == "electrical shaft" and text:
        p["label"] = text.lower().replace("l.v.", "L.V.")
        p["aliases"] = sorted(set(p.get("aliases", [])) | {"electrical shaft"})
    else:
        p["label"] = p["category"]
    c = np.asarray(p["centre_m"])
    stand = cams[np.argmin(np.linalg.norm(cams - c[:2], axis=1))]
    p["box"] = {**p["box"], "centre_m": c.tolist()}
    p["standing_point"] = {"xy_m": stand.tolist()}
    p["view"] = {"position_m": [*stand.tolist(), p["view"]["position_m"][2]], "look_at_m": c.tolist()}
    p.pop("views", None)
    docs.append({"id": p["id"], "type": "poi", "label": p["label"],
                 "tokens": {"label": words(p["label"]), "alias": sorted({w for a in p["aliases"] for w in words(a)}), "category": words(p["category"]),
                            "hint": words(p.get("text")), "room": []},
                 "xy": c[:2].tolist(), "room": None, "confidence": p["confidence"]})
# thumbnails from a clear view
import cv2  # noqa: E402

frames_dir = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture/frames/images")


def clarity(e):
    x1, y1, x2, y2 = e["bbox_0_1000"]
    inside = x1 > 15 and y1 > 15 and x2 < 985 and y2 < 985
    area = (x2 - x1) * (y2 - y1) / 1e6
    d = e.get("depth_median", 9)
    return (inside, 0.01 <= area <= 0.35, 1.0 <= d <= 4.0, -abs(d - 2.0))


for p in final:
    e = max(p.pop("thumb_evidence", p["evidence"]), key=clarity)
    img = cv2.imread(str(frames_dir / e["frame"]))
    if img is None:
        continue
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (np.array(e["bbox_0_1000"]) / 1000 * [w, h, w, h]).astype(int)
    pad = int(0.45 * max(x2 - x1, y2 - y1)) + 30
    crop = img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    s = 320 / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=min(1, s), fy=min(1, s), interpolation=cv2.INTER_AREA)
    p["thumbnail"] = f"pois_thumbs/clean_{p['id'][-5:]}.jpg"
    cv2.imwrite(str(scene / p["thumbnail"]), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])

(scene / "pois.json").write_text(json.dumps({**json.loads(raw_pois.read_text()), "pois": final}))
nav["pois"] = final
nav["search"] = {**nav.get("search", {}), "docs": docs}
(scene / "nav_bundle.json").write_text(json.dumps(nav))
from collections import Counter  # noqa: E402

print(json.dumps(log), dict(Counter(p["category"] for p in final)), flush=True)
