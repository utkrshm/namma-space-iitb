"""Text search over points of interest and rooms, with a ranking a browser can repeat.

Input is the search index that ``pois.build_run`` writes into ``pois.json`` (``search``):
one *document* per POI and per room, with already normalised token lists. No network and
no model. The rules below are the whole algorithm, so the JavaScript port in
``nav_demo.html`` is mechanical.

Documents (``build_index``): ``{"id", "type": "poi" | "room", "label", "tokens": {field:
[token, ...]}, "xy": [x, y], "room": room id or None, "confidence": 0..1}``; rooms also have
``"polygon": [[x, y], ...]`` (floor-frame metres). Fields and their multipliers:
``label`` 1.0, ``alias`` 0.95, ``category`` 0.7, ``hint`` 0.5, ``room`` 0.5.

**Normalising** (`normalise`, applied to documents when the index is built and to every
query): lower case; number words one..ten become digits; ``<n> seater/seat/seats/seaters``
(with space or hyphen) becomes the one token ``<n>seater``; every other non-letter,
non-digit character separates tokens; stop words are dropped; each token is stemmed:
``ies`` → ``y``; ``ses xes ches shes`` lose ``es``; a final ``s`` is dropped unless the word
ends in ``ss`` or ``us`` or has up to 3 letters.

**Matching a query token q to a document token d**: ``1.0`` when equal; ``0.8`` when q has
at least 3 letters and is a proper prefix of d (typing); else ``0.7`` when the optimal string
alignment (Damerau-Levenshtein with adjacent swaps) distance is 1 and ``0.6`` when it is 2,
allowed only when neither token contains a digit and the shorter has 4–7 letters (distance 1)
or 8 or more (distance 1 or 2); else 0.

**Scoring a document**: for every query token, ``s_q`` = the best over document fields and
tokens of ``match × field multiplier`` (0 when none). ``coverage`` = mean of ``s_q`` over the
query tokens. The document is kept when ``coverage >= 0.5`` and some ``s_q >= 0.5``.
``score = coverage + 0.05 × confidence``. Results sort by score (descending), then ``id``.
A query without any token left (only stop words) returns nothing, and so does a query with
only unknown words: partial matches (some words unknown) are returned with the unknown words
listed in ``unmatched``.

**Place phrases**: ``<what> in|inside|at|near|by|next to <where>`` (first such word with
non-empty text on both sides). ``<where>`` is searched among rooms, then among POIs; the best
documents with ``score >= 0.5`` count. ``in``/``inside``/``at``: only POIs of the best matching
room (or, when ``<where>`` is a POI, within 1.5 m of it) are kept; ``near``/``by``/``next to``:
POIs in that room or within 2.0 m of its polygon, or within 3.0 m of the best matching POI.
When ``<where>`` matches nothing, the whole text is searched as one query (the place words
then count as unmatched). Rooms are not results of a place query.
"""

from __future__ import annotations

import math
import re

STOP = frozenset(
    "the a an of to is are where find show me go take my nearest closest for and with "
    "please can i you get locate which what there any in inside at near by next on".split()
)
FIELD_WEIGHT = {"label": 1.0, "alias": 0.95, "category": 0.7, "hint": 0.5, "room": 0.5}
NUMBER_WORDS = dict(
    zip(
        "one two three four five six seven eight nine ten".split(),
        "1 2 3 4 5 6 7 8 9 10".split(),
        strict=True,
    )
)
PLACE = re.compile(r"\b(in|inside|at|near|by|next to)\b")
NEAR_WORDS = ("near", "by", "next to")
MIN_SCORE = 0.5


def stem(token: str) -> str:
    if len(token) <= 3 or token.endswith(("ss", "us")):
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith(("ses", "xes", "ches", "shes")):
        return token[:-2]
    return token[:-1] if token.endswith("s") else token


def normalise(text: str, drop_stop: bool = True) -> list[str]:
    """Tokens of a text by the rules in the module docstring."""
    text = text.lower()
    text = re.sub(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", lambda m: NUMBER_WORDS[m[1]], text)
    text = re.sub(r"\b(\d+)\s*-?\s*(?:seater|seaters|seats|seat)\b", r"\1seater", text)
    tokens = re.findall(r"[a-z0-9]+", text)
    return [stem(t) for t in tokens if not (drop_stop and t in STOP)]


def edit_distance(a: str, b: str) -> int:
    """Optimal string alignment distance (insert, delete, replace, swap neighbours)."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len(a)][len(b)]


def token_match(q: str, d: str) -> float:
    if q == d:
        return 1.0
    if len(q) >= 3 and d.startswith(q):
        return 0.8
    if any(c.isdigit() for c in q + d):
        return 0.0
    short = min(len(q), len(d))
    if short < 4:
        return 0.0
    dist = edit_distance(q, d)
    if dist == 1:
        return 0.7
    return 0.6 if dist == 2 and short >= 8 else 0.0


def build_index(pois: list[dict], rooms: list[dict]) -> list[dict]:
    """Search documents of POIs and rooms (dicts as in ``pois.json``)."""
    rooms_by_id = {r["id"]: r for r in rooms}
    docs = []
    for p in pois:
        room = rooms_by_id.get(p.get("room"))
        docs.append(
            {
                "id": p["id"],
                "type": "poi",
                "label": p["label"],
                "tokens": {
                    "label": normalise(p["label"]),
                    "alias": sorted({t for a in p.get("aliases", []) for t in normalise(a)}),
                    "category": normalise(p.get("category", "")),
                    "hint": sorted({t for a in p.get("hints", []) for t in normalise(a)}),
                    "room": normalise(room["label"]) if room else [],
                },
                "xy": [round(float(v), 3) for v in p["centre_m"][:2]],
                "room": p.get("room"),
                "confidence": round(float(p.get("confidence", 0.5)), 3),
            }
        )
    for r in rooms:
        docs.append(
            {
                "id": r["id"],
                "type": "room",
                "label": r["label"],
                "tokens": {
                    "label": normalise(r["label"]),
                    "alias": sorted({t for a in r.get("aliases", []) for t in normalise(a)}),
                    "category": ["room"],
                    "hint": [],
                    "room": [],
                },
                "xy": [round(float(v), 3) for v in r["centre_m"][:2]],
                "room": r["id"],
                "confidence": round(float(r.get("confidence", 0.5)), 3),
                "polygon": [[round(float(x), 3), round(float(y), 3)] for x, y in r["polygon_m"]],
            }
        )
    return docs


def _score(doc: dict, query: list[str]) -> tuple[float, list[str]]:
    """``(coverage, unmatched query tokens)`` of one document."""
    total, unmatched, best_any = 0.0, [], 0.0
    for q in query:
        best = 0.0
        for field, mult in FIELD_WEIGHT.items():
            for d in doc["tokens"].get(field, []):
                best = max(best, token_match(q, d) * mult)
        total += best
        best_any = max(best_any, best)
        if best < MIN_SCORE:
            unmatched.append(q)
    coverage = total / len(query)
    return (coverage if best_any >= MIN_SCORE and coverage >= MIN_SCORE else 0.0), unmatched


def _distance_to_polygon(xy, polygon) -> float:
    """0 inside; else distance (m) to the nearest edge."""
    x, y = xy
    inside = False
    best = math.inf
    n = len(polygon)
    for i in range(n):
        (x0, y0), (x1, y1) = polygon[i], polygon[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            inside = not inside
        dx, dy = x1 - x0, y1 - y0
        t = (
            0.0
            if dx == dy == 0
            else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy)))
        )
        best = min(best, math.hypot(x - x0 - t * dx, y - y0 - t * dy))
    return 0.0 if inside else best


def _rank(docs: list[dict], query: list[str]) -> list[dict]:
    hits = []
    for doc in docs:
        coverage, unmatched = _score(doc, query)
        if coverage > 0:
            hits.append(
                {
                    "id": doc["id"],
                    "type": doc["type"],
                    "label": doc["label"],
                    "score": round(coverage + 0.05 * doc["confidence"], 4),
                    "unmatched": unmatched,
                }
            )
    hits.sort(key=lambda h: (-h["score"], h["id"]))
    return hits


def search(index: list[dict], query: str, k: int = 5) -> list[dict]:
    """Top ``k`` results ``{"id", "type", "label", "score", "unmatched"}`` of a text query.

    ``index`` comes from `build_index` (or ``pois.json["search"]["docs"]``).
    """
    by_id = {d["id"]: d for d in index}
    lowered = query.lower()
    match = PLACE.search(lowered)
    while match:
        what, where = normalise(lowered[: match.start()]), normalise(lowered[match.end() :])
        if what and where:
            return _place_search(index, by_id, what, where, match.group(1) in NEAR_WORDS, k)
        match = PLACE.search(lowered, match.end())
    tokens = normalise(query)
    return _rank(index, tokens)[:k] if tokens else []


def _place_search(index, by_id, what, where, near, k):
    pois = [d for d in index if d["type"] == "poi"]
    rooms = [d for d in index if d["type"] == "room"]
    place_room = _rank(rooms, where)
    place_poi = _rank(pois, where) if not place_room else []
    if place_room:
        room = by_id[place_room[0]["id"]]
        keep = [
            d
            for d in pois
            if d["room"] == room["id"]
            or (near and _distance_to_polygon(d["xy"], room["polygon"]) <= 2.0)
        ]
    elif place_poi:
        anchor = by_id[place_poi[0]["id"]]
        reach = 3.0 if near else 1.5
        keep = [
            d for d in pois if d["id"] != anchor["id"] and math.dist(d["xy"], anchor["xy"]) <= reach
        ]
    else:
        return _rank(index, what + where)[:k]
    return _rank(keep, what)[:k]
