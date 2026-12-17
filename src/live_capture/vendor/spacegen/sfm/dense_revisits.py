"""Refine cross-clip retrieval using sorted frame positions and block-0 DB indices."""

import sqlite3
from contextlib import closing
from functools import lru_cache
from itertools import combinations, product

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .features import load_features


def anchors(names, descriptors, coarse, report, places=5):
    """Prioritize bilateral localization, but reserve slots for missing-map queries."""
    ranks = {}
    for r in report["pairs"]:
        p = coarse[r["index"]]
        if any(p[k] != r[k] for k in ("a", "b", "image_a", "image_b")):
            raise ValueError("stale landmark report")
        ranks[r["index"]] = max(
            (
                m["independent"] and m["bilateral"],
                min(m[k]["inliers"] for k in ("a_in_b", "b_in_a")),
            )
            for m in r["attempts"]
        )

    for a, b in combinations(range(len(names)), 2):
        rows = [i for i, p in enumerate(coarse) if (p["a"], p["b"]) == (a, b)]
        top = sorted(
            rows, key=lambda i: (ranks.get(i, (False, 0)), coarse[i]["inliers"]), reverse=True
        )
        strongest = sorted(rows, key=lambda i: len(coarse[i]["matches"]), reverse=True)
        for i in dict.fromkeys(top[:places] + strongest[:2]):
            p = coarse[i]
            yield a, b, names[a].index(p["image_a"]), names[b].index(p["image_b"]), f"coarse:{i}"

        # Search both directions, even when global top-k omitted this clip pair.
        for x, y in ((a, b), (b, a)):
            nx, ny = max(1, len(names[x]) // 5), max(1, len(names[y]) // 5)
            scores = descriptors[x][-nx:] @ descriptors[y][:ny].T
            for _ in range(2):
                u, v = map(int, np.unravel_index(scores.argmax(), scores.shape))
                if not np.isfinite(scores[u, v]):
                    break
                i, j = len(names[x]) - nx + u, v
                yield a, b, *((i, j) if x == a else (j, i)), f"end{x}-start{y}"
                scores[max(0, u - 15) : u + 16, max(0, v - 15) : v + 16] = -np.inf


def unresolved(pairs, report, summary):
    """Best independent bilateral pair per clip pair without a sustained chain."""
    best = {}
    for row in report["pairs"]:
        a, b = row["a"], row["b"]
        if summary[f"{a + 1}-{b + 1}"]["chains"]:
            continue
        for m in row["attempts"]:
            if m["independent"] and m["bilateral"]:
                score = min(m[k]["inliers"] for k in ("a_in_b", "b_in_a"))
                best[a, b] = max(best.get((a, b), (0, 0)), (score, row["index"]))
    for (a, b), (_, i) in best.items():
        p = pairs[i]
        yield a, b, p["sample_index_a"], p["sample_index_b"], f"dense:{i}"


def neighborhoods(seeds, names, offsets):
    pairs = {}
    for k, (a, b, i, j, _) in enumerate(seeds):
        for x, y in product(offsets, repeat=2):
            if 0 <= i + x < len(names[a]) and 0 <= j + y < len(names[b]):
                pairs.setdefault((a, b, i + x, j + y), []).append(k)
    return pairs


def remap(xy, db):
    """Integer pixel centres to COLMAP pixel centres. Keep nearest per DB row."""
    distances, indices = cKDTree(db).query(xy + 0.5, distance_upper_bound=1.5)
    mapping = np.full(len(xy), -1)
    seen = set()
    for i in distances.argsort():
        if not np.isfinite(distances[i]):
            break
        if indices[i] not in seen:
            mapping[i] = indices[i]
            seen.add(indices[i])
    return mapping


def geometry(matches, xy_a, xy_b, size):
    """Apply retrieval gates after remapping; store only F inliers."""
    rec = dict(
        accepted=False,
        matches=[],
        inliers=0,
        essential_inliers=0,
        spatial_support=0.0,
        planar_fraction=1.0,
    )
    matches = matches[(matches >= 0).all(axis=1)]
    if len(matches) < 8:
        return rec
    x, y = xy_a[matches[:, 0]], xy_b[matches[:, 1]]
    try:
        _, mask = cv2.findFundamentalMat(x, y, cv2.USAC_MAGSAC, 2.0, 0.999)
    except cv2.error as exc:
        return {**rec, "geometry_error": str(exc)}
    if mask is None or mask.sum() < 8:
        return rec
    keep = mask.ravel().astype(bool)
    x, y = x[keep], y[keep]
    spread = float(min(np.ptp(z, axis=0).prod() for z in (x, y)) / np.prod(size))
    f = 0.8 * max(size)
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]], float)
    try:
        _, e = cv2.findEssentialMat(x, y, K, cv2.USAC_MAGSAC, 0.999, 2.0)
        _, h = cv2.findHomography(x, y, cv2.USAC_MAGSAC, 4.0)
    except cv2.error as exc:
        return {**rec, "geometry_error": str(exc)}
    epi = int(e.sum()) if e is not None else 0
    planar = float(h.mean()) if h is not None else 1.0
    return dict(
        matches=matches[keep].tolist(),
        inliers=len(x),
        essential_inliers=epi,
        spatial_support=spread,
        planar_fraction=planar,
        accepted=epi >= 20 and len(x) >= 20 and spread >= 0.08 and planar < 0.85,
    )


def match_grid(parts, names, descriptors, grid):
    """Use existing per-frame ALIKED caches, never write to source DBs."""
    import torch
    from lightglue import LightGlue

    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 5_000_000_000 / torch.cuda.get_device_properties(0).total_memory)
    )
    matcher = LightGlue(features="aliked").eval().cuda()

    @lru_cache(maxsize=32)
    def feature(clip, index):
        sfm = parts[clip] / "sfm"
        name = names[clip][index]
        data = load_features(sfm / "features", [name])[0]
        db = sfm / "block_0/database/database.db"
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            cols, blob = conn.execute(
                "SELECT cols,data FROM keypoints JOIN images USING(image_id) WHERE name=?", (name,)
            ).fetchone()
        xy = np.frombuffer(blob, np.float32).reshape(-1, cols)[:, :2]
        tensors = {
            k: torch.from_numpy(data[k]).float()[None].cuda()
            for k in ("keypoints", "descriptors", "image_size")
        }
        return tensors, remap(data["keypoints"], xy), xy, data["image_size"]

    rows = []
    with torch.inference_mode():
        for (a, b, i, j), ids in grid.items():
            u, ma, x, size = feature(a, i)
            v, mb, y, size_b = feature(b, j)
            if not np.array_equal(size, size_b):
                raise ValueError("expected equal image dimensions")
            raw = matcher({"image0": u, "image1": v})["matches"][0].cpu().numpy()
            matches = np.column_stack((ma[raw[:, 0]], mb[raw[:, 1]]))
            rows.append(
                dict(
                    a=a,
                    b=b,
                    image_a=names[a][i],
                    image_b=names[b][j],
                    sample_index_a=i,
                    sample_index_b=j,
                    anchors=ids,
                    raw=len(raw),
                    descriptor_score=float(descriptors[a][i] @ descriptors[b][j]),
                    keypoint_space="database.db rows, NN <1.5 px",
                    **geometry(matches, x, y, size),
                )
            )
            if len(rows) % 100 == 0:
                print(len(rows), "/", len(grid), flush=True)
    print("peak reserved bytes", torch.cuda.max_memory_reserved(), flush=True)
    return rows


def sustained(group, pairs, attempts, min_span=5):
    """Score fixed two-pair Sim(3)s on intermediate, endpoint-disjoint PnP pairs.

    Return one longest ordered chain per block pair, allowing reverse traversal.
    Intermediate pairs participate in hypothesis selection but not its fit.
    """
    ids = [i for i in group["pair_ids"] if attempts[i]["bilateral"]]
    if len(ids) < 3:
        return None
    positions = {i: (pairs[i]["sample_index_a"], pairs[i]["sample_index_b"]) for i in ids}
    src, dst = [np.array([attempts[i]["poses_" + side] for i in ids]) for side in "ab"]
    best = None
    score = (0, 0)
    for test in group["tests"]:
        if not test["credible"]:
            continue
        first, last = sorted(test["pair_ids"], key=positions.get)
        x, y = positions[first]
        u, v = positions[last]
        span = min(u - x, abs(v - y))
        if span < min_span:
            continue

        fit = test["b_from_a"]
        rot = np.asarray(fit["rotation"])
        predicted = fit["scale"] * (src[:, :, :, 3] @ rot.T) + fit["translation"]
        distances = np.linalg.norm(predicted - dst[:, :, :, 3], axis=-1).max(axis=1)
        cosine = ((rot @ src[:, :, :, :3] * dst[:, :, :, :3]).sum(axis=(2, 3)) - 1) / 2
        angles = np.degrees(np.arccos(np.clip(cosine, -1, 1))).max(axis=1)
        errors = {
            i: (float(d / test["baseline"]), float(a))
            for i, d, a in zip(ids, distances, angles, strict=True)
        }

        direction = 1 if v > y else -1
        chains = {first: [first]}
        for i in sorted(ids, key=positions.get):
            left, right = positions[i]
            if not (x < left < u and min(y, v) < right < max(y, v)):
                continue
            if errors[i][0] > 0.15 or errors[i][1] > 5:
                continue
            prev = (
                c
                for k, c in chains.items()
                if positions[k][0] < left and (right - positions[k][1]) * direction > 0
            )
            chains[i] = [*max(prev, key=len), i]
        chain = [*max(chains.values(), key=len), last]
        if len(chain) >= 3 and (len(chain), span) > score:
            score = len(chain), span
            best = dict(
                blocks=group["blocks"],
                pair_ids=chain,
                fit_ids=test["pair_ids"],
                positions=[positions[i] for i in chain],
                baseline=test["baseline"],
                b_from_a=fit,
                center_fraction_angle_deg=[errors[i] for i in chain],
                bilateral_inliers=[
                    [attempts[i][k]["inliers"] for k in ("a_in_b", "b_in_a")] for i in chain
                ],
            )
    return best


def summarize(report, pairs):
    summary = {}
    attempts = {}
    for p in pairs:
        key = f"{p['a'] + 1}-{p['b'] + 1}"
        stats = summary.setdefault(
            key, dict(total=0, accepted=0, bilateral=0, tests=0, credible=0, chains=[])
        )
        stats["total"] += 1
        stats["accepted"] += int(p["accepted"])
    for row in report["pairs"]:
        stats = summary[f"{row['a'] + 1}-{row['b'] + 1}"]
        stats["bilateral"] += int(any(m["independent"] and m["bilateral"] for m in row["attempts"]))
        for m in row["attempts"]:
            attempts.setdefault(tuple(m["blocks"]), {})[row["index"]] = m
    for group in report["sim3_groups"]:
        p = pairs[group["pair_ids"][0]]
        stats = summary[f"{p['a'] + 1}-{p['b'] + 1}"]
        stats["tests"] += len(group["tests"])
        stats["credible"] += sum(t["credible"] for t in group["tests"])
        chain = sustained(group, pairs, attempts[tuple(group["blocks"])])
        if chain:
            stats["chains"].append(chain)
        elif any(t["credible"] for t in group["tests"]):
            # Preserve short windows as diagnostics, separate from sustained evidence.
            short = sustained(group, pairs, attempts[tuple(group["blocks"])], min_span=2)
            if short:
                stats.setdefault("short_windows", []).append(short)
    return summary
