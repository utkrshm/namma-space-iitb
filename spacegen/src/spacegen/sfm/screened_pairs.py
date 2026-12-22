"""Select cross-clip DB matches supported by independent maps and a common Sim(3)."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pycolmap as pc


def chain_pairs(source: Path, include_short: bool = False):
    summary, pairs, report = [
        json.loads((source / f"{filename}.json").read_text())
        for filename in ("summary", "pairs", "landmarks")
    ]
    rows = {r["index"]: r for r in report["pairs"]}
    kinds = ("chains", "short_windows") if include_short else ("chains",)
    for key, stats in summary.items():
        for kind in kinds:
            for chain in stats.get(kind, []):
                ids = chain["pair_ids"]
                if len(set(ids)) < 3 or not set(chain["fit_ids"]) <= set(ids):
                    raise ValueError("invalid chain membership")
                for i, pos, errors in zip(
                    ids, chain["positions"], chain["center_fraction_angle_deg"], strict=True
                ):
                    p, row = pairs[i], rows[i]
                    identity = {k: p[k] for k in ("a", "b", "image_a", "image_b")}
                    if (
                        not p["accepted"]
                        or p["a"] >= p["b"]
                        or key != f"{p['a'] + 1}-{p['b'] + 1}"
                        or any(row[k] != v for k, v in identity.items())
                        or row["matches"] != len(p["matches"])
                        or pos != [p["sample_index_a"], p["sample_index_b"]]
                        or not (0 <= errors[0] <= 0.15 and 0 <= errors[1] <= 5)
                    ):
                        raise ValueError(f"inconsistent chain at {source}:{i}")

                    attempt = next(
                        (a for a in row["attempts"] if a["blocks"] == chain["blocks"]), None
                    )
                    if not attempt or not attempt["independent"] or not attempt["bilateral"]:
                        raise ValueError(f"missing independent bilateral support at {source}:{i}")
                    # Both PnPs passed. A feature can have a 3D track in only one map.
                    left, right = (set(attempt[k]["match_rows"]) for k in ("a_in_b", "b_in_a"))
                    supported = sorted(left | right)
                    if (
                        not left
                        or not right
                        or supported[0] < 0
                        or supported[-1] >= len(p["matches"])
                    ):
                        raise ValueError("invalid PnP support")
                    if len(supported) <= 30:
                        continue
                    provenance = dict(
                        source=str(source),
                        index=i,
                        kind=kind,
                        blocks=chain["blocks"],
                        fit_ids=chain["fit_ids"],
                        center_fraction_angle_deg=errors,
                        pnp_counts=[len(left), len(right)],
                        both=len(left & right),
                    )
                    yield dict(
                        **identity,
                        accepted=True,
                        provenance=provenance,
                        matches=[p["matches"][j] for j in supported],
                    )


def _view(root, clip, name):
    db = root / f"part{clip + 1}/sfm/block_0/database/database.db"
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
        model, w, h, params, cols, data = conn.execute(
            "SELECT model,width,height,params,cols,data FROM images JOIN cameras USING(camera_id) "
            "JOIN keypoints USING(image_id) WHERE name=?",
            (name,),
        ).fetchone()
    camera = pc.Camera(
        model=pc.CameraModelId(model), width=w, height=h, params=np.frombuffer(params, np.float64)
    )
    camera.has_prior_focal_length = True  # Same as merge_clip_databases.
    return camera, np.frombuffer(data, np.float32).reshape(-1, cols)[:, :2]


def screen(root: Path, include_short: bool = False):
    dense = root / "recovery/dense"
    options = pc.TwoViewGeometryOptions(min_num_inliers=30)
    options.ransac.num_threads = 1
    selected = {}
    for source in (dense, dense / "expanded"):
        for record in chain_pairs(source, include_short):
            views = [_view(root, record[s], record["image_" + s]) for s in "ab"]
            matches = np.asarray(record["matches"])
            for col, (_, xy) in enumerate(views):
                if matches[:, col].min() < 0 or matches[:, col].max() >= len(xy):
                    raise ValueError("invalid database keypoint index")
            fit = pc.estimate_two_view_geometry(
                *views[0], *views[1], matches.astype(np.uint32), options
            )
            count = len(fit.inlier_matches)
            if count <= 30:
                continue
            record["provenance"]["preflight_inliers"] = count
            key = tuple(record[k] for k in ("a", "b", "image_a", "image_b"))
            if key not in selected or selected[key]["provenance"]["preflight_inliers"] < count:
                selected[key] = record
    return list(selected.values())
