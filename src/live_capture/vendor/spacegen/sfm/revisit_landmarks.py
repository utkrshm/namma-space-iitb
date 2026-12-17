"""Verify DB-index matches in independent COLMAP maps. Poses are world_from_camera."""

import sqlite3
from collections import defaultdict
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc


@dataclass
class View:
    block: str
    camera: pc.Camera
    xy: np.ndarray
    ids: np.ndarray
    xyz: np.ndarray
    pose: np.ndarray | None


def load_views(root: Path, pairs: list[dict]):
    wanted = defaultdict(set)
    for row in pairs:
        for side in "ab":
            wanted[row[side]].add(row["image_" + side])

    views = defaultdict(list)
    registered = {}
    errors = {}
    for clip, names in wanted.items():
        db = root / f"part{clip + 1}/sfm/block_0/database/database.db"
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            for path in sorted(root.glob(f"overnight/blocks/p{clip + 1}_*/model")):
                model = pc.Reconstruction(path)
                block = path.parent.name
                registered[block] = {(clip, i.name) for i in model.images.values() if i.has_pose}
                for image in model.images.values():
                    if image.name not in names or not image.has_pose:
                        continue
                    cols, data = conn.execute(
                        "SELECT cols,data FROM keypoints JOIN images USING(image_id) WHERE name=?",
                        (image.name,),
                    ).fetchone()
                    xy = np.frombuffer(data, np.float32).reshape(-1, cols)[:, :2]
                    model_xy = np.array([p.xy for p in image.points2D])
                    key = f"{block}/{image.name}"
                    if model_xy.shape != xy.shape:
                        raise ValueError(f"{key}: DB/model point count mismatch")
                    errors[key] = float(np.linalg.norm(xy - model_xy, axis=1).max())
                    if not errors[key] <= 0.01:
                        raise ValueError(f"{key}: DB/model keypoint order mismatch")

                    ids = np.full(len(xy), -1)
                    xyz = np.full((len(xy), 3), np.nan)
                    for j in image.get_observation_point2D_idxs():
                        pid = image.point2D(j).point3D_id
                        ids[j] = pid
                        xyz[j] = model.point3D(pid).xyz
                    views[clip, image.name].append(
                        View(
                            block,
                            deepcopy(image.camera),
                            xy,
                            ids,
                            xyz,
                            image.cam_from_world().inverse().matrix(),
                        )
                    )
            # An unregistered image can still query a map, but supplies no landmarks.
            for name in sorted(names):
                if views[clip, name]:
                    continue
                cols, data, model_id, w, h, params = conn.execute(
                    "SELECT cols,data,model,width,height,params FROM keypoints "
                    "JOIN images USING(image_id) JOIN cameras USING(camera_id) WHERE name=?",
                    (name,),
                ).fetchone()
                xy = np.frombuffer(data, np.float32).reshape(-1, cols)[:, :2]
                camera = pc.Camera(
                    model=pc.CameraModelId(model_id),
                    width=w,
                    height=h,
                    params=np.frombuffer(params, np.float64),
                )
                views[clip, name].append(
                    View(
                        "DB_only",
                        camera,
                        xy,
                        np.full(len(xy), -1),
                        np.full((len(xy), 3), np.nan),
                        None,
                    )
                )
    return views, registered, errors


def support(xy, camera):
    normalized = (xy / [camera.width, camera.height]).astype(np.float32)
    cells = len(np.unique(np.floor(normalized * 4), axis=0))
    area = cv2.contourArea(cv2.convexHull(normalized)) if len(xy) >= 3 else 0.0
    return {"cells_4x4": cells, "hull_fraction": area}


def localize(query: View, ref: View, matches: np.ndarray):
    """Return indices into the original match list, not deduplicated PnP rows."""
    used_xy, used_ids, rows = set(), set(), []
    for index, (i, j) in enumerate(matches):
        if not (0 <= i < len(query.xy) and 0 <= j < len(ref.xy)):
            raise ValueError("invalid DB keypoint index")
        pid = ref.ids[j]
        pixel = tuple(np.rint(query.xy[i]))
        if pid < 0 or pid in used_ids or pixel in used_xy:
            continue
        rows.append(index)
        used_ids.add(pid)
        used_xy.add(pixel)

    result = dict(unique=len(rows), inliers=0, match_rows=[], passed=False)
    if len(rows) < 6:
        return result
    i, j = matches[rows].T
    xy, xyz = query.xy[i], ref.xyz[j]
    opts = pc.AbsolutePoseEstimationOptions()
    opts.ransac.max_error = 4.0
    opts.ransac.random_seed = 0
    fit = pc.estimate_and_refine_absolute_pose(xy, xyz, query.camera, opts)
    if not fit:
        return result

    pose = fit["cam_from_world"]
    points = pose * xyz
    err = np.linalg.norm(query.camera.img_from_cam(points) - xy, axis=1)
    mask = (points[:, 2] > 0) & (err <= 4.0)
    n = int(mask.sum())
    spreads = [support(xy[mask], query.camera), support(ref.xy[j[mask]], ref.camera)]
    result.update(
        inliers=n,
        match_rows=np.asarray(rows)[mask].tolist(),
        median_px=float(np.median(err[mask])) if n else None,
        query_ref_support=spreads,
        world_from_camera=pose.inverse().matrix().tolist(),
        passed=n >= 15
        and n >= 0.3 * len(rows)
        and all(s["cells_4x4"] >= 5 and s["hull_fraction"] >= 0.05 for s in spreads),
    )
    return result


def fit_poses(src, dst):
    """Fit dst = s R src + t using orientations even for collinear camera paths."""
    u, _, vt = np.linalg.svd((dst[:, :, :3] @ src[:, :, :3].transpose(0, 2, 1)).sum(axis=0))
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    x = src[:, :, 3] @ rotation.T
    y = dst[:, :, 3]
    dx, dy = x - x.mean(axis=0), y - y.mean(axis=0)
    if np.sum(dx**2) < 1e-10:
        return None
    scale = float(np.sum(dx * dy) / np.sum(dx**2))
    if scale <= 0:
        return None
    translation = y.mean(axis=0) - scale * x.mean(axis=0)
    distance = np.linalg.norm(scale * x + translation - y, axis=1)
    cosine = (((rotation @ src[:, :, :3]) * dst[:, :, :3]).sum(axis=(1, 2)) - 1) / 2
    angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return dict(
        scale=scale,
        rotation=rotation.tolist(),
        translation=translation.tolist(),
        center_errors=distance.tolist(),
        angle_errors_deg=angles.tolist(),
    )


def check_group(rows):
    """Fit even weak hypotheses for diagnostics; never promote shared endpoints."""
    tests = []
    for a, b in combinations(rows, 2):
        distinct = all(a[k] != b[k] for k in ("image_a", "image_b"))
        src, dst = [np.vstack([r["poses_" + side] for r in (a, b)]) for side in "ab"]
        fit = fit_poses(src, dst)
        if not fit:
            continue
        # Normalize by the shorter of the two native camera baselines in B units.
        baselines = [
            np.linalg.norm(src[0, :, 3] - src[2, :, 3]) * fit["scale"],
            np.linalg.norm(dst[1, :, 3] - dst[3, :, 3]),
        ]
        span = min(baselines) if distinct else max(baselines)
        compatible = (
            span > 1e-6
            and max(fit["center_errors"]) <= 0.15 * span
            and max(fit["angle_errors_deg"]) <= 5
        )
        tests.append(
            dict(
                pair_ids=[a["index"], b["index"]],
                b_from_a=fit,
                baseline=float(span),
                compatible=bool(compatible),
                distinct=distinct,
                credible=bool(compatible and distinct and a["bilateral"] and b["bilateral"]),
            )
        )
    return tests


def verify(root, pairs):
    accepted = [(i, p) for i, p in enumerate(pairs) if p["accepted"]]
    views, registered, errors = load_views(root, [p for _, p in accepted])
    results = []
    groups = defaultdict(list)
    for index, p in accepted:
        matches = np.array(p["matches"])
        keys = [(p[k], p["image_" + k]) for k in "ab"]
        record = dict(
            index=index,
            a=p["a"],
            b=p["b"],
            image_a=p["image_a"],
            image_b=p["image_b"],
            matches=len(matches),
            attempts=[],
        )
        for a, b in product(*(views[k] for k in keys)):
            independent = (
                a.pose is not None
                and b.pose is not None
                and registered[a.block].isdisjoint(registered[b.block])
            )
            ab = localize(a, b, matches)
            ba = localize(b, a, matches[:, ::-1])
            attempt = dict(
                blocks=[a.block, b.block],
                independent=independent,
                a_in_b=ab,
                b_in_a=ba,
                bilateral=ab["passed"] and ba["passed"],
            )
            record["attempts"].append(attempt)
            if independent and min(ab["inliers"], ba["inliers"]) >= 6:
                attempt["poses_a"] = [a.pose.tolist(), ba["world_from_camera"]]
                attempt["poses_b"] = [ab["world_from_camera"], b.pose.tolist()]
                groups[a.block, b.block].append(
                    dict(index=index, image_a=p["image_a"], image_b=p["image_b"], **attempt)
                )
        results.append(record)

    checks = [
        dict(blocks=list(blocks), pair_ids=[r["index"] for r in rows], tests=check_group(rows))
        for blocks, rows in groups.items()
    ]
    return dict(
        total=len(pairs),
        accepted=len(results),
        blocks=len(registered),
        max_xy_error_px=errors,
        pairs=results,
        sim3_groups=checks,
    ), views
