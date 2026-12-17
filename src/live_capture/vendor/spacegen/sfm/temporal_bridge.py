"""Independent CPU reconstruction from a contiguous video window at ingest resolution.

Source indices are zero-based decoding order. Saved poses are 3x4 world-from-camera
matrices (COLMAP axes, arbitrary local units). Similarities map local to snapshot
coordinates. The snapshot provides intrinsics only until the post-solve audit.
"""

import json
import sqlite3
from contextlib import closing
from itertools import pairwise
from pathlib import Path

import av
import cv2
import numpy as np
import pycolmap as pc
from PIL import Image, ImageDraw, ImageFont

from spacegen.ingest import _upright
from spacegen.sfm.revisit_landmarks import fit_poses


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def window(records, left, right, overlap):
    by_index = [f["index"] for f in records]
    a, b = by_index.index(left), by_index.index(right)
    if left >= right or b != a + 1 or overlap < 3:
        raise ValueError(
            "expected consecutive retained video frames and at least three on each side"
        )
    if a < overlap or b + overlap >= len(records):
        raise ValueError("insufficient before/after overlap")
    return records[a - overlap : b + overlap + 1]


def extract(manifest: Path, out: Path, left: int, right: int, overlap: int, stride: int):
    """Seek using a known timestamp, then count decoded frames, checking every old anchor."""
    listing = json.loads(manifest.read_text())
    anchors = window(listing["frames"], left, right, overlap)
    known = {f["index"]: f for f in anchors}
    start, end = anchors[0], anchors[-1]
    if stride < 1:
        raise ValueError("stride must be positive")
    images = out / "images"
    images.mkdir(parents=True, exist_ok=False)
    rows = []
    with av.open(listing["source"]) as video:
        stream = video.streams.video[0]
        stream.thread_count = 3
        origin = stream.start_time or 0
        base = stream.time_base
        video.seek(origin + int(start["timestamp_s"] / base), stream=stream)
        for frame in video.decode(stream):
            seconds = float((frame.pts - origin) * base)
            if seconds < start["timestamp_s"] - 0.5 * float(base):
                continue
            index = start["index"] + len(rows)
            old = known.get(index)
            if old and abs(seconds - old["timestamp_s"]) > 0.5 * float(base):
                raise ValueError(f"video/manifest PTS mismatch at {index}")
            if rows and seconds <= rows[-1]["timestamp_s"]:
                raise ValueError("non-monotone source timestamps")
            width, height = start["width"], start["height"]
            if listing["rotation_deg"] % 180:
                width, height = height, width
            rgb = frame.reformat(
                width=width,
                height=height,
                format="rgb24",
                src_color_range=int(frame.color_range) or None,
            ).to_ndarray()
            rgb = _upright(rgb, listing["rotation_deg"])
            name = f"{index:09d}.png"
            if not cv2.imwrite(
                str(images / name), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
            ):
                raise OSError(name)
            rows.append(
                dict(
                    index=index,
                    name=name,
                    timestamp_s=seconds,
                    pts=frame.pts,
                    selected_name=old["name"] if old else None,
                    solve=bool(old or left < index < right or (index - left) % stride == 0),
                )
            )
            if index == end["index"]:
                break
    if len(rows) != end["index"] - start["index"] + 1:
        raise ValueError("incomplete source window")
    info = dict(
        source=listing["source"],
        manifest=str(manifest.resolve()),
        rotation_deg=listing["rotation_deg"],
        width=start["width"],
        height=start["height"],
        enhancement="none",
        time_base=str(base),
        start_pts=origin,
        left=left,
        right=right,
        frames=rows,
    )
    save(out / "frames.json", info)
    return info


def track(out, rows):
    """Native-rate forward/backward LK. Every fifth new feature is withheld from SfM."""
    points = np.empty((0, 2), np.float32)
    ids = np.empty(0, dtype=int)
    serial = 0
    tracks = {}
    last = None
    for row in rows:
        gray = cv2.imread(str(out / "images" / row["name"]), cv2.IMREAD_GRAYSCALE)
        if len(points):
            settings = dict(winSize=(25, 25), maxLevel=3)
            q, ok, err = cv2.calcOpticalFlowPyrLK(last, gray, points, None, **settings)
            back, good, _ = cv2.calcOpticalFlowPyrLK(gray, last, q, None, **settings)
            valid = (
                (ok.ravel() > 0)
                & (good.ravel() > 0)
                & (err.ravel() < 12)
                & (np.linalg.norm(back - points, axis=1) < 0.5)
            )
            valid &= ((q >= 5) & (q < np.array(gray.shape[::-1]) - 5)).all(axis=1)
            ids, points = ids[valid], q[valid]
        if row["solve"] and len(ids) < 900:
            mask = np.full_like(gray, 255)
            for p in np.rint(points).astype(int):
                cv2.circle(mask, tuple(p), 12, 0, -1)
            corners = cv2.goodFeaturesToTrack(
                gray, 1100 - len(ids), 0.001, 12, mask=mask, blockSize=5
            )
            if corners is not None:
                points = np.vstack((points, corners[:, 0]))
                ids = np.r_[ids, np.arange(serial, serial + len(corners))]
                serial += len(corners)
        last = gray
        if row["solve"]:
            tracks[row["name"]] = np.column_stack((ids, points + 0.5))
    np.savez(out / "tracks.npz", **tracks)
    return tracks


def cached_features(database, info):
    """Load old DB matches only among selected frames, excluding the snapshot poses."""
    xy, matches, ids = {}, {}, {}
    with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as db:
        for r in info["frames"]:
            if not r["selected_name"]:
                continue
            image_id, cols, data, w, h = db.execute(
                "SELECT image_id,cols,data,width,height FROM images JOIN keypoints USING(image_id) "
                "JOIN cameras USING(camera_id) WHERE name=?",
                (r["selected_name"],),
            ).fetchone()
            if (w, h) != (info["width"], info["height"]):
                raise ValueError("cached intrinsics resolution mismatch")
            name = r["name"]
            xy[name] = np.frombuffer(data, np.float32).reshape(-1, cols)[:, :2]
            for prev, other_id in ids.items():
                pair = pc.image_pair_to_pair_id(image_id, other_id)
                found = db.execute(
                    "SELECT data FROM matches WHERE pair_id=? AND rows>0", (pair,)
                ).fetchone()
                if found:
                    rows = np.frombuffer(found[0], np.uint32).reshape(-1, 2)
                    matches[prev, name] = rows if other_id < image_id else rows[:, ::-1]
            ids[name] = image_id
    return xy, matches


def solve(out, tracks, camera, threads, cached=None):
    """COLMAP sees only training tracks and fixed intrinsics, never snapshot extrinsics."""
    db = out / "database.db"
    images = out / "images"
    reader = pc.ImageReaderOptions(
        camera_model=camera.model.name, camera_params=",".join(map(str, camera.params))
    )
    pc.Database.open(db).close()
    pc.import_images(db, images, pc.CameraMode.SINGLE, list(tracks), reader)
    pairs = []
    xy, extra = cached or ({}, {})
    with pc.Database.open(db) as conn:
        ids = {i.name: i.image_id for i in conn.read_all_images()}
        train = {name: t[t[:, 0] % 5 != 0] for name, t in tracks.items()}
        for i, (name, t) in enumerate(train.items()):
            pixels = np.vstack((t[:, 1:], xy.get(name, np.empty((0, 2)))))
            conn.write_keypoints(ids[name], pixels.astype(np.float32))
            for j, prev in enumerate(list(train)[:i]):
                if i - j > 16 and (prev, name) not in extra:
                    continue
                _, a, b = np.intersect1d(train[prev][:, 0], t[:, 0], return_indices=True)
                matches = np.column_stack((a, b))
                if (prev, name) in extra:
                    matches = np.vstack((matches, extra[prev, name] + [len(train[prev]), len(t)]))
                if len(matches) >= 20:
                    conn.write_matches(ids[prev], ids[name], matches.astype(np.uint32))
                    pairs.append(f"{prev} {name}\n")
    (out / "pairs.txt").write_text("".join(pairs))
    opts = pc.TwoViewGeometryOptions(min_num_inliers=20)
    opts.ransac.num_threads = 1
    opts.ransac.max_error = 2.0
    pc.verify_matches(db, out / "pairs.txt", opts)
    options = pc.IncrementalPipelineOptions(
        num_threads=threads,
        random_seed=0,
        ba_use_gpu=False,
        ba_refine_focal_length=False,
        ba_refine_extra_params=False,
        ba_global_frames_ratio=1.4,
        ba_global_max_refinements=2,
        min_model_size=6,
        max_num_models=4,
    )
    options.mapper.abs_pose_refine_focal_length = False
    options.mapper.abs_pose_refine_extra_params = False
    options.mapper.init_min_tri_angle = 5.0
    options.mapper.init_min_num_inliers = 50
    options.mapper.num_threads = threads
    sparse = out / "sparse"
    sparse.mkdir()
    models = pc.incremental_mapping(db, images, sparse, options)
    for key, model in models.items():
        print(
            key,
            model.num_reg_images(),
            model.num_points3D(),
            model.compute_mean_reprojection_error(),
        )


def alignment(indices, local, original):
    """Fit alternating old poses (world_from_camera), reserve the nearest as a check."""
    ids = [i for i in indices if i in local and i in original]
    if len(ids) < 4:
        return dict(robust=False, reason="insufficient overlap")
    src, dst = [np.stack([poses[i] for i in ids]) for poses in (local, original)]
    fit = fit_poses(src[1::2], dst[1::2])
    if not fit:
        return dict(robust=False, reason="degenerate similarity")
    rot = np.array(fit["rotation"])
    predicted = fit["scale"] * src[:, :, -1] @ rot.T + fit["translation"]
    errors = np.linalg.norm(predicted - dst[:, :, -1], axis=1)
    cos = ((rot @ src[:, :, :3] * dst[:, :, :3]).sum(axis=(1, 2)) - 1) / 2
    angles = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    baseline = np.linalg.norm(predicted[-1] - predicted[0])
    return dict(
        fit=fit,
        indices=ids,
        held_out=ids[::2],
        errors=errors.tolist(),
        angles_deg=angles.tolist(),
        predicted=predicted.tolist(),
        baseline=float(baseline),
        robust=bool(baseline > 1e-6 and errors.max() < 0.1 * baseline and angles.max() < 3),
    )


def held_out(tracks, views, a, b):
    """Triangulate withheld LK IDs from endpoints only; score unseen interior observations."""
    first, last = tracks[a], tracks[b]
    ids, x, y = np.intersect1d(first[:, 0], last[:, 0], return_indices=True)
    keep = ids % 5 == 0
    ids = ids[keep]
    if len(ids) < 2:
        return dict(count=len(ids), passed=False)
    ca, cb = views[a].camera, views[b].camera
    pa, pb = views[a].cam_from_world(), views[b].cam_from_world()
    u, v = first[x[keep], 1:], last[y[keep], 1:]
    xyz4 = cv2.triangulatePoints(
        pa.matrix(), pb.matrix(), ca.cam_from_img(u).T, cb.cam_from_img(v).T
    )
    xyz = (xyz4[:3] / xyz4[3]).T
    positive = ((pa * xyz)[:, 2] > 0) & ((pb * xyz)[:, 2] > 0)
    errors = []
    for i in sorted(views):
        if not a < i < b:
            continue
        _, j, k = np.intersect1d(ids, tracks[i][:, 0], return_indices=True)
        points = views[i].cam_from_world() * xyz[j]
        estimated = views[i].camera.img_from_cam(points)
        err = np.linalg.norm(estimated - tracks[i][k, 1:], axis=1)
        errors.extend(np.where(positive[j] & (points[:, 2] > 0) & np.isfinite(err), err, np.inf))
    ok = sum(e < 3 for e in errors)
    finite = [e for e in errors if np.isfinite(e)]
    return dict(
        count=len(ids),
        positive=int(positive.sum()),
        observations=len(errors),
        within_3px=int(ok),
        median_valid_px=float(np.median(finite)) if finite else None,
        passed=bool(len(ids) >= 10 and len(errors) > 0 and ok >= 0.7 * len(errors)),
    )


def common(a, b):
    def points(image):
        return {image.point2D(i).point3D_id for i in image.get_observation_point2D_idxs()}

    return len(points(a) & points(b))


def measure(views, a, b):
    x, y = views[a], views[b]
    r = x.cam_from_world().rotation.matrix() @ y.cam_from_world().rotation.matrix().T
    return dict(
        indices=[a, b],
        common=common(x, y),
        distance=float(np.linalg.norm(x.projection_center() - y.projection_center())),
        angle_deg=float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))),
    )


def contiguous(ids, views, min_common=30):
    """Stop before the next unsupported snapshot transition on the same side."""
    support = []
    for a, b in pairwise(ids):
        count = common(views[a], views[b])
        if count < min_common:
            break
        support.append(count)
    return ids[: len(support) + 1]


def direct_check(out, rows, a, b, local, original):
    """Independent SIFT matches, not LK; test both pose hypotheses without refitting."""
    sift = cv2.SIFT_create(contrastThreshold=0.01)
    (ka, da), (kb, db) = [
        sift.detectAndCompute(cv2.imread(str(out / "images" / rows[i]["name"]), 0), None)
        for i in (a, b)
    ]
    if da is None or db is None or min(len(da), len(db)) < 2:
        return dict(count=0)

    def match(x, y):
        return {
            m.queryIdx: m.trainIdx
            for m, n in cv2.BFMatcher().knnMatch(x, y, k=2)
            if m.distance < 0.8 * n.distance
        }

    reverse = match(db, da)
    xy = [(ka[i].pt, kb[j].pt) for i, j in match(da, db).items() if reverse.get(j) == i]
    if not xy:
        return dict(count=0)
    xy = np.unique(np.asarray(xy), axis=0) + 0.5
    results = dict(count=len(xy))
    for key, views in [("local", local), ("snapshot", original)]:
        x, y = views[a], views[b]
        p, q = x.cam_from_world(), y.cam_from_world()
        xyz = cv2.triangulatePoints(
            p.matrix(),
            q.matrix(),
            x.camera.cam_from_img(xy[:, 0]).T,
            y.camera.cam_from_img(xy[:, 1]).T,
        )
        xyz = (xyz[:3] / xyz[3]).T
        ok = np.ones(len(xy), bool)
        for k, (pose, image) in enumerate(((p, x), (q, y))):
            projected = pose * xyz
            err = np.linalg.norm(image.camera.img_from_cam(projected) - xy[:, k], axis=1)
            ok &= (projected[:, 2] > 0) & (err < 3)
        results[key] = int(ok.sum())
    return results


def audit(out, info, snapshot, prefix):
    left, right = info["left"], info["right"]
    rows = {r["index"]: r for r in info["frames"]}
    names = {r["name"]: i for i, r in rows.items()}
    existing = {
        i: snapshot.find_image_with_name(f"{prefix}/{r['selected_name']}")
        for i, r in rows.items()
        if r["selected_name"]
    }
    existing = {i: im for i, im in existing.items() if im is not None and im.has_pose}
    with np.load(out / "tracks.npz") as saved:
        tracks = {names[k]: saved[k] for k in saved.files}
    models = [pc.Reconstruction(p.parent) for p in (out / "sparse").glob("*/images.bin")]
    models.sort(key=lambda m: m.num_reg_images(), reverse=True)
    for model in models:
        views = {names[im.name]: im for im in model.images.values() if im.has_pose}
        if left in views and right in views:
            break
    else:
        raise ValueError("no single reconstruction spanning the gap")

    def poses(images):
        return {i: v.cam_from_world().inverse().matrix() for i, v in images.items()}

    local, old = poses(views), poses(existing)
    before = sorted((i for i in old if i <= left), reverse=True)
    after = sorted(i for i in old if i >= right)
    if left not in old or right not in old or min(len(before), len(after)) < 2:
        raise ValueError("missing snapshot endpoints or neighbors")
    align = {}
    for side, indices in [("before", before), ("after", after)]:
        connected = contiguous(indices, existing)
        align[side] = alignment(connected, local, old)
        align[side]["connected"] = connected
        if len(connected) > 4:
            # A single side can itself contain a scale jump; expose sensitivity to span.
            align[side]["nearest_four"] = alignment(connected[:4], local, old)
        if len(connected) < len(indices):
            align[side]["whole_window"] = alignment(indices, local, old)
    targets = [(before[1], left), (left, right), (right, after[1])]
    checks = []
    for a, b in targets:
        if a not in views or b not in views:
            checks.append(dict(indices=[a, b], passed=False, reason="unregistered boundary"))
            continue
        checks.append(
            dict(
                indices=[a, b],
                snapshot=measure(existing, a, b),
                local=measure(views, a, b),
                direct_sift=direct_check(out, rows, a, b, views, existing),
                **held_out(tracks, views, a, b),
            )
        )
    ids = sorted(views)
    steps = [measure(views, a, b) for a, b in pairwise(ids)]
    gap_steps = [s for s in steps if left <= s["indices"][0] < right]
    overlap = [i for i in sorted(existing) if i in views]
    for item in checks:
        a, b = item["indices"]
        dt = rows[b]["timestamp_s"] - rows[a]["timestamp_s"]
        for key in ("snapshot", "local"):
            if key in item:
                item[key]["speed"] = item[key]["distance"] / dt
    speeds = [
        s["distance"]
        / (rows[s["indices"][1]]["timestamp_s"] - rows[s["indices"][0]]["timestamp_s"])
        for s in gap_steps
    ]
    save(out / "poses.json", {i: m.tolist() for i, m in local.items()})
    save(out / "steps.json", steps)
    report = dict(
        gap=[left, right],
        components=[m.num_reg_images() for m in models],
        registered=len(views),
        requested=len(tracks),
        missing=sorted(set(tracks) - set(views)),
        points=model.num_points3D(),
        reprojection_px=model.compute_mean_reprojection_error(),
        checks=checks,
        overlap=[
            dict(snapshot=measure(existing, a, b), local=measure(views, a, b))
            for a, b in pairwise(overlap)
        ],
        gap_speed_min_median_max=np.percentile(speeds, [0, 50, 100]).tolist(),
        frame_to_world="poses.json: world_from_camera, local reconstruction units",
        alignment=align,
        gap_min_common=min(s["common"] for s in gap_steps),
        gap_max_rotation_deg=max(s["angle_deg"] for s in gap_steps),
        gap_path_length=sum(s["distance"] for s in gap_steps),
    )
    for side, item in align.items():
        if "fit" in item:
            fit = item["fit"]
            item["scaled_gap"] = fit["scale"] * checks[1]["local"]["distance"]
            other = right if side == "before" else left
            predicted = (
                fit["scale"] * np.array(fit["rotation"]) @ local[other][:, 3] + fit["translation"]
            )
            item["opposite_index"] = other
            item["opposite_predicted"] = predicted.tolist()
            item["opposite_snapshot"] = old[other][:, 3].tolist()
            item["opposite_error"] = float(np.linalg.norm(predicted - old[other][:, 3]))
    save(out / "report.json", report)
    contact_sheet(out, rows, report)
    print("registered:", len(views), "/", len(tracks), "checks:", checks, flush=True)


def contact_sheet(out, rows, report):
    left, right = report["gap"]
    checks = report["checks"]
    indices = [
        checks[0]["indices"][0],
        *np.linspace(left, right, 5, dtype=int),
        checks[2]["indices"][1],
    ]
    canvas = Image.new("RGB", (1260, 440), "#121824")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for k, i in enumerate(indices):
        row = rows[i]
        with Image.open(out / "images" / row["name"]) as image:
            image.thumbnail((180, 320))
            canvas.paste(image, (180 * k, 0))
        draw.text(
            (180 * k + 5, 325),
            f"{i}   {row['timestamp_s']:.3f}s",
            font=font,
            fill="#ffcd67" if row["selected_name"] else "white",
        )
    for k, check in enumerate(checks):
        if "local" not in check:
            continue
        x = 420 * k + 5
        draw.text(
            (x, 362),
            f"{check['indices']}   Shared 3D tracks: "
            f"{check['snapshot']['common']} -> {check['local']['common']}",
            font=font,
        )
        draw.text(
            (x, 390),
            f"Held out <3px: {check.get('within_3px', 0)}/{check.get('observations', 0)}",
            font=font,
            fill="#85e7da",
        )
    canvas.save(out / "bridge.jpg", quality=93)
