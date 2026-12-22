"""Retrieve and geometrically verify revisits across sampled frame folders."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from spacegen.config import SfmConfig
from spacegen.contracts import write_text_atomic
from spacegen.sfm.features import extract_features, global_descriptors, load_features
from spacegen.sfm.revisits import (
    colmap_to_aliked,
    rank_cross_clip,
    rank_within_clip,
    sequence_votes,
)


def atomic_json(path: Path, value: object) -> None:
    write_text_atomic(path, json.dumps(value, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", nargs="+", type=Path, help="clip frame directories in order")
    parser.add_argument("--output", type=Path, default=Path("outputs/sjt/recovery/retrieval"))
    parser.add_argument("--sample-step", type=int, default=20)
    parser.add_argument(
        "--database", type=Path, action="append", help="COLMAP DB; repeat once per clip in order"
    )
    parser.add_argument(
        "--min-gap", type=int, default=4, help="within-clip gap in pre-sampling frame positions"
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.sample_step < 1:
        parser.error("--sample-step must be positive")
    if args.min_gap < 1:
        parser.error("--min-gap must be positive")
    databases = args.database or [
        folder.parent / "sfm/block_0/database/database.db" for folder in args.frames
    ]
    if len(databases) != len(args.frames):
        parser.error("provide one --database per clip")
    for path in databases:
        if not path.is_file():
            parser.error(f"missing database: {path}")

    records, names, clip_ids, local_positions = [], [], [], []
    for clip, folder in enumerate(args.frames):
        image_dir = folder / "images" if (folder / "images").is_dir() else folder
        images = sorted(image_dir.glob("*.jpg"))
        sampled = images[:: args.sample_step]
        if not sampled:
            parser.error(f"no JPEG frames in {folder}")
        for image in sampled:
            names.append(image.name)
            clip_ids.append(clip)
            local_positions.append(images.index(image))
            records.append((folder, image.name))
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "cache"
    config = SfmConfig()
    # Extract each clip separately: DINO cache indices are tied to that clip's exact names.
    global_rows = []
    local_rows = []
    for clip, folder in enumerate(args.frames):
        clip_records = [
            record for record, owner in zip(records, clip_ids, strict=True) if owner == clip
        ]
        clip_names = [name for _, name in clip_records]
        image_dir = folder / "images" if (folder / "images").is_dir() else folder
        clip_cache = cache / f"clip_{clip}"
        extract_features(image_dir, clip_names, clip_cache, config, args.device)
        local_rows.extend(load_features(clip_cache, clip_names))
        global_rows.append(
            global_descriptors(image_dir, clip_names, clip_cache, config, args.device)
        )
    descriptor_matrix = np.concatenate(global_rows)
    clip_array = np.asarray(clip_ids)
    position_array = np.asarray(local_positions)
    candidates = rank_cross_clip(descriptor_matrix, clip_array, args.top_k)
    candidates.extend(
        rank_within_clip(descriptor_matrix, clip_array, position_array, args.top_k, args.min_gap)
    )
    candidates = sorted(
        {(i, j): score for i, j, score in candidates}.items(), key=lambda row: row[1], reverse=True
    )
    candidates = [(i, j, score) for (i, j), score in candidates]
    atomic_json(args.output / "retrieval_candidates.json", [list(row) for row in candidates])

    import torch
    from lightglue import LightGlue

    matcher = LightGlue(features="aliked").eval().to(args.device)
    features_on_device = []
    for feature in local_rows:
        features_on_device.append(
            {
                "keypoints": torch.from_numpy(feature["keypoints"])[None].to(args.device),
                "descriptors": torch.from_numpy(feature["descriptors"].astype(np.float32))[None].to(
                    args.device
                ),
                "image_size": torch.from_numpy(feature["image_size"])[None].to(args.device),
            }
        )
    pairs: list[dict] = []
    db_keypoints = {}
    for clip, db_path in enumerate(databases):
        connection = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            for name in set(names[k] for k, owner in enumerate(clip_ids) if owner == clip):
                row = connection.execute(
                    "SELECT image_id FROM images WHERE name=?", (name,)
                ).fetchone()
                if row is None:
                    continue
                kp = connection.execute(
                    "SELECT rows, cols, data FROM keypoints WHERE image_id=?", (row[0],)
                ).fetchone()
                if kp and kp[0]:
                    points = np.frombuffer(kp[2], dtype=np.float32).reshape(kp[0], kp[1])
                    db_keypoints[(clip, name)] = colmap_to_aliked(points)
        finally:
            connection.close()

    for i, j, score in candidates:
        with torch.inference_mode():
            raw = (
                matcher({"image0": features_on_device[i], "image1": features_on_device[j]})[
                    "matches"
                ][0]
                .cpu()
                .numpy()
            )
        xy_a = local_rows[i]["keypoints"][raw[:, 0]]
        xy_b = local_rows[j]["keypoints"][raw[:, 1]]
        if len(raw) >= 8:
            try:
                fundamental, mask = cv2.findFundamentalMat(xy_a, xy_b, cv2.USAC_MAGSAC, 2.0, 0.999)
            except cv2.error:
                fundamental, mask = None, None
        else:
            fundamental, mask = None, None
        inlier_rows = np.flatnonzero(mask.ravel()) if mask is not None else np.empty(0, dtype=int)
        spread = 0.0
        if len(inlier_rows) >= 8:
            pts = xy_a[inlier_rows]
            spread = float(
                np.ptp(pts[:, 0]) * np.ptp(pts[:, 1]) / np.prod(local_rows[i]["image_size"])
            )
        epi = 0
        if len(inlier_rows) >= 8:
            image_size = local_rows[i]["image_size"]
            focal = 0.8 * max(image_size)
            camera_matrix = np.array(
                [[focal, 0, image_size[0] / 2], [0, focal, image_size[1] / 2], [0, 0, 1]],
                dtype=np.float64,
            )
            essential, essential_mask = cv2.findEssentialMat(
                xy_a[inlier_rows],
                xy_b[inlier_rows],
                camera_matrix,
                cv2.USAC_MAGSAC,
                0.999,
                2.0,
            )
            if essential is not None and essential_mask is not None:
                epi = int(essential_mask.sum())
        planar_fraction = 1.0
        if len(inlier_rows) >= 8:
            _, homography_mask = cv2.findHomography(
                xy_a[inlier_rows], xy_b[inlier_rows], cv2.USAC_MAGSAC, 4.0
            )
            if homography_mask is not None:
                planar_fraction = float(homography_mask.mean())
        a_db = db_keypoints.get((int(clip_ids[i]), names[i]))
        b_db = db_keypoints.get((int(clip_ids[j]), names[j]))
        remapped = []
        if a_db is not None and b_db is not None and len(inlier_rows):
            ia = np.argmin(np.linalg.norm(xy_a[inlier_rows, None] - a_db[None], axis=2), axis=1)
            ib = np.argmin(np.linalg.norm(xy_b[inlier_rows, None] - b_db[None], axis=2), axis=1)
            for match_index, (ka, kb) in enumerate(zip(ia, ib, strict=True)):
                da = np.linalg.norm(xy_a[inlier_rows[match_index]] - a_db[ka])
                db = np.linalg.norm(xy_b[inlier_rows[match_index]] - b_db[kb])
                if da <= 1.5 and db <= 1.5:
                    remapped.append([int(ka), int(kb)])
        accepted = bool(
            fundamental is not None
            and epi >= 20
            and len(remapped) >= 20
            and spread >= 0.08
            and planar_fraction < 0.85
        )
        rec = {
            "a": int(clip_ids[i]),
            "b": int(clip_ids[j]),
            "image_a": names[i],
            "image_b": names[j],
            "matches": remapped,
            "accepted": accepted,
            "descriptor_score": score,
            "inliers": len(inlier_rows),
            "spatial_support": spread,
            "keypoint_space": "database.db keypoints rows (validated <=1.5 px NN remap)",
            "essential_inliers": epi,
            "planar_fraction": planar_fraction,
            "sample_index_a": local_positions[i],
            "sample_index_b": local_positions[j],
        }
        pairs.append(rec)
        atomic_json(args.output / "pairs.json", pairs)

    # Labeled visual audit includes rejected/weak rows as well as accepted candidates.
    if not candidates:
        atomic_json(args.output / "pairs.json", [])
    strong = sorted(
        (row for row in pairs if row["accepted"]), key=lambda row: row["inliers"], reverse=True
    )[:24]
    weak = sorted(
        (row for row in pairs if not row["accepted"]), key=lambda row: row["inliers"], reverse=True
    )[:24]
    chosen = strong + weak
    tiles = []
    for row in chosen:
        image_a_dir = args.frames[row["a"]] / "images"
        image_b_dir = args.frames[row["b"]] / "images"
        if not image_a_dir.is_dir():
            image_a_dir = args.frames[row["a"]]
        if not image_b_dir.is_dir():
            image_b_dir = args.frames[row["b"]]
        a = Image.open(image_a_dir / row["image_a"]).convert("RGB")
        b = Image.open(image_b_dir / row["image_b"]).convert("RGB")
        a.thumbnail((320, 180))
        b.thumbnail((320, 180))
        tile = Image.new("RGB", (640, 220), "white")
        tile.paste(a, (0, 0))
        tile.paste(b, (320, 0))
        ImageDraw.Draw(tile).text(
            (4, 185),
            f"{row['a']}:{row['image_a']} ↔ {row['b']}:{row['image_b']} | "
            f"{row['inliers']} inliers | "
            f"{'strong' if row['accepted'] else 'weak/rejected'}",
            fill="black",
        )
        tiles.append(tile)
    sheet = Image.new("RGB", (640, 220 * max(1, len(tiles))), "white")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, (0, index * 220))
    sheet.save(args.output / "contact_sheet.jpg")
    runs = []
    clip_pairs = sorted({(p["a"], p["b"]) for p in pairs})
    for clip_a, clip_b in clip_pairs:
        subset = [p for p in pairs if (p["a"], p["b"]) == (clip_a, clip_b) and p["accepted"]]
        for run in sequence_votes(
            [(p["sample_index_a"], p["sample_index_b"], p["descriptor_score"]) for p in subset],
            radius=args.sample_step * 3,
        ):
            if run["votes"] >= 2:
                runs.append({"a": clip_a, "b": clip_b, **run})
    atomic_json(args.output / "sequence_votes.json", runs)


if __name__ == "__main__":
    main()
