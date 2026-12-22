"""Refine SJT-format coarse cross-clip retrieval and rerun independent map verification."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from spacegen.contracts import write_text_atomic
from spacegen.sfm.dense_revisits import anchors, match_grid, neighborhoods, summarize, unresolved
from spacegen.sfm.revisit_landmarks import verify


def save(path, value):
    write_text_atomic(path, json.dumps(value, allow_nan=False) + "\n")


def evidence(root, out, summary, pairs):
    for stats in summary.values():
        for chain in stats["chains"] + stats.get("short_windows", []):
            ids = chain["pair_ids"]
            sheet = Image.new("RGB", (216 * len(ids), 800))
            draw = ImageDraw.Draw(sheet)
            for col, index in enumerate(ids):
                p = pairs[index]
                for row, side in enumerate("ab"):
                    clip = p[side] + 1
                    name = p["image_" + side]
                    with Image.open(root / f"part{clip}/frames/images" / name) as image:
                        image.thumbnail((216, 384))
                        sheet.paste(image, (216 * col, 400 * row + 16))
                    draw.text((216 * col, 400 * row), f"#{index} Part {clip} {name}")
            chain["sheet"] = "_".join(chain["blocks"]) + ".jpg"
            sheet.save(out / chain["sheet"], quality=92)


def resolve_missing(root, out, validation, radius=30):
    """Build an independent incremental map for the strongest unregistered query."""
    import pycolmap as pc

    candidates = [
        (
            attempt[fit]["inliers"],
            row["index"],
            row[side],
            row["image_" + side],
            attempt["blocks"][1 - pos],
            row["ba"[pos]],
        )
        for row in validation["pairs"]
        if row["a"] != row["b"]
        for attempt in row["attempts"]
        for pos, (side, fit) in enumerate(zip("ab", ("a_in_b", "b_in_a"), strict=True))
        if attempt["blocks"][pos] == "DB_only" and attempt[fit]["passed"]
    ]
    if not candidates:
        raise ValueError("no unregistered queries passed PnP")
    support, index, clip, name, block, ref = max(candidates)
    local = out / f"local_{index}"
    images = root / f"part{clip + 1}/frames/images"
    names = sorted(p.name for p in images.glob("*.jpg"))
    i = names.index(name)
    active = names[max(i - radius, 0) : i + radius + 1]
    for c in (clip, ref):
        db = Path(f"part{c + 1}/sfm/block_0/database/database.db")
        (local / db).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / db, local / db)
    ref_path = Path("overnight/blocks") / block / "model"
    shutil.copytree(root / ref_path, local / ref_path, dirs_exist_ok=True)
    opts = pc.IncrementalPipelineOptions(
        image_names=active,
        num_threads=2,
        random_seed=0,
        ba_use_gpu=False,
        max_num_models=3,
        max_runtime_seconds=240,
        ba_global_max_refinements=2,
        ba_global_frames_ratio=1.4,
    )
    opts.mapper.init_min_tri_angle = 8.0
    target = local / "incremental"
    target.mkdir(exist_ok=True)
    models = pc.incremental_mapping(
        local / f"part{clip + 1}/sfm/block_0/database/database.db", images, target, opts
    )
    result = dict(
        coarse=index, query=name, inliers=support, reference=block, active=active, models=[]
    )
    for key, model in models.items():
        path = local / f"overnight/blocks/p{clip + 1}_local{key}/model"
        path.mkdir(parents=True, exist_ok=True)
        model.write(path)
        result["models"].append(
            dict(
                registered=sorted(im.name for im in model.images.values() if im.has_pose),
                error_px=model.compute_mean_reprojection_error(),
            )
        )
    save(local / "mapper.json", result)
    print("local", index, name, [len(m["registered"]) for m in result["models"]])
    return local


def validate(root, maps, out, rows):
    report, _ = verify(maps, rows)
    save(out / "landmarks.json", report)
    summary = summarize(report, rows)
    evidence(root, out, summary, rows)
    save(out / "summary.json", summary)
    for key, stats in summary.items():
        print(key, {k: len(v) if isinstance(v, list) else v for k, v in stats.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("../outputs/sjt"))
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--resolve-missing", action="store_true")
    parser.add_argument(
        "--expand",
        action="store_true",
        help="Resample unresolved bilateral anchors at stride one under dense/expanded",
    )
    parser.add_argument("--offsets", type=int, nargs="+", default=[-10, -5, -2, 0, 2, 5, 10])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    recovery = args.root / "recovery"
    out = recovery / "dense"
    out.mkdir(parents=True, exist_ok=True)
    if args.resolve_missing:
        local = resolve_missing(
            args.root, out, json.loads((recovery / "validation/landmarks.json").read_text())
        )
        index = json.loads((local / "mapper.json").read_text())["coarse"]
        seeds = json.loads((out / "anchors.json").read_text())
        selected = {k for k, seed in enumerate(seeds) if seed[-1] == f"coarse:{index}"}
        rows = [
            p
            for p in json.loads((out / "pairs.json").read_text())
            if selected.intersection(p["anchors"])
        ]
        save(local / "pairs.json", rows)
        validate(args.root, local, local, rows)
        return
    if args.expand:
        out = out / "expanded"
        out.mkdir(exist_ok=True)
    if args.validate_only:
        rows = json.loads((out / "pairs.json").read_text())
    else:
        parts = sorted(args.root.glob("part[0-9]*"), key=lambda p: int(p.name[4:]))
        names = [sorted(p.name for p in (part / "frames/images").glob("*.jpg")) for part in parts]
        descriptors = [np.load(part / "sfm/features/descriptors.npy") for part in parts]
        for i, part in enumerate(parts):
            if part.name != f"part{i + 1}" or not names[i] or len(descriptors[i]) != len(names[i]):
                parser.error(f"invalid part or descriptor count: {part}")

        if args.expand:
            coarse, validation, summary = [
                json.loads((out.parent / f"{key}.json").read_text())
                for key in ("pairs", "landmarks", "summary")
            ]
            seeds = list(unresolved(coarse, validation, summary))
        else:
            coarse = json.loads((recovery / "retrieval/pairs.json").read_text())
            validation = json.loads((recovery / "validation/landmarks.json").read_text())
            seeds = list(anchors(names, descriptors, coarse, validation))
        save(out / "anchors.json", seeds)
        grid = neighborhoods(seeds, names, range(-7, 8) if args.expand else args.offsets)
        print(len(seeds), "anchors", len(grid), "pairs", flush=True)
        rows = match_grid(parts, names, descriptors, grid)
        save(out / "pairs.json", rows)

    validate(args.root, args.root, out, rows)


if __name__ == "__main__":
    main()
