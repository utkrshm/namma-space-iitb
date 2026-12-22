"""Validate retrieval pairs against the SJT overnight blocks and render RGB evidence."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from spacegen.sfm.revisit_landmarks import verify


def overlay(root, row, matches, views, path):
    def rank(attempt):
        counts = [attempt[k]["inliers"] for k in ("a_in_b", "b_in_a")]
        return attempt["bilateral"], min(counts), sum(counts)

    best = max(row["attempts"], key=rank)
    canvas = Image.new("RGB", (1080, 1050), "black")
    draw = ImageDraw.Draw(canvas, "RGBA")
    font = ImageFont.load_default(size=20)
    coords = []
    inliers = []
    for col, side in enumerate("ab"):
        clip, name = row[side], row["image_" + side]
        block = best["blocks"][col]
        view = next(v for v in views[clip, name] if v.block == block)
        with Image.open(root / f"part{clip + 1}/frames/images" / name) as frame:
            coords.append(view.xy * [540 / frame.width, 960 / frame.height] + [540 * col, 90])
            canvas.paste(frame.convert("RGB").resize((540, 960)), (540 * col, 90))
        fit = best["a_in_b" if col == 0 else "b_in_a"]
        inliers.append(set(fit["match_rows"]))
        draw.text((10 + 540 * col, 4), f"{side.upper()}  clip {clip}  {name}  {block}", font=font)
        draw.text(
            (10 + 540 * col, 32),
            f"PnP in opposite map: {fit['inliers']}/{fit['unique']}  "
            + ("pass" if fit["passed"] else "fail" if fit["unique"] >= 6 else "insufficient"),
            font=font,
        )

    draw.text(
        (10, 60),
        f"#{row['index']}  {len(matches)} matches | green: both, cyan: one, orange: neither",
        font=font,
    )
    for count, color in enumerate([(255, 115, 42, 110), (45, 212, 255, 160), (60, 255, 80, 220)]):
        indices = [k for k in range(len(matches)) if sum(k in s for s in inliers) == count]
        for k in indices[:: max(1, (len(indices) + 29) // 30)]:
            i, j = matches[k]
            ends = [tuple(coords[0][i]), tuple(coords[1][j])]
            draw.line(ends, fill=color, width=1)
            for xy in ends:
                draw.circle(xy, 3, fill=color)
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("../outputs/sjt"))
    args = parser.parse_args()
    recovery = args.root / "recovery"
    pairs = json.loads((recovery / "retrieval/pairs.json").read_text())
    report, views = verify(args.root, pairs)
    output = recovery / "validation"
    output.mkdir(parents=True, exist_ok=True)
    rows = report["pairs"]
    tested = [r for r in rows if any("DB_only" not in a["blocks"] for a in r["attempts"])]
    for row in rows:
        if (row["a"], row["b"]) == (0, 3):
            row["overlay"] = f"pair_{row['index']:04d}.png"
            overlay(args.root, row, pairs[row["index"]]["matches"], views, output / row["overlay"])

    tests = [t for g in report["sim3_groups"] for t in g["tests"]]
    report["summary"] = dict(
        both_registered=len(tested),
        missing_registration=len(rows) - len(tested),
        independent_bilateral=[
            r["index"]
            for r in tested
            if any(a["independent"] and a["bilateral"] for a in r["attempts"])
        ],
        sim3_tests=len(tests),
        credible=[t["pair_ids"] for t in tests if t["credible"]],
    )
    (output / "landmarks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["summary"])


if __name__ == "__main__":
    main()
