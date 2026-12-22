"""Matched validation on snapshot poses; no target-dependent model selection."""

import json

import cv2
import numpy as np
import torch

from .model import GaussianModel
from .sfm_scene import load_sfm_scene, read_rgb
from .sfm_training import render, ssim
from .storage import export_ply, load_ply, write_json


def union(folders, output):
    """Raw concatenation: no pose changes, deduplication or visibility culling."""
    parts = [load_ply(f / "scene.ply")[0] for f in folders]
    params = {
        key: torch.cat([part.params[key].detach() for part in parts]) for key in parts[0].params
    }
    model = GaussianModel(params, 0)
    export_ply(output, model, {"blocks": [f.name for f in folders], "method": "raw union"})
    return load_ply(output, "cuda")[0]


def summary(rows):
    result = {"frames": len(rows)}
    for method in ("global", "local", "merged"):
        result[method] = {
            k: float(np.mean([r[method][k] for r in rows])) for k in ("psnr", "ssim", "coverage")
        }
        result[method]["below20"] = sum(r[method]["psnr"] < 20 for r in rows)
    result["local_wins"] = sum(r["local"]["psnr"] > r["global"]["psnr"] for r in rows)
    return result


def panel(cam, path, models, near, row):
    rgb = read_rgb(path, 1)
    target = torch.tensor(rgb, device="cuda") / 255
    w, k = [
        torch.tensor(a, device="cuda", dtype=torch.float32)
        for a in (cam.world_to_camera, cam.intrinsics)
    ]
    panels = [rgb]
    labels = ["RGB • held out".replace("•", "/")]
    for key, model in models.items():
        pred, _, alpha, _ = render(
            model, w, k, cam.width, cam.height, 0, "classic", near_plane=near[key]
        )
        pred = pred.clamp(0, 1)
        psnr = float(-10 * torch.log10((pred - target).square().mean().clamp_min(1e-12)))
        row[key] = {
            "psnr": psnr,
            "ssim": float(ssim(pred, target)),
            "coverage": float((alpha > 0.5).float().mean()),
        }
        labels.append(f"{key} {psnr:.1f} dB")
        panels.append(pred.mul(255).round().byte().cpu().numpy())
    image = np.zeros((440, 864, 3), np.uint8)
    image[56:] = cv2.resize(np.hstack(panels), (864, 384), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    cv2.putText(
        image,
        f"{cam.frame_id}   |   run {row['run'] + 1}   |   block {row['owner']:02d}",
        (8, 20),
        0,
        0.53,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    for i, label in enumerate(labels):
        cv2.putText(image, label, (8 + i * 216, 45), 0, 0.53, (130, 220, 255), 1, cv2.LINE_AA)
    return image


@torch.no_grad()
def compare(source, out, partial=False):
    torch.cuda.set_per_process_memory_fraction(0.25 if partial else 0.6)
    plan = json.loads((out / "plan.json").read_text())
    blocks = plan["blocks"]
    folders = [out / f"block-{i:02d}" for i in range(len(blocks))]
    if partial:
        folders = [f for f in folders if (f / "done.json").exists()]
        out = out / "preview"
        out.mkdir(exist_ok=True)
    assert folders and all((f / "done.json").exists() for f in folders)
    scene = load_sfm_scene(source)
    assert scene.frame_ids == plan["frames"]
    split = json.loads((source / "split.json").read_text())
    baseline = {
        r["frame_id"]: r for r in json.loads((source / "report.json").read_text())["heldout"]
    }
    assert set(baseline) == set(split["heldout"])
    models = {
        "global": load_ply(source / "scene.ply", "cuda")[0],
        "local": None,
        "merged": union(folders, out / "merged.ply"),
    }

    rows = []
    cards = {}
    for j, folder in enumerate(folders):
        models["local"] = load_ply(folder / "scene.ply", "cuda")[0]
        block = json.loads((folder / "split.json").read_text())
        assert not set(block["train"]).intersection(baseline)
        for i in blocks[j]["owned"]:
            cam = scene.cameras[i]
            fid = cam.frame_id
            if fid not in baseline:
                continue
            assert fid in block["heldout"]
            near = {
                "global": 0.003 * split["radius"],
                "local": block["near"][fid],
                "merged": block["near"][fid],
            }
            row = {
                "frame_id": fid,
                "owner": j,
                "run": baseline[fid]["run"],
                "clip": baseline[fid]["clip"],
                "near": near,
            }
            cards[fid] = panel(cam, scene.image_paths[i], models, near, row)
            rows.append(row)

    if not partial:
        assert list(cards) == split["heldout"] and len(rows) == len(baseline)
    stats = summary(rows)
    print("held out", stats, flush=True)
    report = {
        "partial": partial,
        "overall": stats,
        "by_clip": {
            clip: summary([r for r in rows if r["clip"] == clip])
            for clip in sorted({r["clip"] for r in rows})
        },
        "max_replay_error_db": max(
            abs(r["global"]["psnr"] - baseline[r["frame_id"]]["psnr"]) for r in rows
        ),
        "rows": rows,
    }
    write_json(out / "metrics.json", report)
    for key in ("global", "local"):
        worst = sorted(rows, key=lambda r: r[key]["psnr"])[:4]
        sheet = np.vstack(
            [
                cv2.resize(cards[r["frame_id"]], (648, 330), interpolation=cv2.INTER_AREA)
                for r in worst
            ]
        )
        if not cv2.imwrite(str(out / f"worst-{key}.jpg"), sheet):
            raise OSError("comparison sheet")

    video = out / "matched.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 6, (864, 440))
    if not writer.isOpened():
        raise RuntimeError("No MP4 encoder")
    for row in rows:
        writer.write(cards[row["frame_id"]])
    writer.release()
    cap = cv2.VideoCapture(str(video))
    count = sum(1 for _ in iter(lambda: cap.read()[0], False))
    cap.release()
    assert count == len(rows) and video.stat().st_size < 45000000
    write_json(
        out / "complete.json", {"frames": count, "bytes": video.stat().st_size, "partial": partial}
    )
