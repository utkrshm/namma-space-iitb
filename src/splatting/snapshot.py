"""Select connected temporal runs in a COLMAP snapshot with clip/number.jpg names."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def segments(names, centers, overlap, support=75):
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    runs = []
    for i, name in enumerate(names):
        prev = Path(names[i - 1])
        current = Path(name)
        adjacent = current.parent == prev.parent and int(current.stem) == int(prev.stem) + 1
        if (
            not i
            or not adjacent
            or overlap[i - 1, i] < support
            or overlap[i, i] < 250
            or overlap[i - 1, i - 1] < 250
        ):
            runs.append([])
        runs[-1].append(i)
    result = []
    for run in runs:
        if len(run) < 8:
            continue
        distances = steps[run[0] : run[-1]]
        jumps = np.flatnonzero(distances > 8 * np.median(distances)) + 1
        result.extend(s.tolist() for s in np.split(run, jumps) if len(s) >= 8)
    return result


def inspect(folder, output):
    import pycolmap

    r = pycolmap.Reconstruction(folder)
    images = sorted(r.images.values(), key=lambda im: im.name)
    names = [im.name for im in images]
    centers = np.stack([im.projection_center() for im in images])
    print(folder, Counter(n.split("/")[0] for n in names))
    tracks = [
        np.fromiter((pt.point3D_id for pt in im.get_observation_points2D()), dtype=np.int64)
        for im in images
    ]
    _, cols = np.unique(np.concatenate(tracks), return_inverse=True)
    obs = csr_matrix((np.ones(len(cols), np.int32), cols, np.cumsum([0] + list(map(len, tracks)))))
    shared = (obs @ obs.T).toarray()
    runs = segments(names, centers, shared)
    print("runs", len(runs), "views", sum(map(len, runs)))
    for i, a in enumerate(runs):
        edges = [
            (j, int(shared[np.ix_(a, b)].max()))
            for j, b in enumerate(runs[:i])
            if shared[np.ix_(a, b)].max() >= 30
        ]
        print(
            i,
            names[a[0]],
            len(a),
            centers[a].mean(0).round(3),
            np.ptp(centers[a], axis=0).round(3),
            edges[:10],
        )
    output.mkdir(exist_ok=True, parents=True)
    (output / "runs.json").write_text(
        json.dumps({"source": str(folder.resolve()), "names": names, "runs": runs})
    )
    np.savez_compressed(output / "support.npz", centers=centers, shared=shared)


def choose(names, runs, shared):
    links = np.zeros((len(runs), len(runs)), bool)
    for i, a in enumerate(runs):
        for j, b in enumerate(runs[:i]):
            overlap = shared[np.ix_(a, b)]
            links[i, j] = (
                overlap.max() >= 200 and min((overlap.max(axis=k) >= 75).sum() for k in (0, 1)) >= 3
            )
    count, labels = connected_components(links, directed=False)
    components = [[r for r, label in zip(runs, labels) if label == c] for c in range(count)]
    joined = [c for c in components if len({Path(names[r[0]]).parent for r in c}) >= 2]
    return max(joined, key=lambda c: sum(map(len, c)), default=[])


def selection(folder):
    data = json.loads((folder / "runs.json").read_text())
    shared = np.load(folder / "support.npz")["shared"]
    return data, choose(data["names"], data["runs"], shared)


def prepare(folder, images, metadata, out):
    import pycolmap as p

    data, runs = selection(folder)
    if not runs:
        raise ValueError("No supported multi-clip component")
    paths = {data["names"][i]: j for j, run in enumerate(runs) for i in run}
    r = p.Reconstruction(data["source"])
    for im in list(r.images.values()):
        if im.name not in paths:
            r.deregister_frame(im.frame_id)
    out.mkdir(exist_ok=True, parents=True)
    source = out / "selected"
    source.mkdir(exist_ok=True)
    r.write(source)
    disk = p.Reconstruction(source)
    print(disk.summary(), flush=True)
    if {im.name for im in disk.images.values()} != set(paths):
        raise ValueError("Expected separate COLMAP frames for each image")

    records = []
    index = {}
    for clip in sorted({Path(name).parent.name for name in paths}):
        frames = json.loads((metadata / f"part{int(clip) + 1}/frames/frames.json").read_text())[
            "frames"
        ]
        index.update({f"{clip}/{f['name']}": f for f in frames})
    for im in sorted(disk.images.values(), key=lambda im: im.name):
        f = index[im.name]
        clip = Path(im.name).parent.name
        records.append(
            {
                **f,
                "source_timestamp_s": f["timestamp_s"],
                "source_name": f["name"],
                "frame_id": f"p{int(clip) + 1}_{Path(im.name).stem}",
                "name": im.name,
                "geometry": True,
                "colmap_id": im.image_id,
                "camera_id": im.camera_id,
                "run": paths[im.name],
                "timestamp_s": int(clip) * 1e6 + f["timestamp_s"],
            }
        )
    (out / "frames.json").write_text(json.dumps(records, indent=2))
    converted = out / "undistorted"
    p.undistort_images(
        str(converted),
        str(source),
        str(images),
        undistort_options=p.UndistortCameraOptions(max_image_size=576),
        num_threads=5,
    )
    u = p.Reconstruction(converted / "sparse")
    for i, im in u.images.items():
        np.testing.assert_allclose(
            im.cam_from_world().matrix(), r.images[i].cam_from_world().matrix(), atol=1e-8
        )
    ids = {im.image_id: im.name.split("/")[0] for im in u.images.values()}
    shared = Counter()
    for pt in u.points3D.values():
        clips = {ids[e.image_id] for e in pt.track.elements}
        if len(clips) > 1:
            shared[",".join(sorted(clips))] += 1
    stats = {
        "snapshot": data["source"],
        "cross_clip_tracks_zero_based": shared,
        "counts": Counter(ids.values()),
        "runs": len(runs),
        "mean_error_px": disk.compute_mean_reprojection_error(),
        "points": disk.num_points3D(),
        "coordinate_frame": "Unchanged COLMAP world, arbitrary scale; timestamp_s uses clip*1e6 + source_timestamp_s",
    }
    print(stats, flush=True)
    (out / "selection.json").write_text(json.dumps(stats, indent=2))


def seed_from_training(out, scene):
    """Keep shared geometry but take initial colours only from training images."""
    import pycolmap

    from .sfm_scene import read_rgb

    model = pycolmap.Reconstruction(out / "undistorted/sparse")
    images = {im.name: im for im in model.images.values()}
    point_ids = np.array(list(model.points3D.keys()))
    rows = {key: i for i, key in enumerate(point_ids)}
    sums = np.zeros((len(rows), 3), np.float32)
    counts = np.zeros(len(rows), np.int32)
    for i in scene.train_indices:
        path = scene.image_paths[i]
        im = images[f"{path.parent.name}/{path.name}"]
        obs = im.get_observation_points2D()
        idx = np.fromiter((rows[pt.point3D_id] for pt in obs), np.int64)
        xy = np.array([pt.xy for pt in obs]).astype(int)
        rgb = read_rgb(path, 1)
        x, y = xy.T
        sums[idx] += rgb[y.clip(0, len(rgb) - 1), x.clip(0, rgb.shape[1] - 1)]
        counts[idx] += 1
    keep = counts >= 2
    scene.points = np.array([model.points3D[i].xyz for i in point_ids[keep]], np.float32)
    scene.colors = (sums[keep] / counts[keep, None] / 255).astype(np.float32)
    if not 0.01 < scene.colors.mean() < 1:
        raise ValueError("Unexpected seed colours")


def train(out, steps, *, scene=None, near=None, local_depth=None):
    import time

    import torch
    from gsplat.strategy import DefaultStrategy

    from .sfm_config import SfmRefinementConfig, SfmSplatConfig, SfmTrainingConfig
    from .sfm_training import ImageCache, initial_model, load_sfm_scene, render, scene_scale, ssim
    from .storage import export_ply, write_json

    torch.cuda.set_per_process_memory_fraction(0.60)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    if scene is None:
        scene = load_sfm_scene(out)
        seed_from_training(out, scene)
    config = SfmSplatConfig(
        training=SfmTrainingConfig(
            sh_degree=0, steps=steps, pose_refinement=False, appearance=False
        ),
        refinement=SfmRefinementConfig(initial_scale=0.35),
    )
    model = initial_model(scene, config, "cuda")
    radius = local_depth if local_depth is not None else scene_scale(scene)
    params = model.params
    rates = {
        "means": radius * 0.00008,
        "quats": 0.001,
        "scales": 0.005,
        "opacities": 0.025,
        "sh0": 0.005,
        "shn": 0.001,
    }
    opts = {k: torch.optim.Adam([params[k]], lr=v, eps=1e-15) for k, v in rates.items()}
    strategy = DefaultStrategy(
        refine_start_iter=200 if near else 600,
        refine_stop_iter=int(steps * 0.82),
        refine_every=100 if near else 200,
        reset_every=steps + 1,
        prune_opa=0.002,
        grow_grad2d=0.00018,
    )
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=radius)
    cache = ImageCache(scene, {1}, workers=5)
    meta = {
        "train": [scene.frame_ids[i] for i in scene.train_indices],
        "heldout": [scene.frame_ids[i] for i in scene.val_indices],
        "seeds": model.count,
        "steps": steps,
        "radius": radius,
        "near": near,
        "seed_rgb": "training views only",
    }
    write_json(out / "split.json", meta)
    print(
        "initial", model.count, radius, len(scene.train_indices), len(scene.val_indices), flush=True
    )

    start = time.monotonic()
    order = []
    for step in range(steps):
        if not order:
            order = list(rng.permutation(scene.train_indices))
        i = int(order.pop())
        cam = scene.cameras[i]
        target = cache.get(i, 1, "cuda")
        w, k = [
            torch.tensor(a, device="cuda", dtype=torch.float32)
            for a in (cam.world_to_camera, cam.intrinsics)
        ]
        rgb, _, _, info = render(
            model,
            w,
            k,
            cam.width,
            cam.height,
            0,
            "classic",
            near_plane=near[cam.frame_id] if near else 0.003 * radius,
        )
        strategy.step_pre_backward(params, opts, state, step, info)
        loss = (
            0.8 * (rgb - target).abs().mean()
            + 0.2 * (1 - ssim(rgb, target))
            + 0.006 * params["opacities"].sigmoid().mean()
        )
        loss.backward()
        opts["means"].param_groups[0]["lr"] = rates["means"] * 0.02 ** (step / steps)
        for opt in opts.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            params["scales"].clamp_(np.log(radius * 1e-6), np.log(radius * 0.012))
        if model.count < (180000 if near else 1150000):
            strategy.step_post_backward(params, opts, state, step, info)
        if step % 250 == 0:
            print(
                step,
                round(float(loss.detach()), 4),
                model.count,
                round(time.monotonic() - start, 1),
                torch.cuda.max_memory_reserved(),
                flush=True,
            )
        if (step + 1) % 3500 == 0 or step + 1 == steps:
            export_ply(out / "scene.ply", model, {**meta, "step": step + 1})
    print("finished", steps, time.monotonic() - start, flush=True)


def report(out):
    """Score held-out views, showing all runs with cuts instead of interpolating gaps."""
    import cv2
    import torch

    from .sfm_training import load_sfm_scene, render, ssim
    from .storage import load_ply, write_json

    torch.cuda.set_per_process_memory_fraction(0.60)
    scene = load_sfm_scene(out)
    model, _ = load_ply(out / "scene.ply", "cuda")
    split = json.loads((out / "split.json").read_text())
    held = set(split["heldout"])
    assert not held.intersection(split["train"]) and held == {
        scene.frame_ids[i] for i in scene.val_indices
    }
    meta = {f["frame_id"]: f for f in json.loads((out / "frames.json").read_text())}
    video = out / "paths.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 16, (504, 504))
    if not writer.isOpened():
        raise RuntimeError("MP4 encoder unavailable")
    rows = []
    cards = {}
    previous = None
    with torch.no_grad():
        for cam, path in zip(scene.cameras, scene.image_paths):
            fid = cam.frame_id
            run = meta[fid]["run"]
            clip = fid.split("_")[0]
            if previous != run:
                title = np.zeros((504, 504, 3), np.uint8)
                cv2.putText(
                    title,
                    f"{clip}  |  Registered run {run + 1}",
                    (32, 245),
                    0,
                    0.85,
                    (255, 255, 255),
                    2,
                )
                for _ in range(6):
                    writer.write(title)
                previous = run
            ref = cv2.imread(str(path))
            w, k = [
                torch.tensor(a, device="cuda", dtype=torch.float32)
                for a in (cam.world_to_camera, cam.intrinsics)
            ]
            pred, _, alpha, _ = render(
                model, w, k, cam.width, cam.height, 0, "classic", near_plane=0.003 * split["radius"]
            )
            pred = pred.clamp(0, 1)
            render_bgr = pred.mul(255).round().byte().cpu().numpy()[..., ::-1]
            panel = np.zeros((504, 504, 3), np.uint8)
            panel[56:] = cv2.resize(
                np.hstack([ref, render_bgr]), (504, 448), interpolation=cv2.INTER_AREA
            )
            label = "train"
            if fid in held:
                target = torch.tensor(cv2.cvtColor(ref, cv2.COLOR_BGR2RGB), device="cuda") / 255
                psnr = float(-10 * torch.log10((pred - target).square().mean().clamp_min(1e-12)))
                rows.append(
                    {
                        "clip": clip,
                        "frame_id": fid,
                        "run": run,
                        "psnr": psnr,
                        "ssim": float(ssim(pred, target)),
                        "coverage": float((alpha > 0.5).float().mean()),
                    }
                )
                label = f"held out   {psnr:.1f} dB"
                cards[fid] = panel
            cv2.putText(
                panel,
                f"{fid}   |   Run {run + 1}   |   {label}",
                (8, 20),
                0,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                panel,
                "Undistorted RGB                   Joint SH0 render",
                (8, 46),
                0,
                0.55,
                (100, 210, 240),
                1,
                cv2.LINE_AA,
            )
            writer.write(panel)
    writer.release()
    scores = {}
    for clip in sorted({row["clip"] for row in rows}):
        group = [row for row in rows if row["clip"] == clip]
        scores[clip] = {
            key: float(np.mean([r[key] for r in group])) for key in ("psnr", "ssim", "coverage")
        }
        scores[clip].update(
            heldout=len(group), train=sum(x.startswith(clip + "_") for x in split["train"])
        )
        # Include the weakest validation view plus samples spread over time.
        worst = min(group, key=lambda x: x["psnr"])
        picks = [r for r in group if r != worst]
        samples = [worst] + [
            picks[i] for i in np.linspace(0, len(picks) - 1, min(5, len(picks)), dtype=int)
        ]
        panels = [cards[x["frame_id"]] for x in samples]
        width = min(3, len(panels))
        while len(panels) % width:
            panels.append(np.zeros_like(panels[0]))
        sheet = np.vstack([np.hstack(panels[i : i + width]) for i in range(0, len(panels), width)])
        if not cv2.imwrite(str(out / f"{clip}.jpg"), sheet):
            raise OSError("Failed to write comparison sheet")
    write_json(out / "report.json", {"gaussians": model.count, "means": scores, "heldout": rows})
    print(scores, video.stat().st_size, flush=True)
    cap = cv2.VideoCapture(str(video))
    n = sum(1 for _ in iter(lambda: cap.read()[0], False))
    cap.release()
    assert (
        n == len(meta) + 6 * len({f["run"] for f in meta.values()})
        and video.stat().st_size < 45000000
    )
