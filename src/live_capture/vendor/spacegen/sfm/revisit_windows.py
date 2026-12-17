"""Independent, fixed-intrinsics maps. Window bounds are half-open manifest positions."""

import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pycolmap as pc

OVERLAP = 45
FIRST = 130
TARGET = 150


def block_ranges(count: int) -> list[tuple[int, int]]:
    """Keep the first window fixed and distribute the remaining views evenly."""
    if count < 1:
        raise ValueError("Empty clip")
    if count <= TARGET:
        return [(0, count)]

    remaining = math.ceil((count - OVERLAP) / (TARGET - OVERLAP)) - 1
    step, extra = divmod(count - FIRST, remaining)
    ranges = [(0, FIRST)]
    for i in range(remaining):
        end = ranges[-1][1]
        ranges.append((end - OVERLAP, end + step + (i < extra)))
    return ranges


def read_frames(directory: Path) -> list[dict]:
    path = directory / "frames.json"
    manifest = json.loads(path.read_text())
    frames = manifest.get("frames") if isinstance(manifest, dict) else None
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{path}: expected nonempty frames list")

    seen = set()
    previous = -math.inf
    last_index = -1
    indexed = any(isinstance(row, dict) and "index" in row for row in frames)
    for i, frame in enumerate(frames):
        if not isinstance(frame, dict) or frame.get("position", i) != i:
            raise ValueError(f"{path}: invalid frame at position {i}")
        name = frame.get("name")
        if not isinstance(name, str) or Path(name).name != name or not name or name in seen:
            raise ValueError(f"{path}: invalid or duplicate name at position {i}")
        seen.add(name)

        if indexed:
            index = frame.get("index")
            if type(index) is not int or index <= last_index:
                raise ValueError(f"{path}: expected increasing frame index at {name}")
            last_index = index
        timestamp = frame.get("timestamp_s")
        if (
            type(timestamp) not in (int, float)
            or not math.isfinite(timestamp)
            or timestamp < 0
            or timestamp <= previous
        ):
            raise ValueError(f"{path}: expected finite increasing timestamp_s at {name}")
        previous = timestamp
        image = directory / "images" / name
        if not image.is_file():
            raise FileNotFoundError(image)
    return frames


def _open(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def database_coverage(path: Path, names: list[str]) -> tuple[int, int, int]:
    """Legacy plan scores count all two_view_geometries rows, even zero-inlier rows."""
    with _open(path) as db:
        ids = {name: i for i, name in db.execute("SELECT image_id, name FROM images")}
        graph = {ids[name]: set() for name in names if name in ids}
        if len(graph) != len(names):
            return len(graph), 0, 0
        for (pair,) in db.execute("SELECT pair_id FROM two_view_geometries"):
            a, b = pc.pair_id_to_image_pair(pair)
            if a in graph and b in graph:
                graph[a].add(b)
                graph[b].add(a)

    unseen = set(graph)
    largest = 0
    while unseen:
        size = 0
        pending = [unseen.pop()]
        while pending:
            size += 1
            neighbors = graph[pending.pop()] & unseen
            unseen -= neighbors
            pending.extend(neighbors)
        largest = max(size, largest)
    return sum(map(bool, graph.values())), largest, sum(map(len, graph.values())) // 2


def _minimum(views):
    return max(30, int(0.6 * views))


def make_plan(root: Path) -> tuple[list[dict], dict[str, list[dict]]]:
    parts = sorted(
        (
            p
            for p in root.resolve().glob("part*")
            if p.is_dir() and re.fullmatch(r"part[1-9]\d*", p.name)
        ),
        key=lambda p: int(p.name[4:]),
    )
    if not parts:
        raise FileNotFoundError(f"No partN directories under {root}")

    plan, manifests = [], {}
    for part in parts:
        clip = "p" + part.name[4:]
        frames = read_frames(part / "frames")
        manifests[clip] = frames
        databases = sorted(
            part.glob("sfm/block_*/database/database.db"),
            key=lambda p: (len(p.parents[1].name), str(p)),
        )
        if not databases:
            raise FileNotFoundError(f"No cached block databases for {part}")

        for i, (start, end) in enumerate(block_ranges(len(frames))):
            name = f"{clip}_{i:03d}"
            names = [frame["name"] for frame in frames[start:end]]
            scores = [(database_coverage(db, names), db) for db in databases]
            scores.sort(key=lambda item: item[0], reverse=True)
            viable = [db for score, db in scores if score[1] >= _minimum(len(names))]
            if not viable:
                raise ValueError(f"{name}: insufficient connected views: {scores}")
            plan.append(
                dict(
                    name=name,
                    clip=clip,
                    start=start,
                    end=end,
                    views=len(names),
                    shared_with_previous=OVERLAP if i else 0,
                    database=str(viable[0]),
                    database_preflight=[
                        dict(path=str(db), connected_views=c, largest_component=n, verified_pairs=p)
                        for (c, n, p), db in scores
                    ],
                )
            )
    return plan, manifests


def mapping_options(names, threads):
    options = pc.GlobalPipelineOptions(image_names=names, num_threads=threads, random_seed=0)
    mapper = options.mapper
    mapper.num_threads = threads
    mapper.random_seed = mapper.global_positioning.random_seed = 0
    mapper.global_positioning.use_gpu = False
    mapper.global_positioning.gpu_index = "-1"
    ba = mapper.bundle_adjustment
    ba.refine_focal_length = ba.refine_extra_params = ba.refine_principal_point = False
    ba.ceres.use_gpu = False
    ba.ceres.gpu_index = "-1"
    ba.ceres.solver_options.num_threads = threads
    return options


def _map(database, images, names, threads, work):
    # PyCOLMAP can migrate a database on open. Keep the cached inputs read-only.
    local = work / "database.db"
    with _open(database) as source, closing(sqlite3.connect(local)) as destination:
        source.backup(destination)
    with pc.Database.open(local) as db:
        params = {cam.camera_id: cam.params.tolist() for cam in db.read_all_cameras()}

    models = pc.global_mapping(local, images, work / "mapping", mapping_options(names, threads))
    if not models:
        raise RuntimeError("No reconstruction")
    model = max(models.values(), key=lambda m: m.num_reg_images())
    registered = {im.name for im in model.images.values() if im.has_pose}
    error = model.compute_mean_reprojection_error()
    if not registered.issubset(names) or len(registered) < _minimum(len(names)):
        raise RuntimeError(f"Invalid registration coverage: {len(registered)}/{len(names)}")
    if len(model.points3D) < 100 or not 0 <= error < 3:
        raise RuntimeError(f"Suspicious points={len(model.points3D)}, reprojection={error}")
    if any(params.get(i) != cam.params.tolist() for i, cam in model.cameras.items()):
        raise RuntimeError("Camera intrinsics changed")
    if not any(any(point.color) for point in model.points3D.values()):
        raise RuntimeError("No colored points")

    return model, dict(
        database=str(database),
        registered=len(registered),
        requested=len(names),
        components=sorted((m.num_reg_images() for m in models.values()), reverse=True),
        points3D=len(model.points3D),
        mean_reprojection_error_px=error,
        intrinsics_fixed=True,
        cpu_only=True,
    )


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _solve(entry, frames, images, target, threads):
    names = [frame["name"] for frame in frames]
    started = perf_counter()
    failures = []
    for candidate in entry["database_preflight"]:
        if candidate["largest_component"] < _minimum(len(names)):
            continue
        with TemporaryDirectory(dir=target.parent) as temp:
            work = Path(temp)
            try:
                model, stats = _map(Path(candidate["path"]), images, names, threads, work)
            except RuntimeError as exc:
                failures.append(f"{candidate['path']}: {exc}")
                continue

            # Readers glob model directories without checking READY. Publish as a unit.
            block = work / "block"
            (block / "model").mkdir(parents=True)
            model.write(block / "model")
            (block / "images").symlink_to(images, target_is_directory=True)
            result = {key: entry[key] for key in ("name", "start", "end")}
            result.update(stats, wall_seconds=perf_counter() - started, threads=threads)
            _write(block / "READY", result)
            block.rename(target)
            return result
    raise RuntimeError(f"{target.name}: mapping failed: {failures}")


def build_windows(root: Path, out: Path, only=None, plan_only=False, threads=8):
    plan, manifests = make_plan(root)
    names = [row["name"] for row in plan]
    selected = set(names if only is None else only)
    if unknown := selected.difference(names):
        raise ValueError(f"Unknown windows: {sorted(unknown)}")

    out.mkdir(parents=True, exist_ok=True)
    blocks = out / "blocks"
    files = {"plan.json": names, "block_plan.json": plan, "manifests.json": manifests}
    for filename, data in files.items():
        path = out / filename
        if path.exists() and json.loads(path.read_text()) != data:
            raise ValueError(f"Incompatible {path}; use a fresh output directory")
        if not path.exists() and blocks.exists() and any(blocks.iterdir()):
            raise ValueError(f"Missing {path} for existing maps; use a fresh output directory")
    for filename, data in files.items():
        if not (out / filename).exists():
            _write(out / filename, data)
    print(f"Planned {len(plan)} windows in {out}", flush=True)
    if plan_only:
        return

    blocks.mkdir(exist_ok=True)
    for entry in plan:
        name, clip = entry["name"], entry["clip"]
        if name not in selected:
            continue
        target = blocks / name
        if target.exists():
            raise FileExistsError(f"{target} exists; select unmapped windows with --only")
        frames = manifests[clip][entry["start"] : entry["end"]]
        images = root.resolve() / f"part{clip[1:]}/frames/images"
        result = _solve(entry, frames, images, target, threads)
        print(f"READY {name}: {result}", flush=True)
