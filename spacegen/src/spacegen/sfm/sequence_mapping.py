"""Combine per-clip COLMAP databases and map their verified tracks together."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _add_matches(database, image_a: int, image_b: int, matches: np.ndarray) -> None:
    """Union raw match rows where separate blocks contain the same pair."""
    if database.exists_matches(image_a, image_b):
        previous = database.read_matches(image_a, image_b)
        matches = np.unique(np.concatenate((previous, matches), axis=0), axis=0)
        database.delete_matches(image_a, image_b)
    database.write_matches(image_a, image_b, matches)


def _check_existing_database(
    parts: list[Path], database_path: Path, retrieval_pairs: list[dict]
) -> None:
    """Validate an interrupted run's database before safely resuming it."""
    import pycolmap

    with pycolmap.Database.open(database_path) as database:
        images_by_name = {image.name: image.image_id for image in database.read_all_images()}
        expected_names = set()
        for clip_index, part in enumerate(parts):
            source_path = part / "sfm" / "block_0" / "database" / "database.db"
            with pycolmap.Database.open(source_path) as source:
                for image in source.read_all_images():
                    name = f"{clip_index}/{image.name}"
                    expected_names.add(name)
                    target_id = images_by_name.get(name)
                    if target_id is None:
                        raise ValueError(f"existing database is missing {name}")
                    if len(source.read_keypoints(image.image_id)) != len(
                        database.read_keypoints(target_id)
                    ):
                        raise ValueError(f"existing database keypoint count differs for {name}")
        if expected_names != set(images_by_name):
            raise ValueError("existing database has a different image set; refusing to overwrite")

        for pair in retrieval_pairs:
            if not pair["accepted"]:
                continue
            first = images_by_name.get(f"{int(pair['a'])}/{pair['image_a']}")
            second = images_by_name.get(f"{int(pair['b'])}/{pair['image_b']}")
            if first is None or second is None:
                raise ValueError("existing database is missing an accepted retrieval image")
            expected = np.asarray(pair["matches"], dtype=np.uint32).reshape(-1, 2)
            if first > second:
                first, second = second, first
                expected = expected[:, ::-1]
            if not database.exists_matches(first, second):
                raise ValueError("existing database is missing accepted retrieval matches")
            present = {tuple(row) for row in database.read_matches(first, second).tolist()}
            if not all(tuple(row) in present for row in expected.tolist()):
                raise ValueError("existing database accepted retrieval matches do not match input")


def merge_clip_databases(
    parts: list[Path], destination: Path, retrieval_pairs: list[dict] | None = None
) -> Path:
    """Copy block_0 and block_1 features/matches into one database.

    Images are named ``<clip-index>/<original-name>``. Camera calibration is kept
    separate per clip and block; keypoint rows are copied without reordering.
    """
    import pycolmap

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing database: {destination}")
    pycolmap.Database.open(destination).close()
    target_images: dict[tuple[int, str], int] = {}
    with pycolmap.Database.open(destination) as target:
        for clip_index, part in enumerate(parts):
            for block in (0, 1):
                source_path = part / "sfm" / f"block_{block}" / "database" / "database.db"
                if not source_path.exists():
                    continue
                with pycolmap.Database.open(source_path) as source:
                    cameras = {c.camera_id: c for c in source.read_all_cameras()}
                    # Keep source cameras distinct. Calibration estimates differ slightly
                    # between clips/blocks, so sharing a camera would silently corrupt BA.
                    camera_map = {}
                    for camera in cameras.values():
                        copied = pycolmap.Camera(model=camera.model, width=camera.width,
                                                 height=camera.height, params=camera.params)
                        copied.has_prior_focal_length = True
                        copied.camera_id = target.write_camera(copied)
                        camera_map[camera.camera_id] = copied.camera_id
                    rig_map = {}
                    for rig in source.read_all_rigs():
                        source_camera_id = rig.ref_sensor_id.id
                        copied_rig = pycolmap.Rig({
                            "ref_sensor_id": {
                                "type": pycolmap.SensorType.CAMERA,
                                "id": camera_map[source_camera_id],
                            }
                        })
                        rig_map[rig.rig_id] = target.write_rig(copied_rig)
                    image_map = {}
                    for image in source.read_all_images():
                        source_image_id = image.image_id
                        key = (clip_index, image.name)
                        name = f"{clip_index}/{image.name}"
                        keypoints = source.read_keypoints(source_image_id)
                        if key not in target_images:
                            camera_id = camera_map[image.camera_id]
                            image_id = target.num_images() + 1
                            source_frame = source.read_frame(image.frame_id)
                            frame = pycolmap.Frame()
                            frame.mergedict({"rig_id": rig_map[source_frame.rig_id]})
                            frame.add_data_id(pycolmap.data_t(
                                pycolmap.sensor_t(pycolmap.SensorType.CAMERA, camera_id), image_id
                            ))
                            frame_id = target.write_frame(frame)
                            image = pycolmap.Image(
                                image_id=image_id,
                                camera_id=camera_id,
                                frame_id=frame_id,
                                name=name,
                            )
                            target.write_image(image, use_image_id=True)
                            target_images[key] = image.image_id
                            target.write_keypoints(image.image_id, keypoints)
                        elif not np.array_equal(
                            target.read_keypoints(target_images[key]), keypoints
                        ):
                            raise ValueError(f"Keypoints differ between blocks for {name}")
                        image_map[source_image_id] = target_images[key]
                    pair_ids, pair_matches = source.read_all_matches()
                    for pair_id, matches in zip(pair_ids, pair_matches, strict=True):
                        first, second = pycolmap.pair_id_to_image_pair(pair_id)
                        _add_matches(target, image_map[first], image_map[second], matches)
        for pair in retrieval_pairs or []:
            if not pair["accepted"]:
                continue
            clip_a, clip_b = int(pair["a"]), int(pair["b"])
            if min(clip_a, clip_b) < 0 or max(clip_a, clip_b) >= len(parts):
                raise ValueError("retrieval pair clip index is out of range")
            first = target_images.get((clip_a, pair["image_a"]))
            second = target_images.get((clip_b, pair["image_b"]))
            if first is None or second is None:
                raise ValueError(f"retrieval pair references unknown image: {pair}")
            first_count = len(target.read_keypoints(first))
            second_count = len(target.read_keypoints(second))
            matches = np.asarray(pair["matches"], dtype=np.uint32).reshape(-1, 2)
            if (len(matches) == 0 or matches[:, 0].max() >= first_count
                    or matches[:, 1].max() >= second_count):
                raise ValueError("retrieval match keypoint index is out of range")
            if first > second:
                first, second = second, first
                matches = matches[:, ::-1].copy()
            _add_matches(target, first, second, matches)
    return destination


def map_sequence(
    parts: list[Path], output: Path, threads: int = 8,
    retrieval_pairs: list[dict] | None = None,
    max_runtime_seconds: int = -1,
) -> list:
    """Merge databases, verify matches, then run incremental mapping."""
    import pycolmap

    database = output / "database.db"
    if database.exists():
        _check_existing_database(parts, database, retrieval_pairs or [])
    else:
        merge_clip_databases(parts, database, retrieval_pairs)
    images = output / "images"
    images.mkdir(parents=True, exist_ok=True)
    for clip_index, part in enumerate(parts):
        source = part / "frames" / "images"
        for image in source.iterdir():
            target = images / str(clip_index) / image.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.symlink_to(image.resolve())
    pairs = output / "pairs.txt"
    with pycolmap.Database.open(database) as db:
        ids = {im.image_id: im.name for im in db.read_all_images()}
        pair_ids, _ = db.read_all_matches()
    pairs_text = "".join(
        f"{ids[a]} {ids[b]}\n"
        for p in pair_ids
        for a, b in [pycolmap.pair_id_to_image_pair(p)]
    )
    if pairs.exists():
        if pairs.read_text() != pairs_text:
            raise ValueError(f"existing pair list does not match database: {pairs}")
    else:
        pairs.write_text(pairs_text)
    options = pycolmap.TwoViewGeometryOptions()
    options.min_num_inliers = 30
    # COLMAP disallows parallel RANSAC within its already-parallel pair verifier.
    options.ransac.num_threads = 1
    pycolmap.verify_matches(database, pairs, options)
    mapping_options = pycolmap.IncrementalPipelineOptions()
    mapping_options.num_threads = threads
    mapping_options.ba_global_function_tolerance = 1e-6
    mapping_options.ba_refine_focal_length = False
    mapping_options.ba_refine_extra_params = False
    mapping_options.mapper.abs_pose_refine_focal_length = False
    mapping_options.mapper.abs_pose_refine_extra_params = False
    with pycolmap.Database.open(database) as db:
        mapping_options.constant_cameras = {camera.camera_id for camera in db.read_all_cameras()}
    mapping_options.mapper.constant_cameras = mapping_options.constant_cameras
    mapping_options.max_runtime_seconds = max_runtime_seconds
    mapping_options.snapshot_path = str(output / "snapshots")
    Path(mapping_options.snapshot_path).mkdir(parents=True, exist_ok=True)
    mapping_options.snapshot_frames_freq = 50
    sparse = output / "sparse"
    sparse.mkdir(parents=True, exist_ok=True)
    models = pycolmap.incremental_mapping(database, images, sparse, mapping_options)
    ordered = sorted(models.values(), key=lambda model: model.num_reg_images(), reverse=True)
    diagnostics = []
    for index, model in enumerate(ordered):
        model_dir = sparse / str(index)
        model_dir.mkdir(parents=True, exist_ok=True)
        model.write(model_dir)
        images_by_name = sorted(
            (image for image in model.images.values() if image.has_pose),
            key=lambda image: image.name,
        )
        centres = np.array([image.projection_center() for image in images_by_name])
        np.savetxt(output / f"trajectory_{index}.csv", centres, delimiter=",")
        errors = [point.error for point in model.points3D.values()]
        diagnostics.append({
            "registered": len(images_by_name),
            "points": model.num_points3D(),
            "mean_reprojection_px": float(np.mean(errors)) if errors else None,
            "camera_centres_min": centres.min(axis=0).tolist() if len(centres) else None,
            "camera_centres_max": centres.max(axis=0).tolist() if len(centres) else None,
        })
        if len(centres):
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            figure, axis = plt.subplots(figsize=(9, 7))
            axis.plot(centres[:, 0], centres[:, 2], "-", linewidth=0.8)
            axis.scatter(centres[0, 0], centres[0, 2], c="green", label="start")
            axis.scatter(centres[-1, 0], centres[-1, 2], c="red", label="end")
            axis.set_xlabel("World X")
            axis.set_ylabel("World Z")
            axis.set_title("Camera trajectory (top view)")
            axis.axis("equal")
            axis.legend()
            figure.tight_layout()
            figure.savefig(output / f"trajectory_{index}.png", dpi=150)
            plt.close(figure)
    report = {"clips": [str(part) for part in parts],
              "components": [model.num_reg_images() for model in ordered],
              "threads": threads,
              "models": diagnostics,
              "accepted_retrieval_pairs": sum(bool(p["accepted"]) for p in retrieval_pairs or [])}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return ordered


def load_retrieval_pairs(path: Path) -> list[dict]:
    """Load optional cross-clip retrieval match records."""
    records = json.loads(path.read_text())
    if not isinstance(records, list):
        raise ValueError("pairs JSON must contain a list")
    for record in records:
        if not {"a", "b", "image_a", "image_b", "matches", "accepted"} <= record.keys():
            raise ValueError("each pair needs clip IDs, image names, matches, and accepted")
        if not record["matches"]:
            if record["accepted"]:
                raise ValueError("accepted retrieval pairs must contain at least one match")
            continue
        matches = np.asarray(record["matches"])
        if matches.ndim != 2 or matches.shape[1] != 2:
            raise ValueError("matches must be pairs of keypoint indices")
        if not isinstance(record["accepted"], bool):
            raise ValueError("accepted must be a boolean")
    return records
