"""Exhaustive SIFT matching, then independent and supplied-pose triangulation.

The supplied-pose model uses MuSHRoom OpenGL camera-to-world poses transformed to
OpenCV axes, fixed published intrinsics, and triangulates real COLMAP feature
matches. It does not read depth, reference mesh, or dataset reconstruction points.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pycolmap
from paths import configured, require_absent
from scipy.spatial.transform import Rotation

DATA = configured("EVAL_DATA")
ROOT = configured("EVAL_OUT")
OUT = ROOT / "pose_conditioned"


def main():
    require_absent(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    db = OUT / "database.db"
    if not db.exists():
        shutil.copy2(ROOT / "sfm/database.db", db)
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = 6
    print("Exhaustive matching of 391 images", flush=True)
    pycolmap.match_exhaustive(str(db), matching_options=matching, device=pycolmap.Device.cpu)

    independent = OUT / "independent_exhaustive"
    independent.mkdir(exist_ok=True)
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = 6
    options.ba_refine_focal_length = False
    options.ba_refine_extra_params = False
    options.max_num_models = 5
    options.max_runtime_seconds = 900
    models = pycolmap.incremental_mapping(str(db), str(DATA / "images"), str(independent), options)
    for index, model in models.items():
        print("INDEPENDENT", index, model.summary(), flush=True)

    info = json.loads((DATA / "transformations_colmap.json").read_text())
    with pycolmap.Database.open(db) as database:
        image_ids = {im.name: im.image_id for im in database.read_all_images()}
        cameras = database.read_all_cameras()
    assert len(cameras) == 1
    camera = cameras[0]
    assert camera.model.name == "PINHOLE"
    known = OUT / "known_input"
    known.mkdir(exist_ok=True)
    params = " ".join(map(str, camera.params))
    (known / "cameras.txt").write_text(
        f"{camera.camera_id} PINHOLE {camera.width} {camera.height} {params}\n"
    )
    rows = []
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    for frame in info["frames"]:
        name = Path(frame["file_path"]).name
        c2w = np.array(frame["transform_matrix"]) @ flip
        assert np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=1e-5)
        w2c = np.linalg.inv(c2w)
        xyzw = Rotation.from_matrix(w2c[:3, :3]).as_quat()
        q = xyzw[[3, 0, 1, 2]]
        values = " ".join(map(str, [*q, *w2c[:3, 3]]))
        rows.append(f"{image_ids[name]} {values} {camera.camera_id} {name}\n\n")
    (known / "images.txt").write_text("".join(rows))
    (known / "points3D.txt").write_text("")
    reconstruction = pycolmap.Reconstruction(known)
    print("KNOWN INPUT", reconstruction.summary(), flush=True)
    target = OUT / "triangulated"
    target.mkdir(exist_ok=True)
    triangulation = pycolmap.IncrementalPipelineOptions()
    triangulation.num_threads = 6
    triangulation.ba_refine_focal_length = False
    triangulation.ba_refine_extra_params = False
    triangulation.triangulation.min_angle = 0.8
    result = pycolmap.triangulate_points(
        reconstruction,
        str(db),
        str(DATA / "images"),
        str(target),
        options=triangulation,
        refine_intrinsics=False,
    )
    print("POSE-CONDITIONED", result.summary(), flush=True)


if __name__ == "__main__":
    main()
