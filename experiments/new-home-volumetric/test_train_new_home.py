import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("new_home", Path(__file__).with_name("train_new_home.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_deadline_requires_timezone():
    assert module.deadline("2030-01-01T00:00:00Z").utcoffset().total_seconds() == 0
    with pytest.raises(ValueError):
        module.deadline("2030-01-01T00:00:00")


def test_prior_validation(tmp_path):
    run, dataset = tmp_path / "run", tmp_path / "dataset"
    (run / "depth").mkdir(parents=True)
    (dataset / "priors").mkdir(parents=True)
    image = run / "one.png"
    image.touch()
    np.save(run / "depth" / "one.npy", np.ones((8, 8)))
    arrays = dict(mask=np.zeros((8, 8), bool), depth=np.ones((8, 8)),
                  wp2_depth=np.ones((8, 8)), wp2_confidence=np.ones((8, 8)),
                  wp2_stereo=np.zeros((8, 8), bool))
    path = dataset / "priors" / "one.npz"
    np.savez(path, **arrays)
    solution = SimpleNamespace(image_paths=[image])
    module.check_priors(run, dataset, solution, [0], [8, 8])
    arrays["wp2_confidence"][0, 0] = 0
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="one: 63"):
        module.check_priors(run, dataset, solution, [0], [8, 8])
    arrays["wp2_confidence"][0, 0] = 2
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="confidence"):
        module.check_priors(run, dataset, solution, [0], [8, 8])


def test_camera_fingerprint_must_match():
    from spacegen.contracts import Camera

    camera = Camera("one", 10, 10, np.eye(3), np.eye(4))
    solution = SimpleNamespace(image_paths=[Path("one.jpg")], cameras=[camera])
    row = {"id": "one", "source_camera_sha256": module.camera_fingerprint(camera)}
    module.check_camera_provenance({"frames": [row]}, solution, [0])
    row["source_camera_sha256"] = "wrong"
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        module.check_camera_provenance({"frames": [row]}, solution, [0])
    del row["source_camera_sha256"]
    with pytest.raises(ValueError, match="missing"):
        module.check_camera_provenance({"frames": [row]}, solution, [0])


def test_occlusion_merge_uses_train_maps_and_excludes_holdout():
    import torch
    from spacegen.contracts import Camera
    from spacegen.partition import visibility_owner

    k = np.array([[1., 0, 1], [0, 1, 1], [0, 0, 1]])
    cameras = [Camera(str(i), 3, 3, k, np.eye(4)) for i in range(3)]
    labels = np.array([0, 1, 1])
    points = np.array([[0., 0., 2.]])
    # Training cameras are 0 and 2. Camera 0 sees a wall at z=1;
    # camera 2 sees through to z=3. Held-out camera 1 must not vote.
    maps = torch.tensor([[[1.]], [[1 / 3]]])
    def make_maps(depth, paths, selected, device, long_side=128):
        assert paths == [Path("0"), Path("2")]
        assert selected == [cameras[0], cameras[2]]
        return maps

    surfaces, owner = module.merge_adapters(make_maps, visibility_owner, [0, 2])
    prepared = surfaces(None, list(map(Path, ["0", "1", "2"])), cameras, "cpu")
    assert owner(cameras, labels, points, "cpu", prepared).tolist() == [1]
    # An unsupported point from the next source block stays in that block,
    # rather than being assigned to block zero by argmax of all-zero votes.
    assert owner(cameras, labels, np.array([[0., 0., -1.]]), "cpu", prepared).tolist() == [1]
    # Without occlusion both identical cameras tie and block 0 wins.
    assert visibility_owner([cameras[0], cameras[2]], labels[[0, 2]], points, "cpu").tolist() == [0]
    with pytest.raises(ValueError, match="misaligned"):
        owner(cameras, labels, points, "cpu", torch.zeros((3, 1, 1)))


def test_source_binding_rejects_changed_rgb(tmp_path):
    from spacegen.contracts import Camera

    (tmp_path / "sfm").mkdir()
    (tmp_path / "sfm" / "model.bin").write_bytes(b"model")
    (tmp_path / "scene_frame.json").write_text("{}")
    image = tmp_path / "image.jpg"
    image.write_bytes(b"original")
    camera = Camera("one", 10, 10, np.eye(3), np.eye(4))
    solution = SimpleNamespace(cameras=[camera], image_paths=[image])
    scene = SimpleNamespace(metres_per_unit=1.0)
    spec = importlib.util.spec_from_file_location("prepare", Path(__file__).with_name("prepare_targets.py"))
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    manifest = {"source_binding": prepare.run_fingerprint(tmp_path, solution, scene)}
    module.check_source_binding(manifest, tmp_path, solution, scene)
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source_binding mismatch"):
        module.check_source_binding(manifest, tmp_path, solution, scene)
