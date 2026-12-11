"""Train whole-scene 3DGS from a prepared New Home handoff, without changing inputs.

Use the planes spacegen checkout and its shared environment. The handoff is the
full-sfm-3dgs dataset contract: manifest.json has grid [H,W] and one frame row
per registered SfM image (id, split, status); priors/<id>.npz contains bool
mask and wp2_stereo, plus depth, wp2_depth and wp2_confidence, all on the DA2
grid. Depths are camera-axis Z in this SfM's units. mask/depth are aligned
SILICA; WP2 depth must prefer raw MVSA to aligned DA2, with confidence 0 for
unknowns. Invalid masked SILICA receives zero weight, not WP2. Input images
are the original undistorted SfM images, never the adapter's grayed images.
Each training manifest row must include source_camera_sha256: SHA-256 of
json.dumps(camera.to_dict(), sort_keys=True, separators=(',', ':'),
allow_nan=False).encode('utf-8'), using the original unresized SfM camera.

Run --validate-only first. Training requires an explicit UTC --not-before
deadline agreed by the orchestrator (at least two hours after its request).
No inference, rendering, training or CUDA access occurs during validation.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "mirror-seg-n-depth"
PLANES = Path("/home/utkarsh/r2-wt/planes/spacegen/src").resolve()
sys.path.insert(0, str(ROOT / "splat-adapter"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def camera_fingerprint(camera):
    record = json.dumps(camera.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(record.encode("utf-8")).hexdigest()


def check_camera_provenance(manifest, solution, train):
    rows = {row["id"]: row for row in manifest["frames"]}
    for index in train:
        stem = solution.image_paths[index].stem
        actual = rows[stem].get("source_camera_sha256")
        if not actual:
            raise ValueError(f"{stem}: missing source_camera_sha256 in target manifest")
        if actual != camera_fingerprint(solution.cameras[index]):
            raise ValueError(f"{stem}: target source camera fingerprint mismatch")


def check_source_binding(manifest, run, solution, scene):
    spec = importlib.util.spec_from_file_location("new_home_prepare_targets", Path(__file__).with_name("prepare_targets.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected = manifest.get("source_binding")
    if not isinstance(expected, dict) or not expected.get("sha256"):
        raise ValueError("target manifest missing source_binding")
    if module.run_fingerprint(run, solution, scene) != expected:
        raise ValueError("target source_binding mismatch: source SfM, cameras, RGB or scene changed")


def visible_support(cameras, points, surfaces, device):
    """Match partition.visibility_owner's visibility and occlusion test, in chunks."""
    import torch
    import torch.nn.functional as F
    from spacegen.partition import OCCLUSION_MARGIN

    supported = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), 50000):
        chunk = torch.as_tensor(points[start:start + 50000], dtype=torch.float32, device=device)
        seen = torch.zeros(len(chunk), dtype=torch.bool, device=device)
        for index, camera in enumerate(cameras):
            transform = torch.as_tensor(camera.world_to_camera.copy(), dtype=torch.float32, device=device)
            intrinsics = torch.as_tensor(camera.intrinsics.copy(), dtype=torch.float32, device=device)
            local = chunk @ transform[:3, :3].T + transform[:3, 3]
            z = local[:, 2]
            pixels = (local @ intrinsics.T)[:, :2] / z.clamp_min(1e-6)[:, None]
            size = torch.tensor([camera.width, camera.height], dtype=torch.float32, device=device)
            visible = (z > 0) & (pixels >= 0).all(-1) & (pixels < size).all(-1)
            grid = ((pixels + 0.5) / size * 2 - 1)[None, None]
            surface = F.grid_sample(surfaces[index:index + 1, None], grid,
                                    mode="nearest", align_corners=False)[0, 0, 0]
            seen |= visible & ((surface <= 0) | (z * surface <= OCCLUSION_MARGIN))
        supported[start:start + len(chunk)] = seen.cpu().numpy()
    return supported


def merge_adapters(surface_maps, visibility_owner, train):
    """Partition's merge sees only training cameras and their aligned prior maps."""
    indices = list(train)

    def train_surfaces(depth_dir, paths, cameras, device, long_side=128):
        result = surface_maps(depth_dir, [paths[i] for i in indices],
                              [cameras[i] for i in indices], device, long_side=long_side)
        if result is None:
            raise ValueError("occlusion-aware merge requires training depth surfaces")
        return result

    block = 0

    def train_owner(cameras, labels, points, device, surfaces=None):
        nonlocal block
        if surfaces is None or len(surfaces) != len(indices):
            raise ValueError("missing or misaligned training surface maps")
        selected = [cameras[i] for i in indices]
        count = int(labels[indices].max()) + 1
        if block >= count:
            raise RuntimeError("unexpected partition visibility call order")
        owners = visibility_owner(selected, labels[indices], points, device, surfaces)
        owners[~visible_support(selected, points, surfaces, device)] = block
        block += 1
        return owners

    return train_surfaces, train_owner


def load_selection():
    path = ROOT / "full-sfm-3dgs" / "train_3dgs.py"
    spec = importlib.util.spec_from_file_location("new_home_selection", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.select_solution


def check_priors(run, dataset, solution, train, grid):
    if len(grid) != 2 or any(not isinstance(x, int) or x < 1 for x in grid):
        raise ValueError("manifest grid must be positive [height, width]")
    insufficient = []
    for index in train:
        stem = solution.image_paths[index].stem
        mono = np.load(run / "depth" / (stem + ".npy"), mmap_mode="r", allow_pickle=False)
        if mono.shape != tuple(grid):
            raise ValueError(f"{stem}: DA2 grid mismatch")
        with np.load(dataset / "priors" / (stem + ".npz"), allow_pickle=False) as p:
            for key in ("mask", "depth", "wp2_depth", "wp2_confidence", "wp2_stereo"):
                if p[key].shape != tuple(grid):
                    raise ValueError(f"{stem}: {key} grid mismatch")
            if p["mask"].dtype != np.bool_ or p["wp2_stereo"].dtype != np.bool_:
                raise ValueError(f"{stem}: masks must be boolean")
            confidence = p["wp2_confidence"]
            if not np.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
                raise ValueError(f"{stem}: invalid WP2 confidence")
            valid = np.isfinite(p["depth"]) & (p["depth"] > 0) & p["mask"]
            valid |= (~p["mask"] & np.isfinite(p["wp2_depth"]) & (p["wp2_depth"] > 0)
                      & (confidence > 0))
            count = int(valid.sum())
            if count < 64:
                insufficient.append(f"{stem}: {count}")
        if not solution.image_paths[index].is_file():
            raise FileNotFoundError(solution.image_paths[index])
    if insufficient:
        raise ValueError("fewer than 64 usable prior pixels (trainer skips depth loss): "
                         + ", ".join(insufficient))


def deadline(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("--not-before requires a timezone")
    return parsed.astimezone(timezone.utc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="prepared SfM run with frames, sfm, depth and scene_frame.json")
    parser.add_argument("--dataset", type=Path, required=True, help="target preparation dataset")
    parser.add_argument("--output", type=Path, required=True, help="new dedicated output directory")
    parser.add_argument("--not-before", required=True, help="UTC ISO-8601 deadline at least 2h after request")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--mode", choices=("blocks", "single"), default="blocks")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--joint-steps", type=int, default=10000)
    parser.add_argument("--block-images", type=int, default=200)
    parser.add_argument("--max-gaussians", type=int, default=800000)
    parser.add_argument("--long-side", type=int, default=512)
    args = parser.parse_args()
    not_before = deadline(args.not_before)
    if not args.validate_only and datetime.now(timezone.utc) < not_before:
        raise RuntimeError(f"training prohibited before {not_before.isoformat()}")
    if min(args.steps, args.joint_steps, args.block_images, args.max_gaussians, args.long_side) <= 0:
        parser.error("all numeric options must be positive")
    run, dataset, output = (p.resolve() for p in (args.run, args.dataset, args.output))
    if output.exists() or any(p == output or p.is_relative_to(output) or output.is_relative_to(p)
                              for p in (run, dataset)):
        raise ValueError("output must be new and disjoint from both input directories")

    import spacegen
    if not Path(spacegen.__file__).resolve().is_relative_to(PLANES):
        raise RuntimeError(f"wrong spacegen checkout: {spacegen.__file__}; expected {PLANES}")
    from spacegen.config import PipelineConfig
    from spacegen.scene_frame import SceneFrame
    from spacegen.sfm.solve import load_solution

    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    original = load_solution(run / "sfm", run / "frames", min_points=0, admission_policy="all_registered")
    # The common selector verifies every registered frame and restricts seeds to
    # tracks observed by at least two training cameras. It also checks that the
    # preparation provided images, but these images are deliberately not used.
    solution, train, val = load_selection()(original, manifest["frames"], dataset)
    check_camera_provenance(manifest, solution, train)
    check_priors(run, dataset, solution, train, manifest["grid"])
    frame = SceneFrame.load(run / "scene_frame.json")
    check_source_binding(manifest, run, original, frame)
    if (not np.isfinite(frame.rotation).all() or not np.isfinite(frame.origin).all()
            or not np.isfinite(frame.camera_height) or frame.camera_height <= 0
            or not np.allclose(frame.rotation @ frame.rotation.T, np.eye(3), atol=1e-4)):
        raise ValueError("invalid scene frame")
    config = PipelineConfig().replace(
        splat=dict(steps=args.steps, max_long_side=args.long_side, max_gaussians=args.max_gaussians,
                   pose_refinement=False, appearance=False, planar_prior=False, depth_fusion=True,
                   normal_prior_weight=0, mvs_seed_points=0, gap_seed_points=0,
                   reflections=False, transient_views=0, refine_stop=min(25000, max(500, args.steps - 1))),
        partition=dict(max_images_per_block=args.block_images, finetune_steps=args.joint_steps,
                       occlusion_merge=True))
    if len(solution.points) > args.max_gaussians and args.mode == "single":
        raise ValueError("SfM seeds exceed single-model Gaussian cap")
    # x_aligned = matrix @ [x_world, 1], in camera-height units; no assumed metres.
    matrix = np.eye(4)
    matrix[:3, :3] = frame.rotation / frame.camera_height
    matrix[:3, 3] = -matrix[:3, :3] @ frame.origin
    report = dict(run=str(run), dataset=str(dataset), output=str(output),
                  manifest_sha256=sha256(manifest_path), scene_frame_sha256=sha256(run / "scene_frame.json"),
                  up_world=frame.up.tolist(), world_to_aligned=matrix.tolist(),
                  aligned_to_world=np.linalg.inv(matrix).tolist(),
                  camera_height_world=frame.camera_height, metres_per_unit_estimate=frame.metres_per_unit,
                  train=[solution.image_paths[i].stem for i in train],
                  holdout=[solution.image_paths[i].stem for i in val],
                  mode=args.mode, config=asdict(config), not_before=not_before.isoformat(),
                  limitations=["Held-out poses participated in SfM; this is not independent geometry.",
                               "Unknown novel views are not ground truth; no inpainting is performed.",
                               "Normal prior disabled: invalid SILICA pixels can corrupt neighboring normal stencils; depth prior remains enabled.",
                               "Scale is estimated, not exact; CUDA results may be nondeterministic.",
                               "Partition merge and joint refinement may exceed 16 GB; no GPU test was run."])
    print(json.dumps(report, indent=2), flush=True)
    if args.validate_only:
        return

    import torch
    from cached_gsplat import ensure_extension
    from prior_override import prior_class
    from spacegen.splat import train as trainer
    import spacegen.partition as partition

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    report["gsplat_extension"] = ensure_extension()
    report["cuda_device"] = torch.cuda.get_device_name(0)
    output.mkdir(parents=True, exist_ok=False)
    (output / "experiment.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "scene_frame.json").write_text((run / "scene_frame.json").read_text())
    old_priors, old_owner, old_surfaces = trainer.Priors, partition.visibility_owner, partition.surface_maps
    trainer.Priors = prior_class(old_priors, dataset / "priors")
    # surface_maps dynamically imports trainer.Priors; only train paths are passed,
    # so the override never requests held-out NPZ files.
    partition.surface_maps, partition.visibility_owner = merge_adapters(old_surfaces, old_owner, train)
    try:
        if args.mode == "blocks":
            partition.train_in_blocks(solution, output, config, run / "depth", train, val,
                                      "cuda:0", print)
        else:
            trainer.train_splat(solution.cameras, solution.image_paths, solution.points, solution.colors,
                                output / "splat", config.splat, depth_dir=run / "depth",
                                train_indices=train, val_indices=val, device="cuda:0", log=print)
    finally:
        trainer.Priors, partition.visibility_owner, partition.surface_maps = old_priors, old_owner, old_surfaces


if __name__ == "__main__":
    main()
