"""Replay one historical DA3 reference and compare its raw network output."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

wp2 = Path(os.environ["WP2_ROOT"])
runs = Path(os.environ["SPACEGEN_RUNS"])
output = Path(os.environ["SMOKE_OUT"])
snapshot = Path(os.environ["DA3_SNAPSHOT"])
scene = os.environ.get("DA3_SCENE", "vyas_room_r2")
stem = os.environ.get("DA3_STEM", "00048")
if Path(scene).name != scene or Path(stem).name != stem or scene in ('.', '..') or stem in ('.', '..'):
    raise ValueError('Invalid scene or frame ID')
source = Path(os.environ["DA3_SOURCE"])
revision = os.environ["DA3_REVISION"]
checkpoint_sha = os.environ["DA3_CHECKPOINT_SHA256"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'coffee_room/da3_comparison'))
from infer import validate_model
from paths import validate_output

for protected in (wp2 / 'da3_benchmark', runs / scene, snapshot, source, Path(__file__).resolve().parents[1]):
    validate_output(output, protected)
if output.exists() or output.is_symlink():
    raise FileExistsError(f'Refusing existing smoke output: {output}')
validate_model(source, revision, snapshot, checkpoint_sha)
sys.path.insert(0, str(source.resolve() / 'src'))
from depth_anything_3 import api

if not Path(api.__file__).resolve().is_relative_to(source.resolve() / 'src'):
    raise RuntimeError('DA3 import did not resolve to validated source')
previous = np.load(wp2 / "da3_benchmark" / scene / f"{stem}.npz")
stems = [str(x) for x in previous["input_stems"]]
images = [str(runs / scene / "sfm/undistorted/images" / f"{s}.jpg") for s in stems]
extrinsics = previous["input_world_to_camera"]
intrinsics = previous["input_K"]

assert torch.cuda.is_available()
model = api.DepthAnything3.from_pretrained(str(snapshot)).cuda().eval()
start = time.perf_counter()
inp, ex, k = model._preprocess_inputs(images, extrinsics, intrinsics, 504, "upper_bound_resize")
images_t, ex_t, k_t = model._prepare_model_inputs(inp, ex, k)
normalized = model._normalize_extrinsics(ex_t.clone())
raw = model._run_model_forward(images_t, normalized, k_t, [], False, False, "saddle_balanced")
pred = model._convert_to_prediction(raw)
torch.cuda.synchronize()
elapsed = time.perf_counter() - start

depth = pred.depth.astype(np.float32)
old = previous["raw_depth"].astype(np.float32)
assert depth.shape == old.shape and np.isfinite(depth).all() and (depth > 0).all()
absdiff = np.abs(depth - old)
confidence_diff = np.abs(pred.conf - previous["confidence"])
summary = {
    "scene": scene, "reference_stem": stem, "source_stems": stems[1:],
    "checkpoint_snapshot": snapshot.name, "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(), "shape": list(depth.shape),
    "seconds": elapsed, "depth_min": float(depth.min()), "depth_max": float(depth.max()),
    "depth_median": float(np.median(depth)), "max_abs_difference": float(absdiff.max()),
    "median_abs_difference": float(np.median(absdiff)),
    "p99_abs_difference": float(np.quantile(absdiff, 0.99)),
    "fraction_exact": float(np.mean(depth == old)),
    "confidence_max_abs_difference": float(np.max(confidence_diff)),
    "intrinsics_max_abs_difference": float(np.max(np.abs(k.numpy() - previous["processed_intrinsics"]))),
}
output.mkdir(parents=True, exist_ok=False)
np.savez_compressed(output / "prediction.npz", raw_depth=depth, confidence=pred.conf)
(output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
