"""Fuse saved real backend camera-Z maps on the shared 249x185 guide grid."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stereo"))
repo = str(Path(__file__).resolve().parents[3])
if repo not in sys.path:
    sys.path.insert(0, repo)
from paths import configured, require_absent, validate_output
from spacegen.depth import tilted_inverse_depth
from spacegen.depth_fusion import FusionSettings, fuse, textureless_map

from experiments.depth_experiments.stereo.stereo_primary_independent import independent_depth

BASE = configured("EVAL_OUT")
DATA = configured("EVAL_DATA")
TRACK = BASE / "full_runs/exhaustive"
DA3 = BASE / "da3_comparison"
OUT = BASE / "mvsa_da3_fusion"
GRID = (249, 185)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_grid(array):
    """Nearest-exact preserves invalid masks and treats maps as pixel footprints."""
    return cv2.resize(array.astype(np.float32), GRID[::-1], interpolation=cv2.INTER_NEAREST_EXACT)


def compute(mono, guide, blank, raw, backend):
    if backend not in {"mvsa", "da3"} or any(x.shape != GRID for x in (mono, guide, blank, raw)):
        raise ValueError("Invalid backend or grid")
    # DA3 is not Niantic: keep its identity and disable the own-MVS disagreement
    # rejection explicitly, rather than passing a false mvsanywhere name.
    name = "mvsanywhere" if backend == "mvsa" else "da3"
    settings = FusionSettings(
        stereo="mvsanywhere",
        metric_weight=0,
        max_disagreement=float("inf") if backend == "da3" else 0.1,
    )
    fused = fuse(
        mono,
        guide,
        raw,
        textureless=blank,
        metric_inverse=None,
        near=None,
        settings=settings,
        stereo_name=name,
    )
    if fused is None or fused.stereo != name:
        raise ValueError(f"No usable stereo for {backend}")
    independent = independent_depth(raw, guide, blank)
    return fused, independent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true', help='Check historical frame counts and scale')
    args = parser.parse_args()
    validate_output(OUT, DATA)
    require_absent(OUT)
    cv2.setNumThreads(4)
    manifest = json.loads((DA3 / "manifest.json").read_text())
    scale = json.loads((TRACK / "shared_scale.json").read_text())
    test = set((DATA / "test.txt").read_text().split())
    stems = manifest["test"]
    assert stems and set(stems) <= test
    if any(Path(stem).name != stem or stem in ('.', '..') for stem in stems):
        raise ValueError('Invalid frame ID in DA3 manifest')
    assert scale['train_frame_ids'] and not set(scale["train_frame_ids"]) & test
    assert np.isfinite(scale['scale_m_per_unit']) and scale['scale_m_per_unit'] > 0
    if args.replay:
        assert len(stems) == 27 and len(scale['train_frame_ids']) == 269
        assert abs(scale['scale_m_per_unit'] - 0.4669319093) < 1e-9
    assert digest(TRACK / "depth/mvsa_job.npz") == manifest["job_sha256"]
    fits_dir = TRACK / "intermediates/sfm_component_depth"
    fits = json.loads((fits_dir / "alignment.json").read_text())
    checks = {}
    OUT.mkdir(parents=True, exist_ok=False)
    for stem in stems:
        mvsa_path = TRACK / "depth/mvsa" / f"{stem}.npy"
        mvsa = np.load(mvsa_path).astype(np.float32)
        assert np.array_equal(mvsa, np.load(TRACK / "predictions/raw_mvsanywhere" / f"{stem}.npy"))
        with np.load(DA3 / "pose_alignment/aligned" / f"{stem}.npz") as saved:
            assert (
                saved["input_stems"][0] == stem
                and list(saved["input_stems"]) == manifest["frames"][stem]["views"]
            )
            da3_native = saved["depth"][0].copy()
            da3_native_conf = saved["confidence"][0].copy()
            da3_k = saved["processed_K"][0].copy()
            da3, da3_conf = to_grid(da3_native), to_grid(da3_native_conf)
        mono = np.load(fits_dir / f"{stem}.npy").astype(np.float32)
        guide = tilted_inverse_depth(mono, fits[stem]).astype(np.float32)
        rgb = cv2.imread(str(DATA / "images" / f"{stem}.jpg"))
        if rgb is None:
            raise ValueError(f"Missing image {stem}")
        blank = textureless_map(
            cv2.resize(
                cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), GRID[::-1], interpolation=cv2.INTER_AREA
            ),
            0.05,
        )
        arrays = {
            "mono": mono,
            "guide_inverse": guide,
            "textureless": blank,
            "da3_native_raw": da3_native,
            "da3_native_raw_confidence": da3_native_conf,
            "da3_native_processed_K": da3_k,
        }
        for backend, raw, confidence in (("mvsa", mvsa, None), ("da3", da3, da3_conf)):
            fused, (depth, conf, support, trusted) = compute(mono, guide, blank, raw, backend)
            arrays.update(
                {
                    f"{backend}_raw": raw,
                    f"{backend}_mono_first": fused.depth,
                    f"{backend}_mono_confidence": fused.confidence,
                    f"{backend}_mono_source": fused.source_map,
                    f"{backend}_mono_stereo_mask": fused.stereo_mask,
                    f"{backend}_stereo_first": depth,
                    f"{backend}_stereo_confidence": conf,
                    f"{backend}_stereo_support": support,
                    f"{backend}_stereo_trusted": trusted,
                    f"{backend}_raw_source": (np.isfinite(raw) & (raw > 0)).astype(np.uint8),
                    f"{backend}_stereo_source": np.where(
                        depth > 0, 1 + trusted.astype(np.uint8), 0
                    ).astype(np.uint8),
                }
            )
            if confidence is not None:
                arrays[f"{backend}_raw_confidence"] = confidence
        np.savez_compressed(OUT / f"{stem}.npz", **arrays)
        checks[stem] = {
            "mvsa_sha256": digest(mvsa_path),
            "da3_sha256": digest(DA3 / "pose_alignment/aligned" / f"{stem}.npz"),
            "mvsa_raw_equal_published": True,
            "da3_target": stem,
        }
        print(stem, flush=True)
    (OUT / "provenance.json").write_text(
        json.dumps(
            {"frames": checks, "scale": scale, "da3_manifest_job_sha256": manifest["job_sha256"]},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
