"""Integration checks on saved real backends, not substituted model outputs."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

if (os.environ.get('DEPTH_EXPERIMENT_REAL_ARTIFACTS') != '1'
        or not os.environ.get('EVAL_OUT') or not os.environ.get('EVAL_DATA')
        or not (Path(os.environ['EVAL_DATA']) / 'test.txt').is_file()
        or not (Path(os.environ['EVAL_OUT']) / 'da3_comparison/manifest.json').is_file()
        or not (Path(os.environ['EVAL_OUT']) / 'mvsa_da3_fusion/scores.json').is_file()):
    pytest.skip('Explicit real-artifact opt-in and Coffee Room results required', allow_module_level=True)
from mvsa_da3_fusion import DA3, OUT, TRACK, to_grid
from mvsa_da3_fusion_score import ARMS, depth_boundary
from spacegen.depth_fusion import FusionSettings, fuse

from stereo_primary_independent import independent_depth


def test_real_backend_routing_and_fusion():
    stems = json.loads((DA3 / "manifest.json").read_text())["test"]
    if not all((OUT / f'{stem}.npz').is_file()
               and (DA3 / 'pose_alignment/aligned' / f'{stem}.npz').is_file()
               and (DA3 / 'raw' / f'{stem}.npz').is_file()
               and (TRACK / 'depth/mvsa' / f'{stem}.npy').is_file()
               and (TRACK / 'intermediates/sfm_component_depth/mvs' / f'{stem}.npy').is_file()
               for stem in stems):
        pytest.skip('Real backend inputs or fusion outputs are incomplete')
    assert len(stems) == 27
    for stem in stems:
        with (
            np.load(OUT / f"{stem}.npz") as saved,
            np.load(DA3 / "pose_alignment/aligned" / f"{stem}.npz") as da3,
        ):
            mvsa = np.load(TRACK / "depth/mvsa" / f"{stem}.npy")
            own = np.load(TRACK / "intermediates/sfm_component_depth/mvs" / f"{stem}.npy")
            assert np.array_equal(saved["mvsa_raw"], mvsa)
            assert not np.array_equal(mvsa, own)
            assert np.array_equal(saved["da3_native_raw"], da3["depth"][0])
            with np.load(DA3 / "raw" / f"{stem}.npz") as original:
                np.testing.assert_allclose(
                    da3["depth"], original["depth"] / da3["umeyama_scale"], rtol=1e-6
                )
                np.testing.assert_array_equal(da3["confidence"], original["confidence"])
                np.testing.assert_array_equal(da3["input_stems"], original["input_stems"])
            assert np.array_equal(saved["da3_raw"], to_grid(da3["depth"][0]))
            assert not np.array_equal(saved["da3_raw"], mvsa)
            for backend, name, disagreement in (
                ("mvsa", "mvsanywhere", 0.1),
                ("da3", "da3", float("inf")),
            ):
                mono, guide, blank, raw = (
                    saved[k] for k in ("mono", "guide_inverse", "textureless", f"{backend}_raw")
                )
                expected = fuse(
                    mono,
                    guide,
                    raw,
                    textureless=blank,
                    stereo_name=name,
                    settings=FusionSettings(
                        stereo="mvsanywhere", metric_weight=0, max_disagreement=disagreement
                    ),
                )
                independent = independent_depth(raw, guide, blank)
                np.testing.assert_array_equal(saved[f"{backend}_mono_first"], expected.depth)
                np.testing.assert_array_equal(saved[f"{backend}_stereo_first"], independent[0])
                assert np.any(saved[f"{backend}_mono_first"] != raw)
                assert np.any(saved[f"{backend}_stereo_first"] != raw)


def test_score_support_and_regions():
    scores = json.loads((OUT / "scores.json").read_text())
    assert len(scores["frames"]) == 27
    for frame in scores["frames"].values():
        counts = [frame["arms"][arm]["regions"]["all"]["count"] for arm in ARMS]
        assert all(x == frame["common_pixels"] for x in counts)
        assert 0 < frame["normal_common_pixels"] <= frame["common_pixels"]
        for region in ("textureless", "depth_boundary"):
            assert len({frame["arms"][arm]["regions"][region]["count"] for arm in ARMS}) == 1
    z = np.array([[1, 1, 2], [1, 1, 2], [1, 1, 2]], dtype=np.float32)
    assert depth_boundary(z).any()
