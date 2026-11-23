"""Small independent checks for the archived DA3 comparison contract."""

import ast
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT))


def load_experiment_module(name):
    spec = importlib.util.spec_from_file_location(name, EXPERIMENT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Da3ExperimentTest(unittest.TestCase):
    def test_scripts_compile_and_use_external_paths(self):
        for path in EXPERIMENT.glob("*.py"):
            with self.subTest(script=path.name):
                source = path.read_text()
                ast.parse(source, filename=str(path))
                self.assertNotIn("/home/utkarsh/", source)
                self.assertIn("WP2_ROOT", source)

    def test_opencv_resize_uses_pixel_centres(self):
        source = np.tile(np.arange(11, dtype=np.float32), (3, 1))

        resized = cv2.resize(source, (7, 3), interpolation=cv2.INTER_LINEAR)
        expected = (np.arange(7) + 0.5) * 11 / 7 - 0.5

        np.testing.assert_allclose(resized[1], expected, atol=1e-6)

    def test_historical_scoring_does_not_need_cached_mvsa(self):
        benchmark = load_experiment_module("benchmark_da3")
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            mvs_dir = run / "depth" / "mvs"
            mvs_dir.mkdir(parents=True)
            np.save(mvs_dir / "00048.npy", np.array([[2.0]], dtype=np.float64))
            da3 = np.array([[1.0]], dtype=np.float32)

            maps = benchmark.load_depth_maps(run, "00048", da3)

            self.assertEqual(set(maps), {"da3", "mvs"})
            np.testing.assert_array_equal(maps["mvs"], [[2.0]])
            self.assertEqual(maps["mvs"].dtype, np.float32)
            self.assertFalse((run / "depth" / "mvsa").exists())

    def test_manifest_uses_torch_hub_cache_and_requires_weights(self):
        manifest = load_experiment_module("manifest")
        with tempfile.TemporaryDirectory() as tmp:
            xdg = Path(tmp) / "xdg"
            torch_home = Path(tmp) / "torch-home"
            xdg_checkpoints = xdg / "torch" / "hub" / "checkpoints"
            xdg_checkpoints.mkdir(parents=True)

            with patch.dict(os.environ, {"XDG_CACHE_HOME": str(xdg)}, clear=True):
                with self.assertRaisesRegex(FileNotFoundError, "dinov2_vitb14"):
                    manifest.auxiliary_checkpoints()

                for name in manifest.REQUIRED_HUB_CHECKPOINTS:
                    (xdg_checkpoints / name).write_bytes(name.encode())
                files = manifest.auxiliary_checkpoints()
                self.assertEqual(set(files), {xdg_checkpoints / n for n in manifest.REQUIRED_HUB_CHECKPOINTS})
                self.assertEqual(len(manifest.sha(files[0])), 64)

                with (
                    patch.dict(os.environ, {"TORCH_HOME": str(torch_home)}),
                    self.assertRaisesRegex(FileNotFoundError, "torch-home"),
                ):
                    manifest.auxiliary_checkpoints()


if __name__ == "__main__":
    unittest.main()
