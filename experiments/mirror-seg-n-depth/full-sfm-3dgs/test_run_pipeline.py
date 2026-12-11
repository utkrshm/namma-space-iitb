"""Unit tests for safe fresh-run manifest validation."""

import json
import tempfile
import unittest
from pathlib import Path

from run_pipeline import REQUIRED_STAGES, load_manifest


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ("sfm", "images", "intrinsics.json", "poses.json"):
            path = self.root / name
            if name.endswith(".json"):
                path.write_text("{}")
            else:
                path.mkdir()
        self.data = {
            "scene_id": "fresh",
            "sfm_dir": str(self.root / "sfm"),
            "images_dir": str(self.root / "images"),
            "intrinsics": str(self.root / "intrinsics.json"),
            "poses": str(self.root / "poses.json"),
            "scene_scale": {"units": "scene_units", "provenance": "SfM scale estimate"},
            "commands": {stage: ["python3", f"{stage}.py"] for stage in REQUIRED_STAGES},
        }

    def write_manifest(self):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(self.data))
        return path

    def test_accepts_complete_manifest(self):
        path, manifest = load_manifest(self.write_manifest())
        self.assertEqual(path.name, "manifest.json")
        self.assertEqual(manifest["scene_id"], "fresh")

    def test_rejects_missing_required_stage(self):
        self.data["commands"].pop("align")
        with self.assertRaisesRegex(ValueError, "align"):
            load_manifest(self.write_manifest())

    def test_rejects_missing_input_path(self):
        self.data["poses"] = str(self.root / "absent.json")
        with self.assertRaisesRegex(ValueError, "does not exist"):
            load_manifest(self.write_manifest())

    def test_rejects_shell_string_command(self):
        self.data["commands"]["train"] = "python train.py"
        with self.assertRaisesRegex(ValueError, "argument array"):
            load_manifest(self.write_manifest())

    def test_rejects_scale_without_provenance(self):
        self.data["scene_scale"] = {"units": "scene_units"}
        with self.assertRaisesRegex(ValueError, "scene_scale"):
            load_manifest(self.write_manifest())


if __name__ == "__main__":
    unittest.main()
