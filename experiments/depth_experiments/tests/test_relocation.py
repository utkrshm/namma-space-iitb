import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]


def test_source_manifest_and_compilation():
    manifest = json.loads((ROOT / "provenance.json").read_text())
    destinations = set()
    for item in manifest["sources"]:
        path = ROOT / item["destination"]
        assert path.is_file() and path.is_relative_to(ROOT)
        assert item["destination"] not in destinations
        destinations.add(item["destination"])
        assert len(bytes.fromhex(item["source_sha256"])) == hashlib.sha256().digest_size
        if path.suffix == ".py":
            ast.parse(path.read_text(), filename=str(path))
    assert manifest["warnings"]


def test_fusion_uses_relocated_stereo_and_configured_paths(tmp_path):
    env = os.environ | {"EVAL_DATA": str(tmp_path / "capture"), "EVAL_OUT": str(tmp_path / "run")}
    script = (
        "import json, mvsa_da3_fusion as m, stereo_primary_independent as s; "
        "print(json.dumps([str(m.DATA), str(m.OUT), s.__file__]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT / "coffee_room", env=env,
        text=True, capture_output=True, check=True,
    )
    data, output, stereo = json.loads(result.stdout)
    assert Path(data) == tmp_path / "capture"
    assert Path(output) == tmp_path / "run" / "mvsa_da3_fusion"
    assert Path(stereo) == ROOT / "stereo" / "stereo_primary_independent.py"


def test_real_fusion_backend_routing(tmp_path):
    env = os.environ | {"EVAL_DATA": str(tmp_path / "capture"), "EVAL_OUT": str(tmp_path / "run")}
    script = """
import numpy as np
from mvsa_da3_fusion import GRID, compute
mono = np.full(GRID, 0.5, np.float32)
raw = np.full(GRID, 2.0, np.float32)
blank = np.zeros(GRID, np.float32)
for backend, expected in [('mvsa', 'mvsanywhere'), ('da3', 'da3')]:
    fused, independent = compute(mono, mono, blank, raw, backend)
    assert fused.stereo == expected
    assert np.isfinite(fused.depth).all() and np.isfinite(independent[0]).all()
    assert (independent[0] > 0).all()
"""
    subprocess.run([sys.executable, "-c", script], cwd=ROOT / "coffee_room", env=env, check=True)


@pytest.mark.parametrize("legacy_first", [True, False])
def test_legacy_and_relocated_stereo_imports_coexist(legacy_first):
    script = """
import importlib
import importlib.util
import sys
from pathlib import Path

repo = Path(sys.argv[1])
stereo = repo / 'experiments/depth_experiments/stereo'
sys.path.insert(0, str(repo))

def legacy():
    return importlib.import_module('stereo_first_experiment')

def relocated():
    modules = []
    for name in ('stereo_primary_independent', 'stereo_first_expanded'):
        spec = importlib.util.spec_from_file_location(name, stereo / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules

if sys.argv[2] == 'True':
    old = legacy()
    modules = relocated()
else:
    modules = relocated()
    old = legacy()

common = importlib.import_module('experiments.depth_experiments.stereo.stereo_first_experiment')
assert Path(old.__file__) == repo / 'stereo_first_experiment.py'
assert Path(common.__file__) == stereo / 'stereo_first_experiment.py'
assert all(module.prepare_target is common.prepare_target for module in modules)
assert sys.modules['stereo_first_experiment'] is old
"""
    subprocess.run([sys.executable, "-c", script, str(REPO), str(legacy_first)], check=True)


def test_fusion_ignores_cached_legacy_stereo(tmp_path):
    env = os.environ | {"EVAL_DATA": str(tmp_path / "capture"), "EVAL_OUT": str(tmp_path / "run")}
    script = """
import importlib
import sys
from pathlib import Path
repo = Path(sys.argv[1])
sys.path.insert(0, str(repo))
legacy = importlib.import_module('stereo_primary_independent')
sys.path.insert(0, str(repo / 'experiments/depth_experiments/coffee_room'))
fusion = importlib.import_module('mvsa_da3_fusion')
relocated = importlib.import_module(
    'experiments.depth_experiments.stereo.stereo_primary_independent'
)
assert fusion.independent_depth is relocated.independent_depth
assert fusion.independent_depth is not legacy.independent_depth
assert sys.modules['stereo_primary_independent'] is legacy
"""
    subprocess.run([sys.executable, "-c", script, str(REPO)], env=env, check=True)
