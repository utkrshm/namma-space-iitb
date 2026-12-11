#!/usr/bin/env bash
set -euo pipefail

pipeline="$(dirname "$0")/run_pipeline.sh"
bash -n "$pipeline"

python3 - "$pipeline" <<'PY'
from pathlib import Path
from datetime import datetime, timedelta
import re
import os
import subprocess
import sys
import tempfile
import zipfile

pipeline = Path(sys.argv[1]).read_text()
experiment = Path(sys.argv[1]).parent
compare_views = (experiment / "compare_views.py").read_text()
readme = (experiment / "README.md").read_text()
assert "sleep 7200" not in pipeline, "the external timer owns the two-hour delay"
assert "/home/utkarsh/r2-wt/depth/spacegen" in pipeline
assert "/home/utkarsh/r2-wt/planes/spacegen/src" in pipeline
assert "/home/utkarsh/namma-space-iitb-vyas/spacegen/.venv/bin/python" in pipeline
assert "NOT_BEFORE=2026-11-26T19:20:00+05:30" in pipeline
timer_started = datetime.fromisoformat("2026-11-26T17:19:44+05:30")
production_deadline = datetime.fromisoformat("2026-11-26T19:20:00+05:30")
assert production_deadline >= timer_started + timedelta(hours=2)
assert '--depth-source "$DEPTH_SOURCE"' in pipeline
assert '--not-before "$NOT_BEFORE" --mode blocks' in pipeline
assert "--captured-count 5 --width 640 --height 480" in pipeline
assert "--mesh-face-budget 100000" in pipeline
assert "--mesh-face-budget'" in pipeline
assert "--voxel 0.05 --trunc 0.15" in pipeline
assert '"$MESH_PYTHON" "$VOLUME_MESH_WRAPPER" --script "$MESH_SCRIPT"' in pipeline
assert "--max-range 8 --margin 0.5" in pipeline
assert '"tsdf.npy", "weight.npy"' in pipeline
assert 'archive.testzip()' in pipeline
assert '"npz": str(mesh / "volume.npz")' in pipeline
assert '"metadata": str(mesh / "volume.json")' in pipeline
assert '"$COMPARISONS"/**/*_panel.png' in pipeline
assert '"$COMPARISONS"/**/*_rgb.png' in pipeline
assert 'send-image "${sendable[@]}"' in pipeline
assert 'comparison_dir.rglob("*")' in pipeline
assert 'path.suffix.lower() == ".png"' in pipeline
assert 'camera_manifest.json' in pipeline
assert 'compare_views.load_spacegen' in pipeline
assert '--query-gpu=utilization.gpu' in pipeline
assert 'now - idle_since >= 30' in pipeline
assert 'memory.used' not in pipeline
assert 'len(captured) != 5 or len(novel) != 5' in pipeline
assert '"type": "transductive"' in pipeline
assert '"full_mesh_ply": str(mesh / "mesh.ply")' in pipeline
assert '"full_mesh_path": str(mesh_path)' in compare_views
assert 'SIMPLIFIED MESH (' in compare_views
assert 'all_capture_images_input_to_sfm' in compare_views
assert "not independent holdouts" in readme and "independent benchmark" in readme
assert "video-isolated" in readme and "30-track cutoff" in readme
assert 'now >= NOT_BEFORE_EPOCH' in pipeline
assert 'pipeline_sleep "$remaining"' in pipeline
assert 'exit 5' not in pipeline
assert 'TEST_CLOCK_ENABLED=1' in pipeline
assert 'MESH_PYTHON" != /bin/false' in pipeline
assert pipeline.index('enforce_not_before\n') < pipeline.index('SOURCE_FRAME_COUNT=')

python_blocks = re.findall(r"<<'PY'\n(.*?)\nPY", pipeline, flags=re.DOTALL)
assert len(python_blocks) == 5, f"expected deadline, failure, success, and archive blocks, got {len(python_blocks)}"
for block in python_blocks:
    compile(block, "run_pipeline.py heredoc", "exec")
validation_match = re.search(
    r'run_stage volume_validation .*?-c \'\n(.*?)\n\' "\$MESH"', pipeline, flags=re.DOTALL
)
assert validation_match, "expected a CPU-side NPZ/header validation command"
validation_code = validation_match.group(1)
compile(validation_code, "volume validation", "exec")

# Synthetic nested output verifies recursive ZIP contents and manifest inclusion.
with tempfile.TemporaryDirectory() as temporary:
    fixture = Path(temporary) / "run"
    comparison = fixture / "view-comparisons"
    for folder, filename in (
        ("captured", "capture_panel.png"),
        ("novel", "novel_01_panel.png"),
        ("overview", "top_down.png"),
    ):
        target = comparison / folder / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"synthetic image")
    (comparison / "camera_manifest.json").write_text("{}\n")
    original_argv = sys.argv
    try:
        sys.argv = ["archive block", str(fixture)]
        exec(compile(python_blocks[-2], "archive block", "exec"), {})
    finally:
        sys.argv = original_argv
    with zipfile.ZipFile(fixture / "view-comparisons.zip") as archive:
        names = set(archive.namelist())
    assert "view-comparisons/captured/capture_panel.png" in names
    assert "view-comparisons/novel/novel_01_panel.png" in names
    assert "view-comparisons/overview/top_down.png" in names
    assert "view-comparisons/camera_manifest.json" in names

    # The real NPZ validator accepts a complete synthetic volume without CUDA or a dataset.
    volume_fixture = Path(temporary) / "mesh"
    volume_fixture.mkdir()
    array_setup = '''
import json, sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[1])
shape = (2, 3, 4)
tsdf = np.zeros(shape, np.float32)
weight = np.ones(shape, np.float32)
np.savez_compressed(out / "volume.npz", tsdf=tsdf, weight=weight)
metadata = {"arrays": {name: {"shape_xyz": list(shape), "dtype": "float32"}
                        for name in ("tsdf", "weight")},
            "box": {"shape_xyz": list(shape)}}
(out / "volume.json").write_text(json.dumps(metadata))
for name in ("mesh.ply", "mesh.json"):
    (out / name).write_bytes(b"synthetic")
'''
    mesh_python = "/home/utkarsh/namma-space-iitb-vyas/spacegen/.venv/bin/python"
    cpu_env = os.environ | {"CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([mesh_python, "-c", array_setup, str(volume_fixture)], check=True,
                   env=cpu_env, capture_output=True, text=True)
    result = subprocess.run(
        [mesh_python, "-c", validation_code, str(volume_fixture)],
        capture_output=True,
        text=True,
        env=cpu_env,
    )
    assert result.returncode == 0, result.stderr
    assert '"shape_xyz": [2, 3, 4]' in result.stdout
print("pipeline wiring and safety checks passed")
PY

# A future test-only deadline must stop the pipeline before any imports or source reads.
temporary_root="$(mktemp -d /tmp/opencode/new-home-pipeline-test.XXXXXX)"
lower_deadline_root="$(mktemp -d /tmp/opencode/new-home-pipeline-test.XXXXXX)"
trap 'rm -rf "$temporary_root" "$lower_deadline_root"' EXIT
future_epoch=$(date -u -d '2999-01-01T00:00:00Z' +%s)

status=0
OUTPUT_ROOT="$temporary_root" \
MESH_PYTHON=/bin/false \
PIPELINE_TEST_MODE=1 \
NEW_HOME_TEST_NOT_BEFORE=2999-01-01T00:00:00Z \
NEW_HOME_TEST_CLOCK_EPOCHS="$((future_epoch - 16)),$future_epoch" \
HERDR_PANE_ID= \
bash "$pipeline" > "$temporary_root/stdout.log" 2>&1 || status=$?

if [[ "$status" -ne 4 ]]; then
    printf 'Expected synthetic wait followed by fake mesh failure (exit 4), received %s\n' "$status" >&2
    exit 1
fi

python3 - "$temporary_root" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
logs = list(root.glob("new-home-mvsa-silica-originalrgb-*/logs/orchestrator.log"))
assert len(logs) == 1, f"expected one pipeline log, found {len(logs)}"
log = logs[0].read_text()
assert "not-before deadline is 2999-01-01T00:00:00Z; waiting 16s" in log
assert "synthetic_deadline_wait=16s" in log
assert "not-before deadline reached: deadline=2999-01-01T00:00:00Z" in log
assert "BLOCKED: trimesh is unavailable" in log
assert "pipeline_exit=4" in log
assert "failed_or_last_stage=preflight" in log
assert "source_all_registered_images=" not in log
assert "stage_started=" not in log
assert not (logs[0].parents[1] / "sfm").exists()
failure_report = json.loads((logs[0].parents[1] / "report.json").read_text())
assert failure_report["status"] == "failed"
assert failure_report["volume"]["status"] == "not_started"
assert not failure_report["volume"]["npz_exists"]
print("future deadline waits to its UTC time before preflight and records a timestamped log")
PY

# The test-only override cannot move the production deadline earlier.
status=0
OUTPUT_ROOT="$lower_deadline_root" \
MESH_PYTHON=/bin/false \
PIPELINE_TEST_MODE=1 \
NEW_HOME_TEST_NOT_BEFORE=2020-01-01T00:00:00Z \
NEW_HOME_TEST_CLOCK_EPOCHS=1,2 \
HERDR_PANE_ID= \
bash "$pipeline" > "$lower_deadline_root/stdout.log" 2>&1 || status=$?
if [[ "$status" -ne 2 ]]; then
    printf 'Expected weaker test deadline to be rejected with exit 2, received %s\n' "$status" >&2
    exit 1
fi
python3 - "$lower_deadline_root" <<'PY'
from pathlib import Path
import sys

logs = list(Path(sys.argv[1]).glob("new-home-mvsa-silica-originalrgb-*/logs/orchestrator.log"))
assert len(logs) == 1
log = logs[0].read_text()
assert "test deadline override cannot weaken the production deadline" in log
assert "stage_started=" not in log
print("test override cannot bypass the fixed production deadline")
PY
