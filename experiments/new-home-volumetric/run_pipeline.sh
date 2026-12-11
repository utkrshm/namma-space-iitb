#!/usr/bin/env bash
# Run after the separately queued two-hour sleep. This file itself never sleeps.
set -Eeuo pipefail
IFS=$'\n\t'
export TZ=UTC

ROOT=/home/utkarsh/r2-wt/openings
SOURCE=/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/new_home_r2
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/utkarsh/namma-space-iitb-vyas/outputs/openings}
EXPERIMENT="$ROOT/experiments/new-home-volumetric"
GEOMETRY="$ROOT/experiments/mirror-seg-n-depth/full-sfm-3dgs/fresh_geometry.py"
FRESH_TARGETS="$ROOT/experiments/mirror-seg-n-depth/full-sfm-3dgs/fresh_targets.py"
MVSA_PYTHON=/home/utkarsh/mvsanywhere-setup/venv/bin/python
MVSA_REPO=/home/utkarsh/mvsanywhere-setup/mvsanywhere
MVSA_WEIGHTS=/home/utkarsh/mvsanywhere-setup/weights
PYTHON=/home/utkarsh/r2-wt/depth/spacegen/.venv/bin/python
MESH_PYTHON=${MESH_PYTHON:-/home/utkarsh/namma-space-iitb-vyas/spacegen/.venv/bin/python}
PLANES_SRC=/home/utkarsh/r2-wt/planes/spacegen/src
MESH_SPACEGEN_SRC=/home/utkarsh/namma-r2/spacegen/src
DEPTH_SOURCE=/home/utkarsh/r2-wt/depth/spacegen
SILICA_UPSTREAM="$EXPERIMENT/../mirror-seg-n-depth/silica/upstream"
SILICA_ENV="$EXPERIMENT/../mirror-seg-n-depth/silica"
SILICA_WEIGHTS=/home/utkarsh/data/3dref/weights/silica
MESH_SCRIPT=/home/utkarsh/namma-r2/spacegen/scripts/splat_mesh.py
VOLUME_MESH_WRAPPER="$EXPERIMENT/splat_mesh_with_volume.py"
MVSA_SCRIPT=/home/utkarsh/r2-wt/planes/spacegen/scripts/mvsanywhere_infer.py
NOT_BEFORE=2026-11-26T19:20:00+05:30
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
NAME="new-home-mvsa-silica-originalrgb-$STAMP"
RUN="$OUTPUT_ROOT/$NAME"
TRAIN="$OUTPUT_ROOT/$NAME-training"
LOG="$RUN/logs"
PREDICTIONS="$RUN/silica"
DATASET="$RUN/targets"
MESH="$RUN/mesh"
COMPARISONS="$RUN/view-comparisons"
VOLUME_STATUS=not_started
START_EPOCH=$(date +%s)
CURRENT_STAGE=preflight

if [[ -e "$RUN" || -e "$TRAIN" ]]; then
    printf '[%s] BLOCKED: timestamp output path already exists; refusing overwrite run=%s train=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$RUN" "$TRAIN" >&2
    exit 2
fi
mkdir -p "$LOG"
exec > >(tee -a "$LOG/orchestrator.log") 2>&1

log() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
TEST_NOW_INDEX=0
TEST_CLOCK_ENABLED=0
pipeline_now_epoch() {
    if [[ "$TEST_CLOCK_ENABLED" == 1 ]]; then
        local values=() value
        IFS=',' read -r -a values <<< "$NEW_HOME_TEST_CLOCK_EPOCHS"
        if ((${#values[@]} == 0)); then
            return 2
        fi
        if (( TEST_NOW_INDEX < ${#values[@]} )); then
            value=${values[TEST_NOW_INDEX]}
        else
            value=${values[-1]}
        fi
        [[ "$value" =~ ^[0-9]+$ ]] || return 2
        TEST_NOW_INDEX=$((TEST_NOW_INDEX + 1))
        PIPELINE_NOW_EPOCH=$value
        return 0
    fi
    PIPELINE_NOW_EPOCH=$(date -u +%s)
}
pipeline_sleep() {
    if [[ "$TEST_CLOCK_ENABLED" == 1 ]]; then
        log "synthetic_deadline_wait=${1}s (no wall-clock sleep)"
        return 0
    fi
    sleep "$1"
}
send_artifact() {
    local path=$1
    [[ -n "${HERDR_PANE_ID:-}" && -f "$path" ]] || return 0
    local bytes
    bytes=$(stat -c %s "$path")
    if (( bytes > 50000000 )); then
        log "Telegram file skipped (over 50 MB): $path ($bytes bytes)"
        return 0
    fi
    [[ -x /home/utkarsh/.local/bin/herdr-tg ]] || { log 'Telegram unavailable; artifacts remain in the run directory'; return 0; }
    /home/utkarsh/.local/bin/herdr-tg send-file "$path" || log "Telegram send failed for $path"
}
send_results() {
    if [[ -z "${HERDR_PANE_ID:-}" ]]; then
        log 'Telegram skipped: HERDR_PANE_ID is unavailable; artifacts remain in the run directory'
        return 0
    fi
    [[ ! -f "$RUN/report.json" ]] || send_artifact "$RUN/report.json"
    [[ ! -f "$RUN/view-comparisons.zip" ]] || send_artifact "$RUN/view-comparisons.zip"
    [[ ! -f "$COMPARISONS/camera_manifest.json" ]] || send_artifact "$COMPARISONS/camera_manifest.json"
    [[ ! -f "$MESH/volume.json" ]] || send_artifact "$MESH/volume.json"

    # Send each panel and captured source RGB as a Telegram image, not just in the ZIP.
    shopt -s globstar nullglob
    local image bytes result
    local images=("$COMPARISONS"/**/*_panel.png
                  "$COMPARISONS"/**/*_rgb.png
                  "$COMPARISONS"/overview/top_down.png
                  "$COMPARISONS"/overview/outside.png)
    local sendable=()
    for image in "${images[@]}"; do
        [[ -f "$image" && -s "$image" ]] || continue
        bytes=$(stat -c %s "$image")
        if (( bytes > 50000000 )); then
            log "Telegram image skipped (over 50 MB): $image ($bytes bytes)"
            continue
        fi
        sendable+=("$image")
    done
    if [[ -n "${HERDR_PANE_ID:-}" && ${#sendable[@]} -gt 0 ]]; then
        if [[ -x /home/utkarsh/.local/bin/herdr-tg ]]; then
            if /home/utkarsh/.local/bin/herdr-tg send-image "${sendable[@]}" > "$LOG/telegram-images.log" 2>&1; then
                while IFS= read -r result; do log "telegram_image: $result"; done < "$LOG/telegram-images.log"
            else
                while IFS= read -r result; do log "telegram_image_result: $result"; done < "$LOG/telegram-images.log"
                log 'One or more image uploads failed; not retrying automatically'
            fi
        else
            log 'Telegram unavailable; comparison images remain in the run directory'
        fi
    fi
    send_artifact "$LOG/orchestrator.log"
    return 0
}
finish() {
    local status=$?
    trap - EXIT
    log "pipeline_exit=$status failed_or_last_stage=$CURRENT_STAGE elapsed_seconds=$(( $(date +%s) - START_EPOCH )) run=$RUN"
    if (( status != 0 )) && [[ ! -f "$RUN/report.json" ]]; then
        if ! write_failure_report "$status"; then
            log 'Could not write failure report; orchestrator log remains available'
        fi
    fi
    send_results
    exit "$status"
}
trap finish EXIT
trap 'status=$?; log "FAILED stage=$CURRENT_STAGE line=$LINENO status=$status command=$BASH_COMMAND"; exit "$status"' ERR

run_stage() {
    local stage=$1
    shift
    CURRENT_STAGE=$stage
    log "stage_started=$stage"
    printf '[%s] command=' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf '%q ' "$@"
    printf '\n'
    "$@" 2>&1 \
        | awk -v name="$stage" '{ print "[" strftime("%Y-%m-%dT%H:%M:%SZ", systime(), 1) "] [" name "] " $0; fflush() }' \
        | tee "$LOG/$stage.log"
    log "stage_completed=$stage"
}

write_failure_report() {
    local status=$1
    python3 - "$RUN/report.json" "$CURRENT_STAGE" "$status" "$VOLUME_STATUS" \
        "$MESH/volume.npz" "$MESH/volume.json" "$NOT_BEFORE" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

report_path, stage, status, volume_status, volume_npz, volume_json, not_before = sys.argv[1:]
volume_npz = Path(volume_npz)
volume_json = Path(volume_json)
report = {
    "failed_utc": datetime.now(timezone.utc).isoformat(),
    "status": "failed",
    "failed_stage": stage,
    "exit_code": int(status),
    "training_not_before": not_before,
    "evaluation_protocol": {
        "type": "transductive",
        "source_registered_images": None,
        "warning": (
            "All capture images are SfM inputs; downstream views use all_registered admission "
            "(finite pose/intrinsics, no 30-track cutoff, but video-isolated poses are excluded "
            "when timestamps are present). Captured comparison views are not independent "
            "holdouts or an independent benchmark."
        ),
        "novel_views": "synthetic camera poses; no source RGB or ground truth",
    },
    "volume": {
        "status": volume_status,
        "verified": volume_status == "verified",
        "npz": str(volume_npz),
        "npz_exists": volume_npz.is_file() and volume_npz.stat().st_size > 0,
        "npz_bytes": volume_npz.stat().st_size if volume_npz.is_file() else 0,
        "metadata": str(volume_json),
        "metadata_exists": volume_json.is_file() and volume_json.stat().st_size > 0,
        "parameters": {
            "voxel_m": 0.05,
            "truncation_m": 0.15,
            "max_range_m": 8.0,
            "margin_m": 0.5,
            "render_long_side_px": 320,
        },
    },
}
Path(report_path).write_text(json.dumps(report, indent=2) + "\n")
PY
}

wait_for_gpu() {
    local stage=$1 apps usage idle_since=0 now utilization_status
    CURRENT_STAGE="wait_gpu_$stage"
    command -v nvidia-smi >/dev/null 2>&1 || { log 'BLOCKED: nvidia-smi is unavailable'; return 2; }
    while true; do
        apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) || {
            log 'BLOCKED: unable to query GPU compute processes'; return 2;
        }
        usage=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) || {
            log 'BLOCKED: unable to query GPU utilization'; return 2;
        }
        if [[ -z "${usage//[[:space:],]/}" ]]; then
            log 'BLOCKED: GPU utilization query returned no devices'; return 2
        fi
        if [[ -z "${apps//[[:space:],]/}" ]]; then
            if python3 -c \
                'import sys; rows=[line.strip() for line in sys.stdin if line.strip()];
try: values=[int(row.rstrip("% ")) for row in rows]
except ValueError: sys.exit(2)
sys.exit(0 if values and all(value <= 5 for value in values) else 1)' <<< "$usage"; then
                now=$(date +%s)
                if (( idle_since == 0 )); then
                    idle_since=$now
                    log "GPU appears idle before $stage; confirming for 30 seconds"
                elif (( now - idle_since >= 30 )); then
                    log "GPU idle before $stage (no compute processes and <=5% utilization stable for 30 seconds; graphics memory is ignored)"
                    return 0
                fi
            else
                utilization_status=$?
                if (( utilization_status == 2 )); then
                    log "BLOCKED: could not parse GPU utilization: $usage"
                    return 2
                fi
                idle_since=0
                log "GPU busy before $stage; waiting without signaling other processes (no compute PIDs; utilization=${usage//$'\n'/,})"
            fi
        else
            idle_since=0
            log "GPU busy before $stage; waiting without signaling other processes (compute_pids=${apps//$'\n'/,}; utilization=${usage//$'\n'/,})"
        fi
        sleep 10
    done
}

log "pipeline_start source=$SOURCE run=$RUN train_output=$TRAIN"
log "workspace=$ROOT python=$PYTHON mesh_python=$MESH_PYTHON mvsa_python=$MVSA_PYTHON planes_source=$PLANES_SRC depth_source=$DEPTH_SOURCE"
log "training_not_before=$NOT_BEFORE mode=blocks steps=30000 joint_steps=10000 block_images=200 gaussians=800000"

# The external sleep is only a scheduling convenience. Enforce the deadline here,
# before even reading source SfM data or importing model environments.
if [[ ${NEW_HOME_TEST_NOT_BEFORE+x} ]]; then
    case "$OUTPUT_ROOT" in
        /tmp/opencode/new-home-pipeline-test.*) ;;
        *) log 'BLOCKED: test deadline override is restricted to the synthetic temp output root'; exit 2 ;;
    esac
    if [[ "${PIPELINE_TEST_MODE:-}" != 1 || "$MESH_PYTHON" != /bin/false || -n "${HERDR_PANE_ID:-}" ]]; then
        log 'BLOCKED: test deadline override requires test mode, an unavailable fake mesh interpreter, and no Telegram pane'
        exit 2
    fi
    if [[ ${NEW_HOME_TEST_CLOCK_EPOCHS+x} == '' ]]; then
        log 'BLOCKED: test deadline override requires a synthetic clock sequence'
        exit 2
    fi
    TEST_DEADLINE_EPOCH=$(python3 - "$NEW_HOME_TEST_NOT_BEFORE" <<'PY'
from datetime import datetime
import sys

deadline = datetime.fromisoformat(sys.argv[1].replace("Z", "+00:00"))
if deadline.tzinfo is None:
    raise SystemExit("synthetic test deadline must include a timezone")
print(int(deadline.timestamp()))
PY
)
    BASE_DEADLINE_EPOCH=$(date -u -d "$NOT_BEFORE" +%s)
    if (( TEST_DEADLINE_EPOCH < BASE_DEADLINE_EPOCH )); then
        log "BLOCKED: test deadline override cannot weaken the production deadline $NOT_BEFORE"
        exit 2
    fi
    TEST_CLOCK_ENABLED=1
    NOT_BEFORE=$NEW_HOME_TEST_NOT_BEFORE
fi

NOT_BEFORE_EPOCH=$(python3 - "$NOT_BEFORE" <<'PY'
from datetime import datetime
import sys

deadline = datetime.fromisoformat(sys.argv[1].replace("Z", "+00:00"))
if deadline.tzinfo is None:
    raise SystemExit("deadline must include a timezone")
print(int(deadline.timestamp()))
PY
)
enforce_not_before() {
    local now now_iso remaining
    while true; do
        pipeline_now_epoch || { log 'BLOCKED: could not read current UTC time'; return 2; }
        now=$PIPELINE_NOW_EPOCH
        if (( now >= NOT_BEFORE_EPOCH )); then
            now_iso=$(date -u -d "@$now" +%Y-%m-%dT%H:%M:%SZ)
            log "not-before deadline reached: deadline=$NOT_BEFORE now=$now_iso"
            return 0
        fi
        remaining=$((NOT_BEFORE_EPOCH - now))
        log "not-before deadline is $NOT_BEFORE; waiting ${remaining}s before any source access or stage"
        if ! pipeline_sleep "$remaining"; then
            log 'deadline wait was interrupted; rechecking UTC time without starting a stage'
        fi
    done
}
enforce_not_before

# Confirm the configured mesh interpreter after the deadline, but before any other
# project imports or source-data validation. This also keeps the synthetic clock test safe.
if ! "$MESH_PYTHON" -c 'import trimesh' >/dev/null 2>&1; then
    log "BLOCKED: trimesh is unavailable in the official mesh environment $MESH_PYTHON; configure an existing compatible mesh environment before the delayed run. No dependency was installed."
    exit 4
fi

# All path and import checks are CPU-only and happen before the GPU wait.
for required in \
    "$SOURCE/sfm/undistorted/images" "$SOURCE/sfm" "$SOURCE/frames" \
    "$PYTHON" "$MESH_PYTHON" "$MVSA_PYTHON" \
    "$PLANES_SRC/spacegen/scene_frame.py" "$DEPTH_SOURCE/src/spacegen/depth_fusion.py" \
    "$MESH_SPACEGEN_SRC/spacegen/mesh" \
    "$MVSA_REPO/hubconf.py" "$MVSA_WEIGHTS/mvsanywhere_hero.ckpt" \
    "$SILICA_UPSTREAM/src/silica_core/infer.py" "$SILICA_ENV/pyproject.toml" \
    "$SILICA_WEIGHTS/model_index.json" "$GEOMETRY" "$FRESH_TARGETS" "$MVSA_SCRIPT" \
    "$EXPERIMENT/prepare_targets.py" "$EXPERIMENT/train_new_home.py" \
    "$EXPERIMENT/compare_views.py" "$MESH_SCRIPT" "$VOLUME_MESH_WRAPPER"; do
    [[ -e "$required" ]] || { log "BLOCKED: required file/path missing: $required"; exit 2; }
done
mkdir -p "$RUN" "$LOG"

export PYTHONPATH="$PLANES_SRC${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1
if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
    CUDA_VISIBLE_DEVICES_WAS_SET=1
    ORIGINAL_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
else
    CUDA_VISIBLE_DEVICES_WAS_SET=0
fi
export CUDA_VISIBLE_DEVICES=
command -v uv >/dev/null 2>&1 || { log 'BLOCKED: uv is unavailable for the pinned SILICA project'; exit 2; }
(cd "$MVSA_REPO" && PYTHONPATH="$MVSA_REPO:$MVSA_REPO/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$MVSA_PYTHON" -c 'import cv2, numpy, torch, hubconf')
UV_NO_SYNC=1 PYTHONPATH="$SILICA_UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}" \
    uv run --project "$SILICA_ENV" --locked --group reflectives python -c 'import silica_core.infer'
"$PYTHON" "$GEOMETRY" --help >/dev/null
"$PYTHON" "$FRESH_TARGETS" --help >/dev/null
"$PYTHON" "$EXPERIMENT/prepare_targets.py" --help >/dev/null
"$PYTHON" "$EXPERIMENT/train_new_home.py" --help >/dev/null
PYTHONPATH="$MESH_SPACEGEN_SRC${PYTHONPATH:+:$PYTHONPATH}" "$MESH_PYTHON" "$MESH_SCRIPT" --help >/dev/null
PYTHONPATH="$MESH_SPACEGEN_SRC${PYTHONPATH:+:$PYTHONPATH}" "$MESH_PYTHON" \
    "$VOLUME_MESH_WRAPPER" --script "$MESH_SCRIPT" --help >/dev/null
PYTHONPATH="$MESH_SPACEGEN_SRC${PYTHONPATH:+:$PYTHONPATH}" "$MESH_PYTHON" \
    "$EXPERIMENT/compare_views.py" --help > "$LOG/compare_views_help.txt"

# Resolve the same production Spacegen package that compare_views.py imports.
PYTHONPATH="$MESH_SPACEGEN_SRC" "$MESH_PYTHON" -c '
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import compare_views
compare_views.load_spacegen(Path(sys.argv[2]))
from spacegen.mesh.simplify import decimate_to
import cv2, gsplat, numpy, scipy, skimage, torch, trimesh
from plyfile import PlyData
print("compare renderer and mesh dependencies imported from the configured Spacegen checkout")
' "$EXPERIMENT" /home/utkarsh/namma-r2/spacegen

PYTHONPATH="$PLANES_SRC:$EXPERIMENT/../mirror-seg-n-depth/splat-adapter" "$PYTHON" -c '
import gsplat, torch
import cached_gsplat, prior_override
from spacegen.sfm.solve import load_solution
from spacegen.splat.train import train_splat
from spacegen.partition import train_in_blocks
print("training modules and adapter imports ok")
'

SOURCE_FRAME_COUNT=$("$PYTHON" -c '
from pathlib import Path
import sys
from spacegen.sfm.solve import load_solution
root = Path(sys.argv[1])
solution = load_solution(root / "sfm", root / "frames", min_points=0, admission_policy="all_registered")
paths = list(solution.image_paths)
if not paths or len({p.stem for p in paths}) != len(paths) or not all(p.is_file() for p in paths):
    raise RuntimeError("source must have unique, readable all-registered undistorted images")
print(len(paths))
' "$SOURCE")
log "source_admitted_all_registered_images=$SOURCE_FRAME_COUNT source_scene_frame=ignored_and_recomputed_from_fresh_mvsa_and_poses"

grep -q -- '--captured-count' "$LOG/compare_views_help.txt" || {
    log 'BLOCKED: compare_views.py CLI does not expose captured-view selection'; exit 3;
}
grep -q -- '--mesh-face-budget' "$LOG/compare_views_help.txt" || {
    log 'BLOCKED: compare_views.py CLI does not expose its mesh render budget'; exit 3;
}
grep -q '5 novel' "$EXPERIMENT/compare_views.py" || {
    log 'BLOCKED: compare_views.py does not implement the required five novel views'; exit 3;
}
grep -q 'CAPTURED RGB' "$EXPERIMENT/compare_views.py" || {
    log 'BLOCKED: compare_views.py does not include original RGB references'; exit 3;
}
if [[ "$CUDA_VISIBLE_DEVICES_WAS_SET" == 1 ]]; then
    export CUDA_VISIBLE_DEVICES="$ORIGINAL_CUDA_VISIBLE_DEVICES"
else
    unset CUDA_VISIBLE_DEVICES
fi

# Keep source SfM and frame evidence intact, and write all new predictions beneath RUN.
ln -s "$SOURCE/sfm" "$RUN/sfm"
ln -s "$SOURCE/frames" "$RUN/frames"
log 'source_sfm_frames_linked=true scene_frame_will_be_re-estimated depth_outputs=fresh'

wait_for_gpu mvsa_export
run_stage mvsa_job_export "$PYTHON" "$GEOMETRY" export "$RUN" --sources 7

wait_for_gpu mvsa_inference
run_stage mvsa_inference "$MVSA_PYTHON" "$MVSA_SCRIPT" \
    "$RUN" --repo "$MVSA_REPO" --weights "$MVSA_WEIGHTS" --long-side 640

wait_for_gpu scene_frame_estimation
run_stage scene_frame_estimation "$PYTHON" "$GEOMETRY" floor "$RUN"

wait_for_gpu da2_inference
run_stage da2_inference "$PYTHON" -c '
from pathlib import Path
import sys
from spacegen.config import DepthConfig
from spacegen.depth import compute_depth
from spacegen.sfm.solve import load_solution
run = Path(sys.argv[1])
solution = load_solution(run / "sfm", run / "frames", min_points=0, admission_policy="all_registered")
paths = list(solution.image_paths)
if not paths or not all(path.is_file() for path in paths):
    raise FileNotFoundError("all-registered undistorted source images are required")
compute_depth(paths, run / "depth", DepthConfig(), device="cuda:0")
' "$RUN"

wait_for_gpu silica_inference
run_stage silica_inference "$PYTHON" "$FRESH_TARGETS" silica --run "$RUN" --output "$PREDICTIONS" \
    --upstream "$SILICA_UPSTREAM" --environment "$SILICA_ENV" --weights "$SILICA_WEIGHTS"

run_stage target_preparation "$PYTHON" "$EXPERIMENT/prepare_targets.py" --run "$RUN" \
    --predictions "$PREDICTIONS" --output "$DATASET" --depth-source "$DEPTH_SOURCE"

run_stage training_validation "$PYTHON" "$EXPERIMENT/train_new_home.py" --run "$RUN" \
    --dataset "$DATASET" --output "$TRAIN" --not-before "$NOT_BEFORE" --mode blocks --validate-only

wait_for_gpu training
run_stage training "$PYTHON" "$EXPERIMENT/train_new_home.py" --run "$RUN" --dataset "$DATASET" \
    --output "$TRAIN" --not-before "$NOT_BEFORE" --mode blocks --steps 30000 \
    --joint-steps 10000 --block-images 200 --max-gaussians 800000 --long-side 512

wait_for_gpu mesh_extraction
VOLUME_STATUS=writing
run_stage mesh_extraction env PYTHONPATH="$MESH_SPACEGEN_SRC${PYTHONPATH:+:$PYTHONPATH}" \
    "$MESH_PYTHON" "$VOLUME_MESH_WRAPPER" --script "$MESH_SCRIPT" "$RUN" --splat "$TRAIN/splat" \
    --frame "$RUN/scene_frame.json" --out "$MESH" --voxel 0.05 --trunc 0.15 \
    --max-range 8 --margin 0.5 --long-side 320 --web-faces 100000 --device cuda:0
VOLUME_STATUS=written_unverified
run_stage volume_validation env CUDA_VISIBLE_DEVICES= \
    PYTHONPATH="$MESH_SPACEGEN_SRC${PYTHONPATH:+:$PYTHONPATH}" \
    "$MESH_PYTHON" -c '
from pathlib import Path
import json
import sys
import zipfile
import numpy as np

mesh = Path(sys.argv[1])
archive_path = mesh / "volume.npz"
metadata_path = mesh / "volume.json"
for path in (archive_path, metadata_path, mesh / "mesh.ply", mesh / "mesh.json"):
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"missing or empty volumetric mesh output: {path}")

metadata = json.loads(metadata_path.read_text())
with zipfile.ZipFile(archive_path) as archive:
    if archive.testzip() is not None:
        raise RuntimeError("volume.npz failed ZIP CRC validation")
    if not {"tsdf.npy", "weight.npy"} <= set(archive.namelist()):
        raise RuntimeError("volume.npz must contain both full tsdf and weight arrays")
    headers = {}
    for key in ("tsdf", "weight"):
        with archive.open(f"{key}.npy") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise RuntimeError(f"unsupported {key} array header version: {version}")
        headers[key] = {"shape": list(shape), "dtype": str(dtype)}
        if len(shape) != 3 or any(axis < 1 for axis in shape):
            raise RuntimeError(f"{key} must be a nonempty three-dimensional full volume")
    if headers["tsdf"]["shape"] != headers["weight"]["shape"]:
        raise RuntimeError("TSDF and weight arrays have different volume shapes")
    if headers["tsdf"]["shape"] != metadata["box"]["shape_xyz"]:
        raise RuntimeError("volume array shape does not match volume.json box metadata")
    for key in ("tsdf", "weight"):
        expected = metadata["arrays"][key]
        if headers[key]["shape"] != expected["shape_xyz"] or headers[key]["dtype"] != expected["dtype"]:
            raise RuntimeError(f"{key} header does not match volume.json")
print(json.dumps({"volume_npz": str(archive_path), "volume_json": str(metadata_path),
                  "shape_xyz": headers["tsdf"]["shape"], "dtype": headers["tsdf"]["dtype"]}))
' "$MESH"
VOLUME_STATUS=verified

wait_for_gpu view_comparison
ln -s "$TRAIN/splat" "$RUN/splat"
run_stage view_comparison env PYTHONPATH="$MESH_SPACEGEN_SRC${PYTHONPATH:+:$PYTHONPATH}" \
    "$MESH_PYTHON" "$EXPERIMENT/compare_views.py" "$RUN" \
    --output "$COMPARISONS" --spacegen-root /home/utkarsh/namma-r2/spacegen \
    --device cuda:0 --captured-count 5 --width 640 --height 480 --mesh-face-budget 100000

python3 - "$RUN" <<'PY'
import sys
from pathlib import Path
import zipfile

run = Path(sys.argv[1])
comparison_dir = run / "view-comparisons"
files = sorted(path for path in comparison_dir.rglob("*") if path.is_file())
if not any(path.suffix.lower() == ".png" for path in files):
    raise RuntimeError("comparison stage produced no images")
with zipfile.ZipFile(run / "view-comparisons.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path, path.relative_to(run))
PY

CURRENT_STAGE=report
python3 - "$RUN" "$TRAIN" "$MESH" "$COMPARISONS" "$SOURCE" "$NOT_BEFORE" "$SOURCE_FRAME_COUNT" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

run, train, mesh, comparisons, source = map(Path, sys.argv[1:6])
manifest = json.loads((comparisons / "camera_manifest.json").read_text())
captured = manifest.get("captured_views", [])
novel = manifest.get("novel_views", [])
if len(captured) != 5 or len(novel) != 5:
    raise RuntimeError(
        f"comparison must contain five captured and five novel views; got {len(captured)} and {len(novel)}"
    )
for view in captured:
    source_rgb = Path(view["source_rgb"]) if view.get("source_rgb") else None
    if source_rgb is None or not source_rgb.is_file() or not (comparisons / view["panel"]).is_file():
        raise RuntimeError(f"captured comparison is missing source RGB or panel: {view.get('name')}")
for view in novel:
    if view.get("source_rgb") is not None or not (comparisons / view["panel"]).is_file():
        raise RuntimeError(f"novel comparison lacks its explicit no-source-RGB panel: {view.get('name')}")
report = {
    "completed_utc": datetime.now(timezone.utc).isoformat(),
    "source": str(source),
    "source_registered_images": int(sys.argv[7]),
    "run": str(run),
    "training_output": str(train),
    "mesh_output": str(mesh),
    "comparison_output": str(comparisons),
    "training_not_before": sys.argv[6],
    "evaluation_protocol": {
        "type": "transductive",
        "source_registered_images": int(sys.argv[7]),
        "captured_comparison_views": len(captured),
        "captured_views_are_independent_holdouts": False,
        "sfm_usage": "all capture images are inputs to the SfM solve",
        "mvsa_usage": "finite all_registered loader cameras; video-isolated poses excluded when timestamps are present",
        "novel_views": {
            "requested": 5,
            "rendered": len(novel),
            "source_rgb_available": False,
            "ground_truth": False,
        },
        "warning": (
            "The five captured comparisons are sampled from the full capture. "
            "They are not independent holdouts or an independent benchmark."
        ),
    },
    "volume": {
        "status": "verified",
        "npz": str(mesh / "volume.npz"),
        "metadata": str(mesh / "volume.json"),
        "voxel_m": 0.05,
        "truncation_m": 0.15,
        "max_range_m": 8.0,
        "margin_m": 0.5,
        "render_long_side_px": 320,
        "unknown_voxels": "weight == 0; TSDF values are not observations",
    },
    "mesh_surface": {
        "full_mesh_ply": str(mesh / "mesh.ply"),
        "mesh_metadata": str(mesh / "mesh.json"),
        "comparison_render_mesh": "in-memory deterministic simplification; full mesh retained",
        "full_mesh_faces": manifest["mesh_render_geometry"]["source_faces"],
        "comparison_render_faces": manifest["mesh_render_geometry"]["render_faces"],
        "comparison_face_budget": manifest["mesh_render_geometry"]["target_face_budget"],
        "comparison_simplification": manifest["mesh_render_geometry"]["geometry_note"],
    },
    "scene_frame": json.loads((run / "scene_frame.json").read_text()),
    "comparison_manifest": manifest,
}
(run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
PY
log "PIPELINE_COMPLETE report=$RUN/report.json comparisons=$RUN/view-comparisons.zip"
