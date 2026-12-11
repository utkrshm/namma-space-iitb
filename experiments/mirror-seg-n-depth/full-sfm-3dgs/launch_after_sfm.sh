#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN="/home/utkarsh/namma-space-iitb-vyas/outputs/openings/actual-sfm-silica-3dgs-v1"
LOG_DIR="$RUN/logs"
LOG_FILE="$LOG_DIR/after-sfm-pipeline.log"
PYTHON="/home/utkarsh/r2-wt/depth/spacegen/.venv/bin/python"
MVSA_PYTHON="/home/utkarsh/mvsanywhere-setup/venv/bin/python"
PLANES_SRC="/home/utkarsh/r2-wt/planes/spacegen/src"
DEPTH_SRC="/home/utkarsh/r2-wt/depth/spacegen"
MVSA_REPO="/home/utkarsh/mvsanywhere-setup/mvsanywhere"
MVSA_WEIGHTS="/home/utkarsh/mvsanywhere-setup/weights"
SILICA_UPSTREAM="/home/utkarsh/r2-wt/openings/experiments/mirror-seg-n-depth/silica/upstream"
SILICA_ENV="/home/utkarsh/r2-wt/openings/experiments/mirror-seg-n-depth/silica"
SILICA_WEIGHTS="/home/utkarsh/data/3dref/weights/silica"
PREDICTIONS="$RUN/silica"
DATASET="$RUN/targets"
TRAIN_OUTPUT="$RUN/3dgs"
STATE_FILE="$RUN/logs/after-sfm-pipeline.state"

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

finish() {
    local status=$?
    trap - EXIT
    if [[ -n "${HERDR_PANE_ID:-}" ]] && command -v herdr-tg >/dev/null 2>&1; then
        herdr-tg send-file "$LOG_FILE" || printf 'Telegram delivery failed; log: %s\n' "$LOG_FILE"
    else
        printf 'Telegram unavailable or HERDR_PANE_ID missing; log: %s\n' "$LOG_FILE"
    fi
    exit "$status"
}
trap finish EXIT

fail() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }
run_stage() {
    local name="$1"
    shift
    if [[ -f "$STATE_FILE" ]] && grep -Fxq "$name=complete" "$STATE_FILE"; then
        printf '\n[%s] previously completed; skipping (%s)\n' "$name" "$(date --iso-8601=seconds)"
        return
    fi
    wait_for_gpu "$name"
    printf '\n[%s] %s\n' "$name" "$(date --iso-8601=seconds)"
    "$@"
    touch "$STATE_FILE.tmp"
    { [[ ! -f "$STATE_FILE" ]] || grep -Fvx "$name=complete" "$STATE_FILE" || true; printf '%s=complete\n' "$name"; } > "$STATE_FILE.tmp"
    mv "$STATE_FILE.tmp" "$STATE_FILE"
    printf '[%s] completed %s\n' "$name" "$(date --iso-8601=seconds)"
}

wait_for_gpu() {
    local stage="$1" pids own_pids pid
    command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi unavailable before GPU stage $stage"
    while true; do
        pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || fail "GPU process query failed before $stage"
        # Exclude this shell and its ancestors if they are ever reported by the driver.
        own_pids="$$ $PPID"
        pid="$PPID"
        while [[ "$pid" -gt 1 ]]; do
            pid="$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d '[:space:]')"
            [[ -n "$pid" ]] || break
            own_pids+=" $pid"
        done
        local busy=()
        while IFS= read -r pid; do
            pid="${pid//[[:space:]]/}"
            [[ -n "$pid" ]] || continue
            [[ " $own_pids " == *" $pid "* ]] || busy+=("$pid")
        done <<< "$pids"
        if ((${#busy[@]} == 0)); then
            return
        fi
        printf '[%s] NVIDIA compute processes active (%s); waiting without signaling them (%s)\n' \
            "$stage" "${busy[*]}" "$(date --iso-8601=seconds)"
        sleep 15
    done
}

printf 'Post-SfM pipeline starting; run=%s\n' "$RUN"
[[ -f "$RUN/pose_diagnostics.json" ]] || fail 'pose_diagnostics.json is absent; wait for SfM to finish successfully before running this script'
if pgrep -af '[s]fm_stage.py|[l]aunch_sfm.sh' >/dev/null; then
    fail 'SfM launcher/stage is still running; invoke this script only after launch_sfm.sh exits'
fi
[[ -d "$RUN/sfm/undistorted/images" ]] || fail 'registered undistorted images are missing'
[[ -x "$PYTHON" && -x "$MVSA_PYTHON" ]] || fail 'required Python environment missing'
[[ -d "$SILICA_UPSTREAM/src/silica_core" && -f "$SILICA_UPSTREAM/src/silica_core/infer.py" ]] || fail "SILICA source missing under $SILICA_UPSTREAM"
[[ -f "$SILICA_ENV/pyproject.toml" ]] || fail "SILICA environment project missing: $SILICA_ENV"
[[ -d "$SILICA_WEIGHTS" && -d "$MVSA_REPO" && -d "$MVSA_WEIGHTS" ]] || fail 'configured model repo or weights directory is missing'
(cd "$MVSA_REPO" && PYTHONPATH="$MVSA_REPO:$MVSA_REPO/src${PYTHONPATH:+:$PYTHONPATH}" "$MVSA_PYTHON" -c 'import cv2, numpy, torch, hubconf') || fail 'MVSA environment/imports unavailable'
(cd "$SILICA_ENV" && PYTHONPATH="$SILICA_UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}" UV_NO_SYNC=1 uv run --project "$SILICA_ENV" --locked --group reflectives python -c 'import silica_core.infer') || fail 'SILICA locked environment/import unavailable'

# Refuse untracked partial outputs; stages that have a completion record are resumable.
for pair in "official_silica:$PREDICTIONS" "fresh_alignment:$DATASET" "normal_3dgs:$TRAIN_OUTPUT"; do
    stage="${pair%%:*}"
    output="${pair#*:}"
    if [[ -e "$output" ]] && ! grep -Fxq "$stage=complete" "$STATE_FILE" 2>/dev/null; then
        fail "output exists but stage has no completion record; refusing destructive resume: $output"
    fi
done

export PYTHONPATH="$PLANES_SRC${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1
run_stage fresh_geometry_export "$PYTHON" "$SCRIPT_DIR/fresh_geometry.py" export "$RUN"
run_stage mvsanywhere "$MVSA_PYTHON" /home/utkarsh/r2-wt/planes/spacegen/scripts/mvsanywhere_infer.py "$RUN" --repo "$MVSA_REPO" --weights "$MVSA_WEIGHTS"
run_stage floor_estimation "$PYTHON" "$SCRIPT_DIR/fresh_geometry.py" floor "$RUN"

# Compute raw DA2 maps from precisely the images registered by this fresh solve.
run_stage da2_depth "$PYTHON" -c 'from pathlib import Path; from spacegen.config import DepthConfig; from spacegen.depth import compute_depth; from spacegen.sfm.solve import load_solution; run=Path("'"$RUN"'"); solution=load_solution(run/"sfm", run/"frames", min_points=0, admission_policy="all_registered"); paths=[Path(p) for p in solution.image_paths]; assert paths and all(p.is_file() for p in paths); compute_depth(paths, run/"depth", DepthConfig(), device="cuda:0")'

run_stage official_silica "$PYTHON" "$SCRIPT_DIR/fresh_targets.py" silica --run "$RUN" --output "$PREDICTIONS" --upstream "$SILICA_UPSTREAM" --environment "$SILICA_ENV" --weights "$SILICA_WEIGHTS"
run_stage fresh_alignment "$PYTHON" "$SCRIPT_DIR/fresh_targets.py" align --run "$RUN" --predictions "$PREDICTIONS" --output "$DATASET" --depth-source "$DEPTH_SRC"
run_stage trainer_validation "$PYTHON" "$SCRIPT_DIR/train_3dgs.py" --run "$RUN" --dataset "$DATASET" --output "$TRAIN_OUTPUT" --prior-units sfm --validate-only

export PYTHONPATH="$PLANES_SRC:$SCRIPT_DIR/../splat-adapter${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions}"
run_stage trainer_runtime_imports "$PYTHON" -c 'import sys, torch, gsplat; from pathlib import Path; print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available()); version="py{}{}_cu{}".format(sys.version_info.major, sys.version_info.minor, torch.version.cuda.replace(".", "")); p=Path.home()/".cache/torch_extensions"/version/"gsplat_cuda/gsplat_cuda.so"; print("cached gsplat", p, p.is_file())'
run_stage normal_3dgs "$PYTHON" "$SCRIPT_DIR/train_3dgs.py" --run "$RUN" --dataset "$DATASET" --output "$TRAIN_OUTPUT" --prior-units sfm
printf '\nPIPELINE COMPLETE: trainer returned successfully at %s\n' "$(date --iso-8601=seconds)"
