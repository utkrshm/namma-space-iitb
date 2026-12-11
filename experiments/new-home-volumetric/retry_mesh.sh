#!/usr/bin/env bash
# Retry mesh extraction and render comparisons for the completed New Home run.
# All outputs are isolated beneath a fresh retry directory.
set -Eeuo pipefail
IFS=$'\n\t'
export TZ=UTC

SOURCE_RUN=/home/utkarsh/namma-space-iitb-vyas/outputs/openings/new-home-mvsa-silica-originalrgb-20261127T051323Z
TRAIN_SPLAT="$SOURCE_RUN-training/splat"
PYTHON=/home/utkarsh/namma-space-iitb-vyas/spacegen/.venv/bin/python
SPACEGEN_SRC=/home/utkarsh/namma-r2/spacegen/src
MESH_SCRIPT=/home/utkarsh/namma-r2/spacegen/scripts/splat_mesh.py
WRAPPER="$(dirname "$0")/splat_mesh_with_volume.py"

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
RUN="$SOURCE_RUN/mesh-retry-$STAMP"
LOG="$RUN/logs"
COMPARISON_WORKSPACE="$RUN/comparison-workspace"
COMPARISON_OUTPUT="$RUN/comparison"

if [[ -e "$RUN" ]]; then
    printf 'Refusing to overwrite existing retry output: %s\n' "$RUN" >&2
    exit 2
fi
for required in "$SOURCE_RUN/sfm" "$SOURCE_RUN/scene_frame.json" "$TRAIN_SPLAT" \
    "$PYTHON" "$MESH_SCRIPT" "$WRAPPER"; do
    [[ -e "$required" ]] || { printf 'Required input missing: %s\n' "$required" >&2; exit 2; }
done

mkdir -p "$LOG" "$RUN/mesh"
exec > >(tee -a "$LOG/retry.log") 2>&1
log() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
TELEGRAM_BIN=/home/utkarsh/.local/bin/herdr-tg
TELEGRAM_SENDS="$LOG/telegram-sends.log"
telegram_send_file() {
    local kind=$1 path=$2 result status
    [[ -n "${HERDR_PANE_ID:-}" ]] || { log "TELEGRAM_SKIPPED kind=$kind file=$path reason=HERDR_PANE_ID_unset"; return 0; }
    [[ -x "$TELEGRAM_BIN" ]] || { log "TELEGRAM_FAILED kind=$kind file=$path reason=herdr-tg_unavailable"; return 1; }
    if result=$("$TELEGRAM_BIN" send-file --pane "$HERDR_PANE_ID" "$path" 2>&1); then
        status=sent
    else
        status=failed
    fi
    printf '[%s] kind=%s status=%s file=%s result=%q\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$kind" "$status" "$path" "$result" \
        >> "$TELEGRAM_SENDS"
    log "TELEGRAM_$status kind=$kind file=$path result=$result"
    [[ "$status" == sent ]]
}
telegram_send_image() {
    local path=$1 result status
    [[ -n "${HERDR_PANE_ID:-}" ]] || { log "TELEGRAM_SKIPPED kind=image file=$path reason=HERDR_PANE_ID_unset"; return 0; }
    [[ -x "$TELEGRAM_BIN" ]] || { log "TELEGRAM_FAILED kind=image file=$path reason=herdr-tg_unavailable"; return 1; }
    if result=$("$TELEGRAM_BIN" send-image --pane "$HERDR_PANE_ID" "$path" 2>&1); then
        status=sent
    else
        status=failed
    fi
    printf '[%s] kind=image status=%s file=%s result=%q\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$status" "$path" "$result" >> "$TELEGRAM_SENDS"
    log "TELEGRAM_$status kind=image file=$path result=$result"
    [[ "$status" == sent ]]
}
on_exit() {
    local status=$?
    trap - EXIT ERR
    if (( status != 0 )); then
        log "FAILED status=$status log=$LOG/retry.log; forwarding failure log without retry"
        if [[ -n "${HERDR_PANE_ID:-}" ]]; then
            telegram_send_file failure-log "$LOG/retry.log" || true
        else
            log 'TELEGRAM_SKIPPED kind=failure-log reason=HERDR_PANE_ID_unset'
        fi
    fi
    exit "$status"
}
trap on_exit EXIT
trap 'status=$?; log "COMMAND_FAILED status=$status line=$LINENO command=$BASH_COMMAND"; exit "$status"' ERR

wait_for_gpu() {
    command -v nvidia-smi >/dev/null 2>&1 || { log 'BLOCKED: nvidia-smi unavailable'; return 2; }
    local idle_since=0 apps usage now
    while true; do
        apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
        usage=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
        if [[ -z "${apps//[[:space:],]/}" ]] && python3 -c \
            'import sys; rows=[x.strip().rstrip("% ") for x in sys.stdin if x.strip()]; sys.exit(0 if rows and all(int(x) <= 5 for x in rows) else 1)' <<< "$usage"; then
            now=$(date +%s)
            if (( idle_since == 0 )); then idle_since=$now; log 'GPU appears idle; confirming for 30 seconds';
            elif (( now - idle_since >= 30 )); then log 'GPU idle; starting mesh extraction'; return 0; fi
        else
            idle_since=0
            log "GPU busy; waiting without signaling other processes (pids=${apps//$'\n'/,}, utilization=${usage//$'\n'/,})"
        fi
        sleep 10
    done
}

log "source=$SOURCE_RUN splat=$TRAIN_SPLAT output=$RUN"
wait_for_gpu
env PYTHONPATH="$SPACEGEN_SRC${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" "$WRAPPER" \
    --script "$MESH_SCRIPT" "$SOURCE_RUN" --splat "$TRAIN_SPLAT" \
    --frame "$SOURCE_RUN/scene_frame.json" --out "$RUN/mesh" \
    --voxel 0.05 --trunc 0.15 --max-range 8 --margin 0.5 \
    --long-side 320 --web-faces 100000 --device cuda:0 2>&1 | tee "$LOG/mesh-extraction.log"

"$PYTHON" "$(dirname "$0")/validate_mesh_retry.py" "$RUN/mesh" \
    | tee "$LOG/volume-validation.log"

# Create a separate read-only-input workspace in the retry directory. The
# comparison tool writes only to COMPARISON_OUTPUT.
mkdir "$COMPARISON_WORKSPACE"
ln -s "$SOURCE_RUN/sfm" "$COMPARISON_WORKSPACE/sfm"
ln -s "$SOURCE_RUN/scene_frame.json" "$COMPARISON_WORKSPACE/scene_frame.json"
ln -s "$RUN/mesh" "$COMPARISON_WORKSPACE/mesh"
ln -s "$TRAIN_SPLAT" "$COMPARISON_WORKSPACE/splat"
wait_for_gpu view_comparison
env PYTHONPATH="$SPACEGEN_SRC${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" \
    "$(dirname "$0")/compare_views.py" "$COMPARISON_WORKSPACE" \
    --output "$COMPARISON_OUTPUT" --spacegen-root /home/utkarsh/namma-r2/spacegen \
    --device cuda:0 --captured-count 5 --width 640 --height 480 --mesh-face-budget 100000 \
    2>&1 | tee "$LOG/compare-views.log"

"$PYTHON" "$(dirname "$0")/finalize_mesh_retry.py" "$RUN" \
    | tee "$LOG/comparison-validation.log"

# The six previously delivered white-wall images are intentionally excluded.
# Send only this retry's report, two overview panels, and five views of each kind.
telegram_send_file final-report "$RUN/report.json" || true
for image in "$COMPARISON_OUTPUT/overview/top_down.png" \
    "$COMPARISON_OUTPUT/overview/outside.png" \
    "$COMPARISON_OUTPUT"/captured/*_panel.png \
    "$COMPARISON_OUTPUT"/novel/*_panel.png; do
    [[ -s "$image" ]] || { log "TELEGRAM_FAILED kind=image file=$image reason=missing_or_empty"; continue; }
    telegram_send_image "$image" || true
done
log "COMPLETE mesh=$RUN/mesh comparison=$COMPARISON_OUTPUT report=$RUN/report.json telegram_log=$TELEGRAM_SENDS"
