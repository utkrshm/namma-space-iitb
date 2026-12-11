#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="/home/utkarsh/r2-wt/depth/spacegen/.venv/bin/python"
LOG_DIR="/home/utkarsh/namma-space-iitb-vyas/outputs/openings/actual-sfm-silica-3dgs-v1/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/sfm-stage.log"
export PYTHONPATH="/home/utkarsh/r2-wt/planes/spacegen/src${PYTHONPATH:+:$PYTHONPATH}"

exec > >(tee -a "$LOG_FILE") 2>&1
notify_result() {
    local status=$?
    trap - EXIT
    if [[ -n "${HERDR_PANE_ID:-}" ]]; then
        if command -v herdr-tg >/dev/null 2>&1; then
            printf 'Sending final SfM log to inherited Telegram pane (exit=%s)\n' "$status"
            herdr-tg send-file "$LOG_FILE" || printf 'Telegram delivery failed; log remains at %s\n' "$LOG_FILE"
        else
            printf 'herdr-tg unavailable; log remains at %s\n' "$LOG_FILE"
        fi
    else
        printf 'HERDR_PANE_ID not inherited; skipping Telegram delivery. Log: %s\n' "$LOG_FILE"
    fi
    exit "$status"
}
trap notify_result EXIT

gpu_compute_processes() {
    nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits
}

if ! command -v nvidia-smi >/dev/null 2>&1; then
    printf 'nvidia-smi unavailable; refusing to start GPU work.\n' >&2
    exit 1
fi
printf 'SfM launcher started: %s\n' "$(date --iso-8601=seconds)"
printf 'Python: %s\nLog: %s\n' "$PYTHON" "$LOG_FILE"
while true; do
    if ! gpu_pids="$(gpu_compute_processes)"; then
        printf 'nvidia-smi compute-process query failed; refusing to start GPU work.\n' >&2
        exit 1
    fi
    gpu_pids="$(printf '%s\n' "$gpu_pids" | tr -d '[:space:]')"
    if [[ -z "$gpu_pids" ]]; then
        break
    fi
    printf 'NVIDIA compute processes still active (PIDs: %s); waiting without signaling them (%s)\n' \
        "$gpu_pids" "$(date --iso-8601=seconds)"
    sleep 10
done
printf 'No NVIDIA compute processes reported; starting actual project SfM stage (%s)\n' "$(date --iso-8601=seconds)"
"$PYTHON" "$SCRIPT_DIR/sfm_stage.py"
printf 'SfM stage completed: %s\n' "$(date --iso-8601=seconds)"
