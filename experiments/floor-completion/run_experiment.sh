#!/usr/bin/env bash
set -euo pipefail

if (($# < 1)); then
  printf 'Usage: %s NEW_RUN_DIR [benchmark.py options ...]\n' "$0" >&2
  exit 2
fi

artifact_dir=$1
shift
if [[ -e "$artifact_dir" ]]; then
  printf 'Refusing existing artifact directory: %s\n' "$artifact_dir" >&2
  exit 2
fi
mkdir -p "$(dirname -- "$artifact_dir")"
log_file="${artifact_dir}.run.log"
if [[ -e "$log_file" ]]; then
  printf 'Refusing existing run log: %s\n' "$log_file" >&2
  exit 2
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=/home/utkarsh/r2-wt/depth/spacegen/.venv/bin/python
"$python_bin" "$script_dir/benchmark.py" --output "$artifact_dir" "$@" 2>&1 | tee "$log_file"

if [[ ! -s "$artifact_dir/report.json" || ! -s "$artifact_dir/report.md" || ! -s "$artifact_dir/COMPLETE" ]]; then
  printf 'Stage succeeded but required report artifacts or completion marker are missing; not sending.\n' >&2
  exit 1
fi
mv -- "$log_file" "$artifact_dir/run.log"

if [[ ${SEND_TELEGRAM:-0} == 1 ]]; then
  : "${HERDR_PANE_ID:?HERDR_PANE_ID is required for Telegram delivery}"
  command -v herdr-tg >/dev/null || { printf 'herdr-tg is unavailable; artifacts remain local.\n' >&2; exit 1; }
  # Preserve the caller-provided pane ID through the environment; do not select
  # or override a destination pane in this script.
  for image in "$artifact_dir"/figures/*_floor_overlay.png "$artifact_dir"/figures/top_down_footprint.png; do
    [[ -f "$image" ]] || continue
    herdr-tg send-image "$image" 2>&1 | tee -a "$artifact_dir/run.log"
  done
  herdr-tg send-file "$artifact_dir/report.md" 2>&1 | tee -a "$artifact_dir/run.log"
fi
