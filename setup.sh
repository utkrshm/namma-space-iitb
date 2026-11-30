#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Explicit deployments choose UV_PROJECT_ENVIRONMENT; reuse the established shared
# environment on this development machine. Other machines default to .venv.
SHARED="/home/utkarsh/namma-space-iitb-vyas/spacegen/.venv"
if [[ -n "${UV_PROJECT_ENVIRONMENT:-}" ]]; then
    ENVIRONMENT="$UV_PROJECT_ENVIRONMENT"
elif [[ -x "$SHARED/bin/python" ]]; then
    ENVIRONMENT="$SHARED"
else
    ENVIRONMENT="$ROOT/.venv"
fi
if [[ "$ENVIRONMENT" != /* ]]; then ENVIRONMENT="$ROOT/$ENVIRONMENT"; fi
PYTHON="$ENVIRONMENT/bin/python"
WEIGHTS="${MAKE_TWIN_WEIGHTS:-$ROOT/weights}"
CODE="${MAKE_TWIN_MODEL_CODE:-$ROOT/model-code}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$(dirname "$PYTHON"):$PATH"

if [[ ! -x "$PYTHON" ]]; then
    uv venv --python 3.11 "$ENVIRONMENT"
fi

# Additive install only: never sync/prune or replace packages in a reused environment.
# Frozen requirements include the full installed project closure, not unrelated projects.
"$PYTHON" -m src.models.install_check "$ROOT/requirements.txt"
uv pip install --python "$PYTHON" --requirement "$ROOT/requirements.txt"
# Install the checkout and make-twin console entry point without re-resolving or
# replacing any shared dependency. Keep source imports local to this submission.
uv pip install --python "$PYTHON" --no-deps --editable "$ROOT"
if ! command -v nvcc >/dev/null 2>&1; then
    "$PYTHON" -m src.models.cuda "$CODE/cuda"
    export CUDA_HOME="$CODE/cuda"
    export PATH="$CUDA_HOME/bin:$PATH"
fi
"$PYTHON" -m src.models.runtime
npm --prefix "$ROOT" ci

mkdir -p "$WEIGHTS" "$CODE"
# Do not overwrite locally modified upstream code on reruns.
if [[ ! -d "$CODE/mvsanywhere/.git" ]]; then
    git clone --filter=blob:none --no-checkout \
        https://github.com/nianticlabs/mvsanywhere.git "$CODE/mvsanywhere"
elif [[ -n "$(git -C "$CODE/mvsanywhere" status --porcelain)" ]]; then
    printf 'Refusing to change modified checkout: %s\n' "$CODE/mvsanywhere" >&2
    exit 1
fi
git -C "$CODE/mvsanywhere" checkout --detach 5bd49bba0992aa56060e1aa3bb40b2150b04726f
"$PYTHON" -m src.models.assets --weights "$WEIGHTS"
printf '\nAll model assets: %s\nMVSAnywhere code: %s/mvsanywhere\n' "$WEIGHTS" "$CODE"
printf 'SILICA runs through src.models.silica in the same shared environment.\n'
printf 'SILICA and MVSAnywhere weights have non-commercial license restrictions.\n'
printf 'Run without changing installed dependencies: UV_PROJECT_ENVIRONMENT=%q uv run --locked --no-sync make-twin --help\n' "$ENVIRONMENT"
