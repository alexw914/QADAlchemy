#!/usr/bin/env bash
set -euo pipefail

STAGE="$1"; shift
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPTS_DIR/.." && pwd)"
PYTHON="${PYTHON:-$([[ -x "$WORKSPACE/.venv/bin/python" ]] && echo "$WORKSPACE/.venv/bin/python" || command -v python3)}"

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/${STAGE}.sh <task> [extra ${STAGE}.py args...]" >&2
  exit 1
fi

TASK_NAME="$1"; shift
CFG="$SCRIPTS_DIR/config/${TASK_NAME}.json"
[[ -f "$CFG" ]] || { echo "Config not found: $CFG" >&2; exit 1; }

cd "$WORKSPACE"
command=("$PYTHON" "$STAGE.py" --config "$CFG" "$@")
printf '+'
printf ' %q' "${command[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" != "1" ]]; then
  exec "${command[@]}"
fi
