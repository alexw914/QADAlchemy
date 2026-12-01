#!/usr/bin/env bash
set -euo pipefail

STAGE="$1"; shift
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPTS_DIR/.." && pwd)"
PYTHON="${PYTHON:-$([[ -x "$WORKSPACE/../.venv/bin/python" ]] && echo "$WORKSPACE/../.venv/bin/python" || echo python3)}"

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/${STAGE}.sh <task> [extra ${STAGE}.py args...]" >&2
  echo "Available configs: $(ls "$SCRIPTS_DIR/config"/*.json | xargs -n1 basename | sed 's/\.json$//' | tr '\n' ' ')" >&2
  exit 1
fi

TASK_NAME="$1"; shift
CFG="$SCRIPTS_DIR/config/${TASK_NAME}.json"
[[ -f "$CFG" ]] || { echo "Config not found: $CFG" >&2; exit 1; }

DRY_RUN="${DRY_RUN:-0}"
cd "$WORKSPACE"

exec "$PYTHON" - "$STAGE" "$CFG" "$PYTHON" "$DRY_RUN" "$@" <<'PY'
import json, os, shlex, sys

stage, cfg_path, python_bin, dry_run, *extra = sys.argv[1:]
cfg = json.loads(open(cfg_path, encoding="utf-8").read())
common = cfg.get("common", {})
section = cfg.get(stage, {})

if stage == "train":
    params = {"task": cfg["task"], **common, **section}
elif stage == "qad":
    params = {**common, **section}
elif stage == "export":
    params = {**({"imgsz": common["imgsz"]} if "imgsz" in common else {}), **section}
else:
    sys.exit(f"Unsupported stage: {stage}")

BOOL_OPTIONAL = {"amp", "fuse_before_quantization"}
cmd = [python_bin, f"{stage}.py"]
for raw_key, val in params.items():
    if val is None or val == "":
        continue
    key = raw_key.replace("-", "_")
    flag = f"--{key.replace('_', '-')}"
    if isinstance(val, bool):
        if key == "logit_calibration":
            if not val:
                cmd.append("--no-logit-calibration")
        elif key in BOOL_OPTIONAL:
            cmd.append(flag if val else f"--no-{key.replace('_', '-')}")
        elif val:
            cmd.append(flag)
    elif isinstance(val, list):
        cmd.append(flag)
        cmd.extend(str(v) for v in val)
    else:
        cmd.extend([flag, str(val)])

cmd.extend(extra)
print("+", shlex.join(cmd), flush=True)
if dry_run == "1":
    sys.exit(0)
os.execv(python_bin, cmd)
PY
