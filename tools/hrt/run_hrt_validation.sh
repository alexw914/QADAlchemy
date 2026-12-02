#!/usr/bin/env bash
# Build TensorRT FP32/QDQ engines with trtexec, run HybridRT inference, and compare results.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
TRTEXEC="${TRTEXEC:-trtexec}"
HRT_VALIDATE="${HRT_VALIDATE:-}"
DRY_RUN="${DRY_RUN:-0}"

usage() {
  cat <<'EOF'
Usage:
  HRT_VALIDATE=/path/to/hrt-validate bash tools/hrt/run_hrt_validation.sh \
    --task {detect|obb|segment|pose|classify} \
    --fp32-onnx MODEL.fp32.onnx \
    --qdq-onnx MODEL.int8.onnx \
    --fp32-config FP32_HRT.json \
    --qdq-config QDQ_HRT.json \
    --images /path/to/val/images \
    --output-dir /path/to/output \
    [--gt /path/to/ground_truth.json] \
    [--quant-format {int8|fp8}] \
    [--name model_id]
EOF
}

TASK="" FP32_ONNX="" QDQ_ONNX="" FP32_CFG="" QDQ_CFG="" IMAGES="" OUT_DIR="" GT="" QUANT_FORMAT="int8" NAME="model"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --task) TASK="$2"; shift 2 ;;
    --fp32-onnx) FP32_ONNX="$2"; shift 2 ;;
    --qdq-onnx) QDQ_ONNX="$2"; shift 2 ;;
    --fp32-config) FP32_CFG="$2"; shift 2 ;;
    --qdq-config) QDQ_CFG="$2"; shift 2 ;;
    --images) IMAGES="$2"; shift 2 ;;
    --output-dir) OUT_DIR="$2"; shift 2 ;;
    --gt) GT="$2"; shift 2 ;;
    --quant-format) QUANT_FORMAT="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

case "$QUANT_FORMAT" in
  int8) TRT_QUANT_FLAG="--int8" ;;
  fp8) TRT_QUANT_FLAG="--fp8" ;;
  *) echo "Unsupported --quant-format: $QUANT_FORMAT" >&2; exit 2 ;;
esac

if [[ -z "$TASK" || -z "$FP32_ONNX" || -z "$QDQ_ONNX" || -z "$FP32_CFG" || -z "$QDQ_CFG" || -z "$IMAGES" || -z "$OUT_DIR" ]]; then
  usage >&2
  exit 2
fi

case "$TASK" in
  detect) COMPARE_SCRIPT="$ROOT/tools/verify_results/compare_detect_results.py" ;;
  obb) COMPARE_SCRIPT="$ROOT/tools/verify_results/compare_rotated_results.py" ;;
  segment) COMPARE_SCRIPT="$ROOT/tools/verify_results/compare_segment_results.py" ;;
  pose) COMPARE_SCRIPT="$ROOT/tools/verify_results/compare_keypoint_results.py" ;;
  classify) COMPARE_SCRIPT="$ROOT/tools/verify_results/compare_classification_results.py" ;;
  *) echo "Unsupported --task: $TASK" >&2; exit 2 ;;
esac

run_cmd() {
  echo "[hrt] $*"
  if [[ "$DRY_RUN" != "1" ]]; then
    "$@"
  fi
}

if [[ "$DRY_RUN" != "1" ]]; then
  if [[ -z "$HRT_VALIDATE" || ! -x "$HRT_VALIDATE" ]]; then
    echo "Set HRT_VALIDATE to HybridRT's executable hrt-validate." >&2
    exit 2
  fi
  command -v "$TRTEXEC" >/dev/null 2>&1 || { echo "trtexec not found: $TRTEXEC" >&2; exit 2; }
  mkdir -p "$OUT_DIR/engines" "$OUT_DIR/predictions" "$OUT_DIR/comparisons"
fi

# 1. Build TensorRT engines (FP32 and quantized QDQ)
run_cmd "$TRTEXEC" --onnx="$FP32_ONNX" --saveEngine="$OUT_DIR/engines/${NAME}_fp32.engine"
run_cmd "$TRTEXEC" --onnx="$QDQ_ONNX" "$TRT_QUANT_FLAG" --saveEngine="$OUT_DIR/engines/${NAME}_qdq.engine"

# 2. Run HybridRT inference (trt backend)
FP32_PRED="$OUT_DIR/predictions/${NAME}_fp32_trt.json"
QDQ_PRED="$OUT_DIR/predictions/${NAME}_qdq_trt.json"
run_cmd "$HRT_VALIDATE" --model "$FP32_CFG" --name "${NAME}_fp32" --engine trt --input "$IMAGES" --output "$FP32_PRED" --preprocess-num 1 --engine-num 1 --postprocess-num 1
run_cmd "$HRT_VALIDATE" --model "$QDQ_CFG" --name "${NAME}_qdq" --engine trt --input "$IMAGES" --output "$QDQ_PRED" --preprocess-num 1 --engine-num 1 --postprocess-num 1

# 3. Compare predictions & plot score distribution
COMPARE_ARGS=(--prediction "$QDQ_PRED" --reference "$FP32_PRED" --output "$OUT_DIR/comparisons/${NAME}_qdq_trt.json")
if [[ -n "$GT" ]]; then
  COMPARE_ARGS+=(--ground-truth "$GT")
fi
run_cmd "$PYTHON" "$COMPARE_SCRIPT" "${COMPARE_ARGS[@]}"

if [[ "$TASK" != "classify" ]]; then
  run_cmd "$PYTHON" "$ROOT/tools/verify_results/plot_score_distribution.py" \
    --series "FP32=$FP32_PRED" \
    --series "QDQ=$QDQ_PRED" \
    --title "$NAME ($TASK)" \
    --output "$OUT_DIR/score_distribution"
fi
