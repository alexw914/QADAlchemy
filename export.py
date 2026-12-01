"""Export Ultralytics checkpoints (auto-detecting task and FP32 vs ModelOpt INT8 QAD)."""

import argparse
from pathlib import Path

from core.export import export_model
from core.utils import TASK_IMGSZ, infer_task_from_weights, parse_imgsz


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="FP32 training or ModelOpt QAD .pt checkpoint")
    parser.add_argument("--imgsz", nargs="+", default=None, help="Input size H or H W (default: TASK_IMGSZ)")
    parser.add_argument("--backend", choices=("onnx",), default="onnx", help="Export target backend")
    parser.add_argument("--format", choices=("raw", "normal", "nms"), default="normal", help="Detect ONNX layout")
    parser.add_argument("--output", "--fp32-output", dest="fp32_output", type=Path, help="Override FP32 output path")
    parser.add_argument("--qdq-output", type=Path, help="Override INT8 QDQ output path (QAD checkpoints only)")
    args = parser.parse_args(argv)

    if not args.weights.is_file() or args.weights.suffix != ".pt":
        parser.error("--weights must be an existing local .pt file")

    try:
        args.task = infer_task_from_weights(args.weights)
        args.imgsz = parse_imgsz(args.imgsz if args.imgsz is not None else TASK_IMGSZ[args.task])
    except ValueError as exc:
        parser.error(str(exc))

    if args.task != "detect" and args.format != "normal":
        parser.error("--format is only supported for detect checkpoints")
    return parser, args


def main(argv=None):
    parser, args = parse_args(argv)
    try:
        export_model(
            args.weights,
            args.imgsz,
            task=args.task,
            backend=args.backend,
            layout=args.format,
            fp32_output=args.fp32_output,
            qdq_output=args.qdq_output,
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
