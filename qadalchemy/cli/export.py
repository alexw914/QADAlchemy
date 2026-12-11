"""Export Ultralytics checkpoints (auto-detecting task and FP32 vs ModelOpt INT8/FP8 QAD)."""

import argparse
from pathlib import Path

from qadalchemy.export import export_model
from qadalchemy.export.onnx import ONNXOptions
from qadalchemy.utils import SUPPORTED_TASKS, positive_int, probability
from qadalchemy.utils.config import parse_stage_args


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "--weights",
        required=True,
        type=Path,
        help="FP32 training or ModelOpt QAD .pt checkpoint",
    )

    optional = parser.add_argument_group("optional overrides and switches")
    optional.add_argument(
        "--imgsz",
        nargs="+",
        help="Input size H or H W (default: checkpoint size or task default)",
    )
    optional.add_argument(
        "--task",
        choices=SUPPORTED_TASKS,
        help="Override task (default: infer from weights)",
    )
    optional.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="Allow full deserialization of trusted weights",
    )
    optional.add_argument(
        "--output",
        "--fp32-output",
        dest="fp32_output",
        type=Path,
        help="FP32 output path (opt in to extra FP32 export for QAD checkpoints)",
    )
    optional.add_argument(
        "--qdq-output",
        type=Path,
        help="Override quantized QDQ output path (QAD checkpoints only)",
    )
    optional.add_argument(
        "--dynamic", action=argparse.BooleanOptionalAction, default=False
    )
    optional.add_argument("--config", type=Path, help="JSON stage preset")

    defaults = parser.add_argument_group("arguments with defaults")
    defaults.add_argument(
        "--backend", choices=("onnx",), default="onnx", help="Export target backend"
    )
    defaults.add_argument(
        "--format",
        choices=("raw", "normal", "nms"),
        default="normal",
        help="YOLO ONNX layout (nms: detect only)",
    )
    defaults.add_argument(
        "--opset", type=positive_int, default=17, help="ONNX opset (minimum 17)"
    )
    defaults.add_argument(
        "--batch", type=positive_int, default=1, help="Export example batch size"
    )
    defaults.add_argument(
        "--max-det", type=positive_int, default=32, help="NMS maximum detections"
    )
    defaults.add_argument(
        "--conf", type=probability, default=0.25, help="NMS confidence threshold"
    )
    defaults.add_argument(
        "--iou", type=probability, default=0.7, help="NMS IoU threshold"
    )

    args = parse_stage_args(parser, "export", argv)

    if not args.weights.is_file() or args.weights.suffix != ".pt":
        parser.error("--weights must be an existing local .pt file")
    if args.opset < 17:
        parser.error("--opset must be at least 17")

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
            trust_checkpoint=args.trust_checkpoint,
            options=ONNXOptions(
                args.opset, args.batch, args.dynamic, args.max_det, args.conf, args.iou
            ),
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
