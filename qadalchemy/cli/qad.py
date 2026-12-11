"""Calibrate and fine-tune an Ultralytics model with ModelOpt INT8/FP8 QAD (optionally with distillation)."""

import argparse
import sys
from pathlib import Path

from qadalchemy.utils.checkpoint import read_checkpoint
from qadalchemy.qad import QAD_RUNNERS, dispatch_qad_main, run_training
from qadalchemy.utils import (
    QAD_DEFAULTS,
    QAD_MODE_DEFAULTS,
    SUPPORTED_QUANT_FORMATS,
    TASK_IMGSZ,
    WORKSPACE,
    nonnegative_float,
    nonnegative_int,
    parse_devices,
    positive_float,
    positive_int,
    probability,
    resolve_task_project,
    validate_dataset,
)
from qadalchemy.utils.config import parse_stage_args


def _normalize_disabled_layers(patterns):
    normalized = []
    for raw in patterns or ():
        pattern = raw.strip()
        if not pattern:
            raise ValueError("--disabled-layers patterns must be non-empty")
        if not any(ch in pattern for ch in "*?[") and not pattern.endswith(
            "_quantizer"
        ):
            pattern = f"{pattern}.*"
        if pattern not in normalized:
            normalized.append(pattern)
    return normalized


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Dataset YAML or class-folder directory (classify)",
    )
    required.add_argument(
        "--weights",
        required=True,
        type=Path,
        help="Trusted FP32 training checkpoint (best.pt)",
    )

    optional = parser.add_argument_group("optional overrides and switches")
    optional.add_argument(
        "--task",
        choices=tuple(QAD_RUNNERS),
        help="Override task (default: infer from weights)",
    )
    optional.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="Allow full deserialization of trusted weights",
    )
    optional.add_argument("--name", help="Override the generated run name")
    optional.add_argument(
        "--imgsz", type=positive_int, help="Input image size (default: TASK_IMGSZ)"
    )
    optional.add_argument(
        "--distill",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable distillation",
    )
    optional.add_argument(
        "--lr0",
        type=positive_float,
        help="Initial AdamW LR (default: QAD_MODE_DEFAULTS)",
    )
    optional.add_argument(
        "--lrf",
        type=probability,
        help="Final cosine LR fraction (default: QAD_MODE_DEFAULTS)",
    )
    optional.add_argument("--weight-decay", type=nonnegative_float)
    optional.add_argument(
        "--bn", choices=("frozen", "train"), help="BatchNorm stats mode"
    )
    optional.add_argument(
        "--fuse-before-quantization",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    optional.add_argument("--config", type=Path, help="JSON stage preset")

    optional.add_argument(
        "--fraction", type=probability, help="Training dataset fraction for YOLO tasks"
    )
    detect_overrides = parser.add_argument_group("optional detect overrides")
    detect_overrides.add_argument("--min-map50-95", type=float)
    detect_overrides.add_argument("--min-match-iou75", type=probability)

    defaults = parser.add_argument_group("arguments with defaults")
    defaults.add_argument("--project", type=Path, default=WORKSPACE / "runs")
    defaults.add_argument("--epochs", type=positive_int)
    defaults.add_argument("--batch", type=positive_int, help="Total batch size")
    defaults.add_argument("--device", help="GPU indices or cpu")
    defaults.add_argument("--workers", type=nonnegative_int)
    defaults.add_argument("--seed", type=int)
    defaults.add_argument("--calib-batches", type=positive_int)
    defaults.add_argument("--calib-method", choices=("max", "mse"))
    defaults.add_argument("--patience", type=nonnegative_int)
    defaults.add_argument("--warmup-epochs", type=nonnegative_float)
    defaults.add_argument(
        "--quant-format",
        choices=SUPPORTED_QUANT_FORMATS,
        help="ModelOpt quantization format",
    )
    defaults.add_argument(
        "--disabled-layers",
        nargs="+",
        help="Wildcard quantizer or layer patterns to keep in FP32/FP16 (e.g. 'model.22.cv4.*')",
    )

    distill = parser.add_argument_group("distillation (--distill)")
    distill.add_argument("--task-weight", type=nonnegative_float)
    distill.add_argument("--kd-cls", type=nonnegative_float)
    distill.add_argument("--kd-feat", type=nonnegative_float)
    distill.add_argument(
        "--kd-task",
        type=nonnegative_float,
        help="Extra branch KD weight for obb/segment/pose",
    )

    det = parser.add_argument_group("YOLO task arguments with defaults")
    det.add_argument("--kd-dfl", type=nonnegative_float)
    det.add_argument("--kd-gamma", type=nonnegative_float)
    det.add_argument("--align-score", type=probability)
    det.add_argument("--align-min-score", type=probability)
    det.add_argument("--align-match-iou", type=probability)
    det.add_argument("--align-nms-iou", type=probability)
    det.add_argument("--align-batches", type=nonnegative_int)
    det.add_argument(
        "--logit-calibration", action=argparse.BooleanOptionalAction, default=True
    )

    cls = parser.add_argument_group("classify arguments with defaults")
    cls.add_argument(
        "--keep-strong-aug", action=argparse.BooleanOptionalAction, default=False
    )
    cls.add_argument("--kd-temperature", type=positive_float)

    parser.set_defaults(**QAD_DEFAULTS)
    args = parse_stage_args(parser, "qad")
    if args.weights.suffix != ".pt" or not args.weights.is_file():
        parser.error("--weights must point to a local FP32 .pt checkpoint")

    args.weights = args.weights.resolve()
    try:
        args.disabled_layers = _normalize_disabled_layers(args.disabled_layers)
        checkpoint = read_checkpoint(
            args.weights,
            task=args.task,
            trust_checkpoint=args.trust_checkpoint,
            task_override=True,
        )
        if checkpoint.is_quantized:
            raise ValueError("--weights must contain an FP32 training checkpoint")
        args.task = checkpoint.task
        if (
            args.task != "classify"
            and args.distill
            and args.align_min_score >= args.align_score
        ):
            raise ValueError(
                f"--align-min-score ({args.align_min_score:g}) must be < --align-score ({args.align_score:g})"
            )
        args.data = str(validate_dataset(args.data, args.task))
        args.device, devices = parse_devices(args.device, args.batch)
    except ValueError as exc:
        parser.error(str(exc))

    args.imgsz = args.imgsz or TASK_IMGSZ[args.task]
    for key, value in QAD_MODE_DEFAULTS[
        "distill" if args.distill else "standard"
    ].items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    args.project = resolve_task_project(args.project, args.task)
    if args.name is None:
        parent = args.weights.parent
        run_name = parent.parent.name if parent.name == "weights" else parent.name
        fmt_suffix = f"-{args.quant_format}" if args.quant_format != "int8" else ""
        args.name = f"{run_name}-{'qad' if args.distill else 'qat'}{fmt_suffix}"
    args.exist_ok = False
    del args.config
    return parser, args, devices


def main():
    return dispatch_qad_main(__file__, parse_args, run_training)


if __name__ == "__main__":
    sys.exit(main())
