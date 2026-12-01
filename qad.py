"""Calibrate and fine-tune an Ultralytics model with ModelOpt INT8 QAT (optionally with distillation)."""

import argparse
import sys
from pathlib import Path

from core.qad import dispatch_qad_main, run_classify_qad, run_detect_qad
from core.utils import (
    QAD_DEFAULTS,
    QAD_MODE_DEFAULTS,
    TASK_IMGSZ,
    WORKSPACE,
    infer_task_from_weights,
    nonnegative_float,
    nonnegative_int,
    parse_devices,
    positive_float,
    positive_int,
    probability,
    resolve_task_project,
    validate_task_dataset,
)

QAD_RUNNERS = {
    "detect": run_detect_qad,
    "classify": run_classify_qad,
}


def parse_args():
    d = QAD_DEFAULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Dataset YAML (detect) or class-folder dir (classify)")
    parser.add_argument("--weights", required=True, type=Path, help="Trusted FP32 training checkpoint (best.pt)")
    parser.add_argument("--project", type=Path, default=WORKSPACE / "runs")
    parser.add_argument("--name", help="Override the generated run name")
    parser.add_argument("--epochs", type=positive_int, default=d["epochs"])
    parser.add_argument("--imgsz", type=positive_int, default=None, help="Input image size (default: TASK_IMGSZ)")
    parser.add_argument("--batch", type=positive_int, default=d["batch"], help="Total batch size")
    parser.add_argument("--device", default=d["device"], help="GPU indices or cpu")
    parser.add_argument("--workers", type=nonnegative_int, default=d["workers"])
    parser.add_argument("--seed", type=int, default=d["seed"])
    parser.add_argument("--distill", action="store_true", help="Enable FP32 teacher-alignment distillation")
    parser.add_argument("--calib-batches", type=positive_int, default=d["calib_batches"])
    parser.add_argument("--calib-method", choices=("max", "mse"), default=d["calib_method"])
    parser.add_argument("--patience", type=nonnegative_int, default=d["patience"])
    parser.add_argument("--lr0", type=positive_float, default=None, help="Initial AdamW LR (default: QAD_MODE_DEFAULTS)")
    parser.add_argument("--lrf", type=probability, default=None, help="Final cosine LR fraction (default: QAD_MODE_DEFAULTS)")
    parser.add_argument("--weight-decay", type=nonnegative_float, default=None)
    parser.add_argument("--warmup-epochs", type=nonnegative_float, default=d["warmup_epochs"])
    parser.add_argument("--bn", choices=("frozen", "train"), default=None, help="BatchNorm stats mode")
    parser.add_argument("--strategy", choices=("full", "backbone", "auto"), default=d["strategy"])
    parser.add_argument("--fuse-before-quantization", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--effective-bits", type=float, default=d["effective_bits"], help="Auto strategy bit budget")
    parser.add_argument("--score-batches", type=positive_int, default=d["score_batches"], help="Auto strategy scoring batches")

    dg = parser.add_argument_group("distillation (--distill)")
    dg.add_argument("--task-weight", type=nonnegative_float, default=d["task_weight"])
    dg.add_argument("--kd-cls", type=nonnegative_float, default=d["kd_cls"])
    dg.add_argument("--kd-feat", type=nonnegative_float, default=d["kd_feat"])

    det = parser.add_argument_group("detect options")
    det.add_argument("--fraction", type=probability, default=None)
    det.add_argument("--kd-dfl", type=nonnegative_float, default=d["kd_dfl"])
    det.add_argument("--kd-gamma", type=nonnegative_float, default=d["kd_gamma"])
    det.add_argument("--align-score", type=probability, default=d["align_score"])
    det.add_argument("--align-min-score", type=probability, default=d["align_min_score"])
    det.add_argument("--align-match-iou", type=probability, default=d["align_match_iou"])
    det.add_argument("--align-nms-iou", type=probability, default=d["align_nms_iou"])
    det.add_argument("--align-batches", type=nonnegative_int, default=d["align_batches"])
    det.add_argument("--no-logit-calibration", dest="logit_calibration", action="store_false")
    det.add_argument("--min-map50-95", type=float, default=None)
    det.add_argument("--min-match-iou75", type=probability, default=None)

    cls = parser.add_argument_group("classify options")
    cls.add_argument("--keep-strong-aug", action="store_true")
    cls.add_argument("--kd-temperature", type=positive_float, default=d["kd_temperature"])

    args = parser.parse_args()
    if args.weights.suffix != ".pt" or not args.weights.is_file():
        parser.error("--weights must point to a local FP32 .pt checkpoint")
    if args.strategy == "auto" and not 8 <= args.effective_bits <= 16:
        parser.error("--effective-bits must be between 8 and 16")

    try:
        args.task = infer_task_from_weights(args.weights)
        if args.task not in QAD_RUNNERS:
            raise ValueError(f"unsupported QAD task: {args.task}")
        if args.task == "detect" and args.distill and args.align_min_score >= args.align_score:
            raise ValueError(f"--align-min-score ({args.align_min_score:g}) must be < --align-score ({args.align_score:g})")
        args.data = str(validate_task_dataset(args.data, args.task))
        args.device, devices = parse_devices(args.device, args.batch)
    except ValueError as exc:
        parser.error(str(exc))

    args.imgsz = args.imgsz or TASK_IMGSZ[args.task]
    for key, value in QAD_MODE_DEFAULTS["distill" if args.distill else "standard"].items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    args.project = resolve_task_project(args.project, args.task)
    if args.name is None:
        parent = args.weights.resolve().parent
        run_name = parent.parent.name if parent.name == "weights" else parent.name
        args.name = f"{run_name}-{'qad' if args.distill else 'qat'}-{args.strategy}"
    args.exist_ok = False
    return parser, args, devices


def run_training(args, world_size, search_only, config_path):
    runner = QAD_RUNNERS.get(args.task)
    if runner is None:
        raise ValueError(f"Unsupported QAD task: {args.task}")
    return runner(args, world_size, search_only, config_path)


def main():
    return dispatch_qad_main(__file__, parse_args, run_training)


if __name__ == "__main__":
    sys.exit(main())
