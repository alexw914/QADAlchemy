"""Train a floating-point Ultralytics model."""

import argparse
import os
from pathlib import Path

from qadalchemy.utils import (
    SUPPORTED_TASKS,
    TASK_IMGSZ,
    TRAIN_DEFAULTS,
    WORKSPACE,
    nonnegative_int,
    parse_devices,
    positive_int,
    resolve_task_project,
    validate_dataset,
)
from qadalchemy.utils.config import parse_stage_args
from qadalchemy.utils.evaluate import evaluate_test_split


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "--task", choices=SUPPORTED_TASKS, required=True, help="Model task type"
    )
    required.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Dataset YAML or class-folder directory (classify)",
    )
    required.add_argument("--model", required=True, help="Model YAML or pretrained .pt")

    optional = parser.add_argument_group("optional overrides and switches")
    optional.add_argument("--name", help="Override the generated run name")
    optional.add_argument(
        "--imgsz",
        type=positive_int,
        default=None,
        help="Input image size (default: TASK_IMGSZ)",
    )
    optional.add_argument("--config", type=Path, help="JSON stage preset")

    defaults = parser.add_argument_group("arguments with defaults")
    defaults.add_argument("--project", type=Path, default=WORKSPACE / "runs")
    defaults.add_argument(
        "--epochs", type=positive_int, default=TRAIN_DEFAULTS["epochs"]
    )
    defaults.add_argument(
        "--batch",
        type=positive_int,
        default=TRAIN_DEFAULTS["batch"],
        help="Total batch size",
    )
    defaults.add_argument(
        "--device", default=TRAIN_DEFAULTS["device"], help="GPU indices or cpu"
    )
    defaults.add_argument(
        "--workers", type=nonnegative_int, default=TRAIN_DEFAULTS["workers"]
    )
    defaults.add_argument("--seed", type=int, default=TRAIN_DEFAULTS["seed"])
    defaults.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=TRAIN_DEFAULTS["amp"]
    )

    args = parse_stage_args(parser, "train")
    del args.config

    try:
        data = validate_dataset(args.data, args.task)
        args.device, devices = parse_devices(args.device, args.batch)
    except ValueError as exc:
        parser.error(str(exc))
    if Path(args.model).is_file():
        args.model = str(Path(args.model).resolve())

    dataset_name = data.name
    if args.task != "classify":
        dataset_name = (
            data.parent.name if data.stem in {"data", "dataset"} else data.stem
        )
    model_name = Path(args.model).stem.rstrip(".")
    args.imgsz = args.imgsz or TASK_IMGSZ[args.task]
    args.data = str(data)
    args.project = resolve_task_project(args.project, args.task)
    args.name = args.name or f"{dataset_name}-{model_name}"
    args.exist_ok = False
    return parser, args, devices


def main():
    _, args, devices = parse_args()
    from ultralytics import YOLO

    model = YOLO(args.model, task=args.task)
    model.train(**vars(args))
    if int(os.environ.get("RANK", -1)) in (-1, 0):
        evaluate_test_split(model.trainer, args, devices)


if __name__ == "__main__":
    main()
