"""Train a floating-point Ultralytics model."""

import argparse
import json
import os
from pathlib import Path

from core.utils import (
    SUPPORTED_TASKS,
    TASK_IMGSZ,
    TRAIN_DEFAULTS,
    WORKSPACE,
    ensure_env,
    install_dataloader_cleanup_fix,
    nonnegative_int,
    parse_devices,
    positive_int,
    resolve_task_project,
    validate_task_dataset,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=SUPPORTED_TASKS, required=True, help="Model task type")
    parser.add_argument("--data", required=True, type=Path, help="Dataset YAML (detect) or class-folder dir (classify)")
    parser.add_argument("--model", required=True, help="Model YAML or pretrained .pt")
    parser.add_argument("--project", type=Path, default=WORKSPACE / "runs")
    parser.add_argument("--name", help="Override the generated run name")
    parser.add_argument("--epochs", type=positive_int, default=TRAIN_DEFAULTS["epochs"])
    parser.add_argument("--imgsz", type=positive_int, default=None, help="Input image size (default: TASK_IMGSZ)")
    parser.add_argument("--batch", type=positive_int, default=TRAIN_DEFAULTS["batch"], help="Total batch size")
    parser.add_argument("--device", default=TRAIN_DEFAULTS["device"], help="GPU indices or cpu")
    parser.add_argument("--workers", type=nonnegative_int, default=TRAIN_DEFAULTS["workers"])
    parser.add_argument("--seed", type=int, default=TRAIN_DEFAULTS["seed"])
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=TRAIN_DEFAULTS["amp"])
    args = parser.parse_args()

    try:
        data = validate_task_dataset(args.data, args.task)
        args.device, devices = parse_devices(args.device, args.batch)
    except ValueError as exc:
        parser.error(str(exc))
    if Path(args.model).is_file():
        args.model = str(Path(args.model).resolve())

    dataset_name = data.parent.name if data.is_file() and data.stem in {"data", "dataset"} else data.stem if data.is_file() else data.name
    model_name = Path(args.model).stem.rstrip(".")
    if args.task == "classify" and model_name.endswith("-cls"):
        model_name = model_name[:-4]
    args.imgsz = args.imgsz or TASK_IMGSZ[args.task]
    args.data = str(data)
    args.project = resolve_task_project(args.project, args.task)
    args.name = args.name or f"{dataset_name}-{model_name}"
    args.exist_ok = False
    return parser, args, devices


def has_test_split(data, task):
    """Return True if the dataset provides a valid test split."""
    if task == "detect":
        from ultralytics.data.utils import check_det_dataset

        test = check_det_dataset(str(data), autodownload=False).get("test")
        test_paths = [test] if isinstance(test, str) else list(test) if test else []
        return bool(test_paths) and all(Path(p).exists() for p in test_paths)
    if task == "classify":
        test_dir = Path(data) / "test"
        return test_dir.is_dir() and any(p.is_dir() for p in test_dir.iterdir())
    return False


def evaluate_test_split(trainer, args, devices):
    """Run final evaluation on the test split if present and save test/metrics.json."""
    if not has_test_split(args.data, args.task):
        print(f"[test] No test split found for {args.data}; skipping test evaluation.", flush=True)
        return

    run_dir = Path(trainer.save_dir)
    best = Path(trainer.best)
    ckpt = best if best.is_file() else Path(trainer.last)
    if not ckpt.is_file():
        print(f"[test] Checkpoint not found under {run_dir}; skipping test evaluation.", flush=True)
        return

    from ultralytics import YOLO

    eval_device = devices[0]
    eval_batch = max(1, args.batch // len(devices))
    use_half = bool(args.amp) and eval_device != "cpu"
    print(f"[test] Evaluating {ckpt} on test split (device={eval_device}, batch={eval_batch}, half={use_half})...", flush=True)

    metrics = YOLO(str(ckpt), task=args.task).val(
        data=args.data,
        split="test",
        imgsz=args.imgsz,
        batch=eval_batch,
        device=eval_device,
        workers=args.workers,
        half=use_half,
        plots=False,
        project=str(run_dir),
        name="test",
        exist_ok=True,
    )
    results_dict = {key: float(value) for key, value in metrics.results_dict.items()}
    result = {
        "task": args.task,
        "split": "test",
        "checkpoint": str(ckpt),
        "data": args.data,
        "imgsz": args.imgsz,
        "batch": eval_batch,
        "backend": "PyTorch FP16" if use_half else "PyTorch FP32",
        "metrics": results_dict,
    }
    output = run_dir / "test" / "metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[test] Final test metrics: {json.dumps(results_dict)}", flush=True)
    print(f"[test] Saved {output}", flush=True)


def main():
    parser, args, devices = parse_args()
    ensure_env()
    install_dataloader_cleanup_fix()
    from ultralytics import YOLO

    model = YOLO(args.model, task=args.task)
    model.train(**vars(args))
    if int(os.environ.get("RANK", -1)) in (-1, 0):
        evaluate_test_split(model.trainer, args, devices)


if __name__ == "__main__":
    main()
