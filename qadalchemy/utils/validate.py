"""Shared CLI argument and dataset validation helpers."""

import argparse
import math
from pathlib import Path

from .default import SUPPORTED_TASKS


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative finite number")
    return number


def probability(value):
    number = float(value)
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError("expected a value in (0, 1)")
    return number


def parse_imgsz(value):
    """Parse imgsz as (height, width) from an int, (h, w) pair, or CLI tokens like ['1280'], ['736', '1280'], ['736,1280']."""
    if isinstance(value, int):
        dims = [value]
    elif isinstance(value, str):
        dims = [
            part.strip()
            for part in value.replace("x", ",").replace("X", ",").split(",")
            if part.strip()
        ]
    elif isinstance(value, (list, tuple)):
        dims = []
        for item in value:
            if isinstance(item, int):
                dims.append(item)
            else:
                dims.extend(
                    part.strip()
                    for part in str(item).replace("x", ",").replace("X", ",").split(",")
                    if part.strip()
                )
    else:
        raise ValueError(f"invalid --imgsz value: {value!r}")

    try:
        nums = [int(d) for d in dims]
    except ValueError as exc:
        raise ValueError(f"--imgsz must contain positive integers: {value!r}") from exc
    if len(nums) == 1:
        nums = [nums[0], nums[0]]
    if len(nums) != 2 or nums[0] < 1 or nums[1] < 1:
        raise ValueError(
            f"--imgsz expects 1 or 2 positive integers (H [W]), got: {value!r}"
        )
    return (nums[0], nums[1])


def parse_devices(device_str, batch):
    devices = [d.strip() for d in device_str.split(",")]
    if devices != ["cpu"]:
        if any(not d.isdecimal() for d in devices):
            raise ValueError(
                "--device must be cpu or a comma-separated list of GPU indices"
            )
        devices = [str(int(d)) for d in devices]
        if len(set(devices)) != len(devices):
            raise ValueError("GPU indices must be distinct")
    if batch % len(devices):
        raise ValueError("--batch must be divisible by the number of GPUs")
    return ",".join(devices), devices


def validate_classify_dataset(data_path):
    data = data_path.resolve()
    class_sets = []
    for split in ("train", "val"):
        directory = data / split
        if not directory.is_dir():
            raise ValueError(f"dataset split not found: {directory}")
        class_sets.append({p.name for p in directory.iterdir() if p.is_dir()})
    if not class_sets[0] or class_sets[0] != class_sets[1]:
        raise ValueError("train and val must have the same non-empty class directories")
    return data


def validate_dataset(data_path, task):
    """Validate dataset path for the given task and return the resolved Path."""
    if task in SUPPORTED_TASKS and task != "classify":
        if not data_path.is_file():
            raise ValueError(f"dataset YAML not found: {data_path}")
        return data_path.resolve()
    if task == "classify":
        return validate_classify_dataset(data_path)
    raise ValueError(f"unsupported task: {task}")


def resolve_task_project(project_path, task):
    """Resolve project directory and append task subdirectory unless already nested."""
    project = project_path.resolve()
    return str(project if project.name == task else project / task)


def infer_task_from_weights(weights_path):
    """Infer a legacy checkpoint task from run metadata or the directory hierarchy."""
    resolved = weights_path.resolve()
    run_dir = (
        resolved.parent.parent if resolved.parent.name == "weights" else resolved.parent
    )
    args_yaml = run_dir / "args.yaml"
    if args_yaml.is_file():
        import yaml

        config = yaml.safe_load(args_yaml.read_text(encoding="utf-8"))
        task = config.get("task") if isinstance(config, dict) else None
        if isinstance(task, str) and task:
            return task

    for parent in resolved.parents:
        if parent.name in SUPPORTED_TASKS:
            return parent.name

    tasks_str = "/".join(SUPPORTED_TASKS)
    raise ValueError(
        f"cannot infer task from checkpoint path: {weights_path} "
        f"(expected a path under a {tasks_str} run directory)"
    )


def has_test_split(data, task):
    """Return True if the dataset provides a valid test split."""
    if task in SUPPORTED_TASKS and task != "classify":
        from ultralytics.data.utils import check_det_dataset

        test = check_det_dataset(str(data), autodownload=False).get("test")
        test_paths = [test] if isinstance(test, str) else list(test) if test else []
        return bool(test_paths) and all(Path(p).exists() for p in test_paths)
    if task == "classify":
        test_dir = Path(data) / "test"
        return test_dir.is_dir() and any(p.is_dir() for p in test_dir.iterdir())
    return False
