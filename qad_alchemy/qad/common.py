"""Shared ModelOpt INT8 QAT CLI finalization, distributed launch, and trainer config helpers."""

import json
import os
import subprocess
import sys
from pathlib import Path

from qad_alchemy.utils import reserve_run_dir


def save_run_config(run, args, trainer_args=None):
    """Record toolkit options and effective Ultralytics overrides alongside the run."""
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    world_size = len(args.device.split(","))
    per_rank_batch = args.batch // world_size
    record = {
        "format": "qad-run",
        "options": vars(args),
        "calibration_sampling": "distributed-shuffled" if world_size > 1 else "single-device-shuffled",
        "auto_search_batch": per_rank_batch if args.strategy == "auto" else None,
        "world_size": world_size,
        "global_batch": args.batch,
        "per_rank_batch": per_rank_batch,
    }
    if trainer_args is not None:
        record["effective_trainer_args"] = vars(trainer_args)
    target = run / "qad_config.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, default=str, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)


def launch_qad_distributed(args, devices):
    world_size = len(devices)
    run = reserve_run_dir(args.project, args.name)
    args.name = run.name
    args.exist_ok = True
    save_run_config(run, args)
    plan_path = run / "qad_config.json"

    command = [sys.executable, "-m"]
    worker = ["qad_alchemy.qad.worker", str(plan_path)]
    if args.strategy == "auto":
        status = subprocess.call([*command, *worker, "--search"])
        if status:
            return status
    return subprocess.call([
        *command, "torch.distributed.run", "--standalone", "--nproc_per_node",
        str(world_size), "--module", *worker,
    ])


def dispatch_qad_main(script_path, parse_args_fn, run_training_fn):
    parser, args, devices = parse_args_fn()
    world_size = len(devices)
    if "LOCAL_RANK" in os.environ:
        if args.strategy == "auto":
            parser.error(f"Launch {Path(script_path).name} directly to run auto search before torchrun")
        if world_size < 2 or int(os.environ.get("WORLD_SIZE", "1")) != world_size:
            parser.error("torchrun process count must equal the number of selected GPUs")
    elif world_size > 1:
        return launch_qad_distributed(args, devices)

    return run_training_fn(args, world_size, False, None)


def run_yolo_trainer(trainer_type, args, world_size, search_only, config_path, setup_distillation=None):
    overrides = dict(mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0, erasing=0.0)
    if args.fraction is not None:
        overrides["fraction"] = args.fraction
    return run_trainer(trainer_type, args, world_size, search_only, config_path, setup_distillation, **overrides)


def run_trainer(trainer_type, args, world_size, search_only, config_path, setup_distillation=None, **task_overrides):
    """Run a task trainer with shared callbacks and process-group cleanup."""
    import torch.distributed as dist
    from ultralytics.utils import RANK

    overrides = {
        "data": args.data,
        "project": args.project,
        "name": args.name,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "seed": args.seed,
        "exist_ok": args.exist_ok,
        "model": str(args.weights.resolve()),
        "task": args.task,
        "mode": "train",
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "lrf": args.lrf,
        "cos_lr": True,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "warmup_bias_lr": 0.0,
        "amp": False,
        "compile": False,
        "resume": False,
        "val": True,
        "save": True,
        "patience": args.patience,
        **task_overrides,
    }
    try:
        trainer = trainer_type(
            qad_args=args, world_size=world_size, search_only=search_only,
            config_path=config_path, overrides=overrides,
        )
        if search_only:
            trainer.setup_model()
            return
        if RANK in (-1, 0):
            trainer.add_callback("on_train_start", lambda t: save_run_config(t.save_dir, args, t.args))
        if args.distill and setup_distillation is not None:
            trainer.add_callback("on_train_start", lambda t: setup_distillation(t, args))
        trainer.train()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
