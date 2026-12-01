"""Shared ModelOpt INT8 QAT CLI finalization, distributed launch, and trainer config helpers."""

import os
import subprocess
import sys
from pathlib import Path

from core.utils import reserve_run_dir


def launch_qad_distributed(script_path, args, devices):
    world_size = len(devices)
    run = reserve_run_dir(args.project, args.name)
    run_args = [*sys.argv[1:], "--project", str(run.parent), "--name", run.name]
    env = {**os.environ, "QAD_RESERVED_RUN": str(run)}
    script = str(Path(script_path).resolve())

    if args.strategy == "auto":
        config_file = run / "auto_quantize_config.pt"
        search_status = subprocess.call(
            [
                sys.executable, script, *run_args, "--device", devices[0],
                "--batch", str(args.batch // world_size),
            ],
            env={**env, "QAD_SEARCH_ONLY": "1", "QAD_AUTO_CONFIG": str(config_file)},
        )
        if search_status:
            return search_status
        env["QAD_AUTO_CONFIG"] = str(config_file)

    return subprocess.call(
        [
            sys.executable, "-m", "torch.distributed.run", "--standalone",
            "--nproc_per_node", str(world_size), script, *run_args,
        ],
        env=env,
    )


def dispatch_qad_main(script_path, parse_args_fn, run_training_fn):
    parser, args, devices = parse_args_fn()
    world_size = len(devices)
    search_only = os.environ.get("QAD_SEARCH_ONLY") == "1"
    config_path = os.environ.get("QAD_AUTO_CONFIG")

    if "LOCAL_RANK" in os.environ:
        if args.strategy == "auto" and not config_path:
            parser.error(
                f"Launch multi-GPU auto QAD with {Path(script_path).name} directly so it can run the search first"
            )
        if world_size < 2 or int(os.environ.get("WORLD_SIZE", "1")) != world_size:
            parser.error("torchrun process count must equal the number of selected GPUs")
    elif world_size > 1:
        return launch_qad_distributed(script_path, args, devices)

    reserved_run = os.environ.get("QAD_RESERVED_RUN")
    if reserved_run and Path(reserved_run) == Path(args.project) / args.name:
        args.exist_ok = True

    return run_training_fn(args, world_size, search_only, config_path)


def build_qad_trainer_cfg(args, task, **extra):
    cfg = {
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
        "task": task,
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
    }
    cfg.update(extra)
    return cfg
