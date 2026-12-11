"""Evaluate trained Ultralytics weights on an optional test split."""

import json
from pathlib import Path

from .validate import has_test_split


def evaluate_test_split(trainer, args, devices):
    """Run final evaluation on the test split if present and save test/metrics.json."""
    if not has_test_split(args.data, args.task):
        print(
            f"[test] No test split found for {args.data}; skipping test evaluation.",
            flush=True,
        )
        return

    run_dir = Path(trainer.save_dir)
    best = Path(trainer.best)
    ckpt = best if best.is_file() else Path(trainer.last)
    if not ckpt.is_file():
        print(
            f"[test] Checkpoint not found under {run_dir}; skipping test evaluation.",
            flush=True,
        )
        return

    from ultralytics import YOLO

    eval_device = devices[0]
    eval_batch = max(1, args.batch // len(devices))
    use_half = bool(args.amp) and eval_device != "cpu"
    print(
        f"[test] Evaluating {ckpt} on test split (device={eval_device}, batch={eval_batch}, half={use_half})...",
        flush=True,
    )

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
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"[test] Final test metrics: {json.dumps(results_dict)}", flush=True)
    print(f"[test] Saved {output}", flush=True)
