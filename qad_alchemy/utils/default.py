"""Centralized workspace paths and default hyperparameters by task and QAD mode."""

from pathlib import Path

_SOURCE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = _SOURCE_ROOT if (_SOURCE_ROOT / "config" / "models").is_dir() else Path.cwd()

TASK_IMGSZ = {
    "detect": 1280,
    "classify": 640,
    "obb": 1024,
    "segment": 640,
    "pose": 640,
}
SUPPORTED_TASKS = tuple(TASK_IMGSZ)
QUANT_FORMAT_CONFIGS = {
    "int8": "INT8_DEFAULT_CFG",
    "fp8": "FP8_DEFAULT_CFG",
}
SUPPORTED_QUANT_FORMATS = tuple(QUANT_FORMAT_CONFIGS)

TRAIN_DEFAULTS = {
    "epochs": 100,
    "batch": 64,
    "device": "0",
    "workers": 8,
    "seed": 42,
    "amp": True,
}

QAD_DEFAULTS = {
    "epochs": 10,
    "batch": 32,
    "device": "0",
    "workers": 8,
    "seed": 42,
    "calib_batches": 32,
    "calib_method": "max",
    "patience": 0,
    "warmup_epochs": 0.0,
    "strategy": "full",
    "quant_format": "int8",
    "effective_bits": 12,
    "score_batches": 16,
    "task_weight": 0.0,
    "kd_cls": 1.0,
    "kd_feat": 1.0,
    "kd_dfl": 1.0,
    "kd_task": 1.0,
    "kd_gamma": 1.0,
    "kd_temperature": 1.0,
    "align_score": 0.25,
    "align_min_score": 0.01,
    "align_match_iou": 0.6,
    "align_nms_iou": 0.45,
    "align_batches": 0,
}

QAD_MODE_DEFAULTS = {
    "standard": {
        "lr0": 5e-5,
        "lrf": 0.05,
        "weight_decay": 1e-4,
        "bn": "train",
    },
    "distill": {
        "lr0": 2e-5,
        "lrf": 0.1,
        "weight_decay": 0.0,
        "bn": "frozen",
    },
}
