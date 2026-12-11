"""Versioned QAD checkpoints and compatibility with historical training weights."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError

from .default import QUANT_FORMAT_CONFIGS, TASK_IMGSZ
from .validate import infer_task_from_weights, parse_imgsz

QAD_SCHEMA_VERSION = 1
QAD_STATE_KEYS = {"modelopt_state", "model_state_dict"}


@dataclass(frozen=True)
class Checkpoint:
    task: str
    is_quantized: bool
    payload: dict
    imgsz: tuple[int, int] | None = None
    quant_format: str | None = None


def checkpoint_quant_format(payload):
    """Resolve the recorded ModelOpt quantization format, defaulting legacy checkpoints to int8."""
    quantization = payload.get("quantization") if isinstance(payload, Mapping) else None
    quant_format = (
        quantization.get("quant_format", "int8")
        if isinstance(quantization, Mapping)
        else "int8"
    )
    if quant_format not in QUANT_FORMAT_CONFIGS:
        raise ValueError(f"unsupported QAD quantization format: {quant_format!r}")
    return quant_format


def _legacy_task(payload, weights, task):
    from_model = None
    model = payload.get("ema") or payload.get("model")
    if model is not None:
        from_model = getattr(model, "task", None)
    task_name = (
        payload.get("model_task")
        or from_model
        or (payload.get("train_args") or {}).get("task")
    )
    if task_name is None:
        model_yaml = payload.get("model_yaml") or getattr(model, "yaml", None) or {}
        head = model_yaml.get("head") or []
        if head:
            module = head[-1][2]
            task_name = {
                "Detect": "detect",
                "Classify": "classify",
                "Segment": "segment",
                "Pose": "pose",
                "OBB": "obb",
            }.get(module)
    return task_name or task or infer_task_from_weights(weights)


def read_checkpoint(weights, *, task=None, trust_checkpoint=False, task_override=False):
    """Load one checkpoint and resolve its task and export metadata."""
    import torch

    weights = Path(weights).resolve()
    try:
        payload = torch.load(weights, map_location="cpu", weights_only=True)
    except UnpicklingError as exc:
        if not trust_checkpoint:
            raise ValueError(
                "checkpoint requires full deserialization; use --trust-checkpoint only for a trusted file"
            ) from exc
        payload = torch.load(weights, map_location="cpu", weights_only=False)

    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain a dictionary")
    is_quantized = QAD_STATE_KEYS <= payload.keys()
    imgsz = None
    if "schema_version" in payload or payload.get("checkpoint_type") == "qad":
        version = payload.get("schema_version")
        if type(version) is not int or version != QAD_SCHEMA_VERSION:
            raise ValueError(f"unsupported QAD checkpoint schema version: {version!r}")
        required = {
            "model_task",
            "model_yaml",
            "model_names",
            "model_channels",
            "model_fused",
            "imgsz",
            "quantization",
            "library_versions",
            "logit_affine",
        }
        if (
            payload.get("checkpoint_type") != "qad"
            or not is_quantized
            or not required <= payload.keys()
        ):
            raise ValueError("incomplete QAD checkpoint")
        affine = payload["logit_affine"]
        if (
            not all(
                isinstance(payload[key], Mapping)
                for key in (
                    "modelopt_state",
                    "model_state_dict",
                    "model_yaml",
                    "quantization",
                    "library_versions",
                )
            )
            or not isinstance(affine, Mapping)
            or type(affine.get("folded")) is not bool
            or (affine["folded"] and not {"a", "b"} <= affine.keys())
        ):
            raise ValueError("invalid QAD checkpoint metadata")
        task_name = (
            task if task_override and task is not None else payload["model_task"]
        )
        imgsz = parse_imgsz(payload["imgsz"])
    else:
        if not is_quantized and not (payload.get("ema") or payload.get("model")):
            raise ValueError(
                "checkpoint must contain a QAD state or an Ultralytics model"
            )
        task_name = (
            task
            if task_override and task is not None
            else _legacy_task(payload, weights, task)
        )

    if not isinstance(task_name, str) or task_name not in TASK_IMGSZ:
        raise ValueError(f"unsupported checkpoint task: {task_name!r}")
    if task is not None and task_name != task:
        raise ValueError(f"checkpoint task is {task_name!r}, expected {task!r}")
    quant_format = checkpoint_quant_format(payload) if is_quantized else None
    return Checkpoint(task_name, is_quantized, payload, imgsz, quant_format)
