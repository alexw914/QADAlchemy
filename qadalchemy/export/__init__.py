"""Model export implementations and dispatch by task and backend."""

from pathlib import Path

from qadalchemy.utils.checkpoint import read_checkpoint
from qadalchemy.utils import TASK_IMGSZ, parse_imgsz

from .task.classify import (
    export_classify_onnx,
    export_classify_qad_onnx,
    load_classifier,
)
from .task.detect import export_detect_onnx, export_detect_qad_onnx, load_detector
from .task.obb import export_obb_onnx, export_obb_qad_onnx, load_obb_model
from .task.pose import export_pose_onnx, export_pose_qad_onnx, load_pose_model
from .task.segment import (
    export_segment_onnx,
    export_segment_qad_onnx,
    load_segment_model,
)
from .onnx import ONNXOptions, inspect_checkpoint, resolve_export_paths

EXPORTERS = {
    ("detect", "onnx"): (load_detector, export_detect_onnx, export_detect_qad_onnx),
    ("classify", "onnx"): (
        load_classifier,
        export_classify_onnx,
        export_classify_qad_onnx,
    ),
    ("obb", "onnx"): (load_obb_model, export_obb_onnx, export_obb_qad_onnx),
    ("segment", "onnx"): (
        load_segment_model,
        export_segment_onnx,
        export_segment_qad_onnx,
    ),
    ("pose", "onnx"): (load_pose_model, export_pose_onnx, export_pose_qad_onnx),
}


def export_model(
    weights,
    imgsz=None,
    *,
    task=None,
    backend="onnx",
    layout="normal",
    fp32_output=None,
    qdq_output=None,
    trust_checkpoint=False,
    options=ONNXOptions(),
):
    """Export an FP32 or ModelOpt INT8/FP8 QAD checkpoint to the requested backend."""
    weights = Path(weights)
    checkpoint = read_checkpoint(
        weights, task=task, trust_checkpoint=trust_checkpoint, task_override=True
    )
    task, is_quantized, payload = (
        checkpoint.task,
        checkpoint.is_quantized,
        checkpoint.payload,
    )
    imgsz = parse_imgsz(
        imgsz if imgsz is not None else checkpoint.imgsz or TASK_IMGSZ[task]
    )
    if task == "classify" and layout != "normal":
        raise ValueError("--format is not supported for classify checkpoints")
    if task != "detect" and layout == "nms":
        raise ValueError(
            f"--format 'nms' is only supported for detect checkpoints, not {task!r}"
        )
    handlers = EXPORTERS.get((task, backend))
    if handlers is None:
        raise ValueError(f"unsupported export backend {backend!r} for task {task!r}")
    load_fp32, export_fp32, export_qad = handlers
    fp32, qdq = resolve_export_paths(
        weights,
        is_quantized=is_quantized,
        fp32_output=fp32_output,
        qdq_output=qdq_output,
        layout=layout,
        quant_format=checkpoint.quant_format or "int8",
    )

    export_options = {"layout": layout} if task != "classify" else {}
    if is_quantized:
        export_qad(
            weights,
            fp32,
            qdq,
            imgsz,
            payload=payload,
            trust_checkpoint=trust_checkpoint,
            options=options,
            **export_options,
        )
    else:
        export_fp32(
            load_fp32(weights, payload=payload),
            fp32,
            imgsz,
            options=options,
            **export_options,
        )

    return fp32, qdq


__all__ = [
    "export_classify_onnx",
    "export_classify_qad_onnx",
    "export_detect_onnx",
    "export_detect_qad_onnx",
    "export_model",
    "export_obb_onnx",
    "export_obb_qad_onnx",
    "export_pose_onnx",
    "export_pose_qad_onnx",
    "export_segment_onnx",
    "export_segment_qad_onnx",
    "inspect_checkpoint",
    "load_classifier",
    "load_detector",
    "load_obb_model",
    "load_pose_model",
    "load_segment_model",
    "resolve_export_paths",
]
