"""Model export implementations and dispatch by task and backend."""

from pathlib import Path

from core.checkpoint import read_checkpoint
from core.utils import TASK_IMGSZ, parse_imgsz

from .task.classify import export_classify_onnx, export_classify_qad_onnx, load_classifier
from .task.detect import export_detect_onnx, export_detect_qad_onnx, load_detector
from .onnx import ONNXOptions, inspect_checkpoint, resolve_export_paths

EXPORTERS = {
    ("detect", "onnx"): (load_detector, export_detect_onnx, export_detect_qad_onnx),
    ("classify", "onnx"): (load_classifier, export_classify_onnx, export_classify_qad_onnx),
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
    """Export an FP32 or ModelOpt INT8 QAD checkpoint to the requested backend."""
    weights = Path(weights)
    checkpoint = read_checkpoint(weights, task=task, trust_checkpoint=trust_checkpoint, task_override=True)
    task, is_quantized, payload = checkpoint.task, checkpoint.is_quantized, checkpoint.payload
    imgsz = parse_imgsz(imgsz if imgsz is not None else checkpoint.imgsz or TASK_IMGSZ[task])
    if task != "detect" and layout != "normal":
        raise ValueError("--format is only supported for detect checkpoints")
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
    )

    export_options = {"layout": layout} if task == "detect" else {}
    if is_quantized:
        export_qad(
            weights, fp32, qdq, imgsz, payload=payload, trust_checkpoint=trust_checkpoint,
            options=options, **export_options,
        )
    else:
        export_fp32(load_fp32(weights, payload=payload), fp32, imgsz, options=options, **export_options)

    return fp32, qdq


__all__ = [
    "export_classify_onnx",
    "export_classify_qad_onnx",
    "export_detect_onnx",
    "export_detect_qad_onnx",
    "export_model",
    "inspect_checkpoint",
    "load_classifier",
    "load_detector",
    "resolve_export_paths",
]
