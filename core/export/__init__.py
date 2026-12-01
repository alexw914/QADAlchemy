"""Model export implementations and unified dispatcher (ONNX; extensible to TFLite)."""

from .classify import export_classify_onnx, export_classify_qad_onnx, load_classifier
from .detect import export_detect_onnx, export_detect_qad_onnx, load_detector
from .onnx import inspect_checkpoint, resolve_export_paths


def export_model(
    weights,
    imgsz,
    *,
    task,
    backend="onnx",
    layout="normal",
    fp32_output=None,
    qdq_output=None,
):
    """Export an FP32 or ModelOpt INT8 QAD checkpoint to the requested backend."""
    if backend != "onnx":
        raise ValueError(f"unsupported export backend: {backend}")

    is_quantized, payload = inspect_checkpoint(weights)
    effective_layout = layout if task == "detect" else "normal"
    fp32, qdq = resolve_export_paths(
        weights,
        is_quantized=is_quantized,
        fp32_output=fp32_output,
        qdq_output=qdq_output,
        layout=effective_layout,
    )

    if task == "detect":
        if is_quantized:
            export_detect_qad_onnx(weights, fp32, qdq, imgsz, layout=layout, payload=payload)
        else:
            export_detect_onnx(load_detector(weights), fp32, imgsz, layout=layout)
    elif task == "classify":
        if is_quantized:
            export_classify_qad_onnx(weights, fp32, qdq, imgsz, payload=payload)
        else:
            export_classify_onnx(load_classifier(weights), fp32, imgsz)
    else:
        raise ValueError(f"unsupported export task: {task}")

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
