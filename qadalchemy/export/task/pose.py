"""ONNX export implementations for YOLO pose models (FP32 and ModelOpt INT8 QDQ)."""

from ..onnx import ONNXOptions
from .yolo import export_yolo_onnx, export_yolo_qad_onnx, load_yolo_model


def load_pose_model(weights, *, payload=None, trust_checkpoint=False):
    from ultralytics.nn.tasks import PoseModel

    return load_yolo_model(
        weights,
        task="pose",
        model_type=PoseModel,
        payload=payload,
        trust_checkpoint=trust_checkpoint,
    )


def export_pose_onnx(
    model,
    output,
    imgsz,
    *,
    layout="normal",
    quantized=False,
    quant_format="int8",
    options=ONNXOptions(),
):
    return export_yolo_onnx(
        model,
        output,
        imgsz,
        task="pose",
        layout=layout,
        quantized=quantized,
        quant_format=quant_format,
        options=options,
    )


def export_pose_qad_onnx(
    weights,
    fp32,
    qdq,
    imgsz,
    *,
    layout="normal",
    payload=None,
    trust_checkpoint=False,
    options=ONNXOptions(),
):
    from ultralytics.nn.tasks import PoseModel

    return export_yolo_qad_onnx(
        weights,
        fp32,
        qdq,
        imgsz,
        task="pose",
        model_type=PoseModel,
        layout=layout,
        payload=payload,
        trust_checkpoint=trust_checkpoint,
        options=options,
    )
