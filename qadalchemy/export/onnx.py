"""Shared ONNX export, verification, and ModelOpt QAT checkpoint restoration helpers."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from qadalchemy.utils.checkpoint import checkpoint_quant_format, read_checkpoint

QUANTIZED_ONNX_OPS = {
    "int8": {"QuantizeLinear", "DequantizeLinear"},
    "fp8": {"TRT_FP8QuantizeLinear", "TRT_FP8DequantizeLinear"},
}


@dataclass(frozen=True)
class ONNXOptions:
    opset: int = 17
    batch: int = 1
    dynamic: bool = False
    max_det: int = 32
    conf: float = 0.25
    iou: float = 0.7


def inspect_checkpoint(weights, *, trust_checkpoint=False):
    """Return whether a checkpoint is QAD and its payload if quantized."""
    checkpoint = read_checkpoint(weights, trust_checkpoint=trust_checkpoint)
    return (
        checkpoint.is_quantized,
        checkpoint.payload if checkpoint.is_quantized else None,
    )


def prepare_fp32_model(weights, payload):
    """Prepare the already-deserialized Ultralytics model for export."""
    from torch import nn, tensor
    from ultralytics.utils import DEFAULT_CFG_DICT

    model = (payload.get("ema") or payload["model"]).cpu().float().eval()
    model.args = {**DEFAULT_CFG_DICT, **(payload.get("train_args") or {})}
    model.pt_path = str(weights)
    if not hasattr(model, "stride"):
        model.stride = tensor([32.0])
    for module in model.modules():
        if hasattr(module, "inplace"):
            module.inplace = True
        elif isinstance(module, nn.Upsample) and not hasattr(
            module, "recompute_scale_factor"
        ):
            module.recompute_scale_factor = None
    return model


def output_path(weights, precision, layout="normal"):
    suffix = "" if layout == "normal" else f".{layout}"
    return weights.with_suffix(f".{precision}{suffix}.onnx")


def resolve_export_paths(
    weights,
    *,
    is_quantized,
    fp32_output,
    qdq_output,
    layout="normal",
    quant_format="int8",
):
    if fp32_output is not None and fp32_output.suffix != ".onnx":
        raise ValueError("FP32 output must end in .onnx")
    if not is_quantized:
        if qdq_output is not None:
            raise ValueError(
                "--qdq-output is only supported for quantized QAD checkpoints"
            )
        return fp32_output or output_path(weights, "fp32", layout), None

    if quant_format not in QUANTIZED_ONNX_OPS:
        raise ValueError(f"unsupported QAD quantization format: {quant_format!r}")
    qdq = qdq_output or output_path(weights, quant_format, layout)
    if qdq.suffix != ".onnx" or (
        fp32_output is not None and qdq.resolve() == fp32_output.resolve()
    ):
        raise ValueError("QDQ and FP32 outputs must be distinct .onnx paths")
    return fp32_output, qdq


def export_verified_onnx(
    wrapper,
    output,
    imgsz,
    *,
    expected_outputs,
    quantized=False,
    quant_format="int8",
    check_input_signature=False,
    require_op=None,
    metadata=None,
    options=ONNXOptions(),
    dynamic_axes=None,
):
    import onnx
    import torch

    h, w = imgsz if isinstance(imgsz, (tuple, list)) else (imgsz, imgsz)
    names = [name for name, _ in expected_outputs]
    example = torch.zeros(options.batch, 3, h, w)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                example,
                str(temporary),
                opset_version=options.opset,
                dynamo=False,
                external_data=False,
                input_names=["images"],
                output_names=names,
                dynamic_axes=dynamic_axes,
            )

        graph = onnx.load(temporary)
        onnx.checker.check_model(graph, full_check=True)

        if dynamic_axes:
            for value in (*graph.graph.input, *graph.graph.output):
                for axis, symbol in dynamic_axes.get(value.name, {}).items():
                    if value.type.tensor_type.shape.dim[axis].dim_param != symbol:
                        raise RuntimeError(
                            f"Unexpected dynamic ONNX dimension: {value.name}[{axis}]"
                        )
        elif check_input_signature:
            actual_in = [
                (
                    v.name,
                    v.type.tensor_type.elem_type,
                    tuple(d.dim_value for d in v.type.tensor_type.shape.dim),
                )
                for v in graph.graph.input
            ]
            if actual_in != [("images", onnx.TensorProto.FLOAT, tuple(example.shape))]:
                raise RuntimeError(f"Unexpected ONNX input signature: {actual_in}")
            actual_out = [
                (
                    v.name,
                    v.type.tensor_type.elem_type,
                    tuple(d.dim_value for d in v.type.tensor_type.shape.dim),
                )
                for v in graph.graph.output
            ]
            expected_typed = [
                (name, onnx.TensorProto.FLOAT, shape)
                for name, shape in expected_outputs
            ]
            if actual_out != expected_typed:
                raise RuntimeError(f"Unexpected ONNX output signature: {actual_out}")
        else:
            actual_out = [
                (v.name, tuple(d.dim_value for d in v.type.tensor_type.shape.dim))
                for v in graph.graph.output
            ]
            if actual_out != expected_outputs:
                raise RuntimeError(f"Unexpected ONNX outputs: {actual_out}")

        if quant_format not in QUANTIZED_ONNX_OPS:
            raise ValueError(f"unsupported QAD quantization format: {quant_format!r}")
        all_qdq = set().union(*QUANTIZED_ONNX_OPS.values())
        actual_qdq = {node.op_type for node in graph.graph.node} & all_qdq
        expected_qdq = QUANTIZED_ONNX_OPS[quant_format] if quantized else set()
        if actual_qdq != expected_qdq:
            raise RuntimeError(
                f"Unexpected ONNX quantization operators: {sorted(actual_qdq)}"
            )

        if require_op and not any(
            node.op_type == require_op for node in graph.graph.node
        ):
            raise RuntimeError(
                f"ONNX export is missing required operator: {require_op}"
            )

        if metadata:
            onnx.helper.set_model_props(graph, metadata)
            onnx.save(graph, temporary)
        temporary.replace(output)
    print(f"Exported {output}")


def restore_and_export_qad(
    model, payload, fp32, qdq, export_fn, *, strict=True, before_export=None
):
    import modelopt.torch.opt as mto
    import modelopt.torch.quantization as mtq

    if payload.get("model_fused", False):
        model.fuse(verbose=False)
    model = mto.restore_from_modelopt_state(model, payload["modelopt_state"])
    model.load_state_dict(payload["model_state_dict"], strict=strict)
    if before_export is not None:
        before_export(model)
    quant_format = checkpoint_quant_format(payload)
    export_fn(model, qdq, quantized=True, quant_format=quant_format)
    if fp32 is not None:
        mtq.disable_quantizer(model, "*")
        export_fn(model, fp32, quantized=False, quant_format=quant_format)
