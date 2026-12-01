"""Shared ONNX export, verification, and ModelOpt QAT checkpoint restoration helpers."""

from pathlib import Path
from tempfile import TemporaryDirectory

from core.utils import ensure_env


def inspect_checkpoint(weights):
    """Detect whether a .pt checkpoint is a ModelOpt INT8 QAD checkpoint. Returns (is_quantized, payload_or_none)."""
    ensure_env()
    import torch

    payload = torch.load(weights.resolve(), map_location="cpu", weights_only=False)
    is_quantized = isinstance(payload, dict) and {"modelopt_state", "model_state_dict"} <= payload.keys()
    return is_quantized, (payload if is_quantized else None)


def output_path(weights, precision, layout="normal"):
    suffix = "" if layout == "normal" else f".{layout}"
    return weights.with_suffix(f".{precision}{suffix}.onnx")


def resolve_export_paths(weights, *, is_quantized, fp32_output, qdq_output, layout="normal"):
    fp32 = fp32_output or output_path(weights, "fp32", layout)
    if fp32.suffix != ".onnx":
        raise ValueError("FP32 output must end in .onnx")
    if not is_quantized:
        if qdq_output is not None:
            raise ValueError("--qdq-output is only supported for quantized QAD checkpoints")
        return fp32, None

    qdq = qdq_output or output_path(weights, "int8", layout)
    if qdq.suffix != ".onnx" or qdq.resolve() == fp32.resolve():
        raise ValueError("QDQ and FP32 outputs must be distinct .onnx paths")
    return fp32, qdq


def export_verified_onnx(
    wrapper,
    output,
    imgsz,
    *,
    expected_outputs,
    quantized=False,
    check_input_signature=False,
    require_op=None,
    metadata=None,
):
    import onnx
    import torch

    h, w = imgsz if isinstance(imgsz, (tuple, list)) else (imgsz, imgsz)
    names = [name for name, _ in expected_outputs]
    example = torch.zeros(1, 3, h, w)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        with torch.no_grad():
            torch.onnx.export(
                wrapper, example, str(temporary), opset_version=17, dynamo=False,
                external_data=False, input_names=["images"], output_names=names,
            )

        graph = onnx.load(temporary)
        onnx.checker.check_model(graph, full_check=True)

        if check_input_signature:
            actual_in = [
                (v.name, v.type.tensor_type.elem_type, tuple(d.dim_value for d in v.type.tensor_type.shape.dim))
                for v in graph.graph.input
            ]
            if actual_in != [("images", onnx.TensorProto.FLOAT, tuple(example.shape))]:
                raise RuntimeError(f"Unexpected ONNX input signature: {actual_in}")
            actual_out = [
                (v.name, v.type.tensor_type.elem_type, tuple(d.dim_value for d in v.type.tensor_type.shape.dim))
                for v in graph.graph.output
            ]
            expected_typed = [(name, onnx.TensorProto.FLOAT, shape) for name, shape in expected_outputs]
            if actual_out != expected_typed:
                raise RuntimeError(f"Unexpected ONNX output signature: {actual_out}")
        else:
            actual_out = [
                (v.name, tuple(d.dim_value for d in v.type.tensor_type.shape.dim))
                for v in graph.graph.output
            ]
            if actual_out != expected_outputs:
                raise RuntimeError(f"Unexpected ONNX outputs: {actual_out}")

        qdq = {"QuantizeLinear", "DequantizeLinear"}
        actual_qdq = {node.op_type for node in graph.graph.node} & qdq
        if actual_qdq != (qdq if quantized else set()):
            raise RuntimeError(f"Unexpected ONNX quantization operators: {sorted(actual_qdq)}")

        if require_op and not any(node.op_type == require_op for node in graph.graph.node):
            raise RuntimeError(f"ONNX export is missing required operator: {require_op}")

        if metadata:
            onnx.helper.set_model_props(graph, metadata)
            onnx.save(graph, temporary)
        temporary.replace(output)
    print(f"Exported {output}")


def restore_and_export_qad(model, payload, fp32, qdq, export_fn, *, strict=True, before_export=None):
    import modelopt.torch.opt as mto
    import modelopt.torch.quantization as mtq

    if payload.get("model_fused", False):
        model.fuse(verbose=False)
    model = mto.restore_from_modelopt_state(model, payload["modelopt_state"])
    model.load_state_dict(payload["model_state_dict"], strict=strict)
    if before_export is not None:
        before_export(model)
    export_fn(model, qdq, quantized=True)
    mtq.disable_quantizer(model, "*")
    export_fn(model, fp32, quantized=False)
