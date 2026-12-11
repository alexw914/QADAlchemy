"""Shared ONNX export helpers for YOLO tasks (obb, segment, pose)."""

from qadalchemy.utils.checkpoint import QAD_STATE_KEYS, read_checkpoint

from ..onnx import (
    ONNXOptions,
    export_verified_onnx,
    prepare_fp32_model,
    restore_and_export_qad,
)


def load_yolo_model(weights, *, task, model_type, payload=None, trust_checkpoint=False):
    if payload is None:
        payload = read_checkpoint(
            weights, task=task, trust_checkpoint=trust_checkpoint
        ).payload
    model = payload.get("ema") or payload.get("model")
    if type(model) is not model_type or model.model[-1].end2end:
        raise ValueError(f"--weights must contain a standard Ultralytics {task} model")
    model = prepare_fp32_model(weights, payload)
    model.task = task
    return model


def _level_name(stride):
    return (
        f"p{stride.bit_length() - 1}" if stride.bit_count() == 1 else f"stride{stride}"
    )


def _split_raw_levels(images, tensors, maps):
    import torch

    raw = torch.cat(tensors, dim=1)
    levels = raw.split([feat.shape[-2] * feat.shape[-1] for feat in maps], dim=-1)
    return tuple(
        level.reshape(images.shape[0], raw.shape[1], *feat.shape[-2:])
        for level, feat in zip(levels, maps)
    )


def export_yolo_onnx(
    model,
    output,
    imgsz,
    *,
    task,
    layout="normal",
    quantized=False,
    quant_format="int8",
    options=ONNXOptions(),
):
    import torch

    if layout not in {"normal", "raw"}:
        raise ValueError(
            f"--format {layout!r} is not supported for {task} checkpoints; use 'normal' or 'raw'"
        )

    h, w = imgsz if isinstance(imgsz, (tuple, list)) else (imgsz, imgsz)
    strides = [int(stride) for stride in model.stride]
    if not strides or any(
        stride <= 0 or h % stride or w % stride for stride in strides
    ):
        raise ValueError(
            f"input height and width must be divisible by the {task} strides {strides}"
        )

    head = model.model[-1]
    positions = sum((h // stride) * (w // stride) for stride in strides)
    extra_key = {"obb": "angle", "segment": "mask_coefficient", "pose": "kpts"}[task]
    extra_channels = getattr(head, {"obb": "ne", "segment": "nm", "pose": "nk"}[task])
    proto_h = 2 * (h // strides[0])
    proto_w = 2 * (w // strides[0])

    class YOLOOutputs(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, images):
            decoded, branches = self.inner(images)
            if layout == "normal":
                if task == "segment":
                    return decoded[0], decoded[1]
                return decoded
            levels = _split_raw_levels(
                images,
                (branches["boxes"], branches["scores"], branches[extra_key]),
                branches["feats"],
            )
            if task == "segment":
                return (*levels, branches["proto"])
            return levels

    if layout == "raw":
        channels = 4 * head.reg_max + head.nc + extra_channels
        expected = [
            (_level_name(stride), (options.batch, channels, h // stride, w // stride))
            for stride in strides
        ]
        if task == "segment":
            expected.append(("proto", (options.batch, head.nm, proto_h, proto_w)))
    else:
        expected = [
            ("output0", (options.batch, 4 + head.nc + extra_channels, positions))
        ]
        if task == "segment":
            expected.append(("output1", (options.batch, head.nm, proto_h, proto_w)))

    model = model.cpu().float().eval()
    wrapper = YOLOOutputs(model).eval()

    metadata = None
    if layout != "raw":
        metadata = {
            "task": task,
            "stride": str(max(strides)),
            "batch": str(options.batch),
            "imgsz": str([h, w]),
            "names": str(model.names),
            "args": str({"nms": False, "dynamic": options.dynamic}),
            "channels": "3",
        }
        if task == "pose":
            metadata["kpt_shape"] = str(list(head.kpt_shape))

    dynamic_axes = None
    if options.dynamic:
        dynamic_axes = {"images": {0: "batch", 2: "height", 3: "width"}}
        if layout == "raw":
            for name, _ in expected:
                if name == "proto":
                    dynamic_axes[name] = {
                        0: "batch",
                        2: "proto_height",
                        3: "proto_width",
                    }
                else:
                    dynamic_axes[name] = {
                        0: "batch",
                        2: f"{name}_height",
                        3: f"{name}_width",
                    }
        else:
            dynamic_axes["output0"] = {0: "batch", 2: "anchors"}
            if task == "segment":
                dynamic_axes["output1"] = {
                    0: "batch",
                    2: "proto_height",
                    3: "proto_width",
                }

    previous_dynamic = head.dynamic
    head.dynamic = options.dynamic
    try:
        export_verified_onnx(
            wrapper,
            output,
            imgsz,
            expected_outputs=expected,
            quantized=quantized,
            quant_format=quant_format,
            metadata=metadata,
            options=options,
            dynamic_axes=dynamic_axes,
        )
    finally:
        head.dynamic = previous_dynamic


def export_yolo_qad_onnx(
    weights,
    fp32,
    qdq,
    imgsz,
    *,
    task,
    model_type,
    layout="normal",
    payload=None,
    trust_checkpoint=False,
    options=ONNXOptions(),
):
    import modelopt.torch.quantization as mtq

    checkpoint = weights.resolve()
    if payload is None:
        payload = read_checkpoint(
            checkpoint, task=task, trust_checkpoint=trust_checkpoint
        ).payload
    if not QAD_STATE_KEYS <= payload.keys():
        raise ValueError("--weights must contain a valid QAD checkpoint")

    model_yaml = payload.get("model_yaml")
    if model_yaml is None:
        raise ValueError(
            f"QAD {task} checkpoint is missing model_yaml metadata: {checkpoint}"
        )
    model = model_type(model_yaml, ch=payload.get("model_channels", 3), verbose=False)
    if "model_names" in payload:
        model.names = payload["model_names"]
    model.task = task

    def disable_head_dfl(restored):
        head = restored.model[-1]
        mtq.disable_quantizer(head.dfl, "*")
        mtq.disable_quantizer(head, "*output_quantizer")

    restore_and_export_qad(
        model,
        payload,
        fp32,
        qdq,
        export_fn=lambda m, out, quantized, quant_format="int8": export_yolo_onnx(
            m,
            out,
            imgsz,
            task=task,
            layout=layout,
            quantized=quantized,
            quant_format=quant_format,
            options=options,
        ),
        before_export=disable_head_dfl,
    )
