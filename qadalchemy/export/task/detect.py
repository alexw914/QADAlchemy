"""ONNX export implementations for YOLO detection models (FP32 and ModelOpt INT8 QDQ)."""

from argparse import Namespace
from pathlib import Path

from qadalchemy.utils.checkpoint import QAD_STATE_KEYS, read_checkpoint
from qadalchemy.utils import WORKSPACE

from ..onnx import (
    ONNXOptions,
    export_verified_onnx,
    prepare_fp32_model,
    restore_and_export_qad,
)


def load_detector(weights, *, payload=None, trust_checkpoint=False):
    from ultralytics.nn.tasks import DetectionModel

    if payload is None:
        payload = read_checkpoint(
            weights, task="detect", trust_checkpoint=trust_checkpoint
        ).payload
    model = payload.get("ema") or payload.get("model")
    if type(model) is not DetectionModel or model.model[-1].end2end:
        raise ValueError("--weights must contain a standard YOLO box detection model")
    model = prepare_fp32_model(weights, payload)
    model.task = "detect"
    return model


def export_detect_onnx(
    model,
    output,
    imgsz,
    *,
    layout,
    quantized=False,
    quant_format="int8",
    options=ONNXOptions(),
):
    import torch

    class DetectionOutputs(torch.nn.Module):
        def __init__(self, detector):
            super().__init__()
            self.detector = detector

        def forward(self, images):
            decoded, branches = self.detector(images)
            if layout != "raw":
                return decoded
            if not isinstance(branches, dict):
                return tuple(branches)
            raw = torch.cat((branches["boxes"], branches["scores"]), dim=1)
            maps = branches["feats"]
            levels = raw.split(
                [feat.shape[-2] * feat.shape[-1] for feat in maps], dim=-1
            )
            return tuple(
                level.reshape(images.shape[0], raw.shape[1], *feat.shape[-2:])
                for level, feat in zip(levels, maps)
            )

    h, w = imgsz if isinstance(imgsz, (tuple, list)) else (imgsz, imgsz)
    strides = [int(stride) for stride in model.stride]
    if not strides or any(
        stride <= 0 or h % stride or w % stride for stride in strides
    ):
        raise ValueError(
            f"input height and width must be divisible by the detection strides {strides}"
        )

    head = model.model[-1]
    if layout == "raw":
        channels = 4 * head.reg_max + head.nc
        expected = [
            (
                f"p{stride.bit_length() - 1}"
                if stride.bit_count() == 1
                else f"stride{stride}",
                (options.batch, channels, h // stride, w // stride),
            )
            for stride in strides
        ]
    elif layout == "nms":
        if options.batch != 1 or options.dynamic:
            raise ValueError("NMS export requires fixed shapes and batch 1")
        expected = [("output0", (1, options.max_det, 6))]
    else:
        positions = sum((h // stride) * (w // stride) for stride in strides)
        expected = [("output0", (options.batch, 4 + head.nc, positions))]

    model = model.cpu().float().eval()
    if layout == "nms":
        import torchvision  # Register torchvision operators before tracing.
        from ultralytics.engine.exporter import NMSModel

        nms_args = Namespace(
            format="onnx",
            dynamic=False,
            batch=1,
            max_det=options.max_det,
            conf=options.conf,
            iou=options.iou,
            agnostic_nms=False,
            opset=options.opset,
            int8=quantized,
        )
        wrapper = NMSModel(model, nms_args).eval()
    else:
        wrapper = DetectionOutputs(model).eval()

    metadata = (
        None
        if layout == "raw"
        else {
            "task": "detect",
            "stride": str(max(strides)),
            "batch": str(options.batch),
            "imgsz": str([h, w]),
            "names": str(model.names),
            "args": str({"nms": layout == "nms", "dynamic": options.dynamic}),
            "channels": "3",
        }
    )
    dynamic_axes = None
    if options.dynamic:
        dynamic_axes = {"images": {0: "batch", 2: "height", 3: "width"}}
        dynamic_axes.update(
            {
                name: {0: "batch", 2: f"{name}_height", 3: f"{name}_width"}
                for name, _ in expected
            }
            if layout == "raw"
            else {"output0": {0: "batch", 2: "anchors"}}
        )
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
            require_op="NonMaxSuppression" if layout == "nms" else None,
            metadata=metadata,
            options=options,
            dynamic_axes=dynamic_axes,
        )
    finally:
        head.dynamic = previous_dynamic


def export_detect_qad_onnx(
    weights,
    fp32,
    qdq,
    imgsz,
    *,
    layout,
    payload=None,
    trust_checkpoint=False,
    options=ONNXOptions(),
):
    import modelopt.torch.quantization as mtq
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import YAML

    checkpoint = weights.resolve()
    if payload is None:
        payload = read_checkpoint(
            checkpoint, task="detect", trust_checkpoint=trust_checkpoint
        ).payload
    if not QAD_STATE_KEYS <= payload.keys():
        raise ValueError("--weights must contain a valid QAD checkpoint")

    model_yaml = payload.get("model_yaml")
    if model_yaml is not None:
        detector = DetectionModel(
            model_yaml, ch=payload.get("model_channels", 3), verbose=False
        )
        if "model_names" in payload:
            detector.names = payload["model_names"]
    else:
        # Earlier checkpoints stored only tensors and quantizer state.
        run_dir = (
            checkpoint.parent.parent
            if checkpoint.parent.name == "weights"
            else checkpoint.parent
        )
        run_args = run_dir / "args.yaml"
        if not run_args.is_file():
            raise ValueError(
                f"older QAD checkpoint needs its original run configuration: {run_args}"
            )
        original = Path(YAML.load(run_args).get("model") or "")
        if not original.is_absolute():
            candidates = (
                run_dir / original,
                WORKSPACE / original,
                WORKSPACE.parent / original,
            )
            original = next(
                (path for path in candidates if path.is_file()), candidates[0]
            )
        if not original.is_file():
            raise ValueError(
                f"original FP32 checkpoint recorded in {run_args} was not found: {original}"
            )
        detector = load_detector(original, trust_checkpoint=trust_checkpoint)
    detector.task = "detect"

    def disable_head_dfl(model):
        head = model.model[-1]
        mtq.disable_quantizer(head.dfl, "*")
        mtq.disable_quantizer(head, "*output_quantizer")

    restore_and_export_qad(
        detector,
        payload,
        fp32,
        qdq,
        export_fn=lambda m, out, quantized, quant_format="int8": export_detect_onnx(
            m,
            out,
            imgsz,
            layout=layout,
            quantized=quantized,
            quant_format=quant_format,
            options=options,
        ),
        before_export=disable_head_dfl,
    )
