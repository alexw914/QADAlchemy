"""ONNX export implementations for YOLO detection models (FP32 and ModelOpt INT8 QDQ)."""

from argparse import Namespace
from pathlib import Path

from core.utils import WORKSPACE, ensure_env

from .onnx import export_verified_onnx, restore_and_export_qad


def load_detector(weights):
    ensure_env()
    from ultralytics.nn.tasks import DetectionModel, load_checkpoint

    model, _ = load_checkpoint(weights, device="cpu", fuse=False)
    if type(model) is not DetectionModel or model.model[-1].end2end:
        raise ValueError("--weights must contain a standard YOLO box detection model")
    return model.cpu().float().eval()


def export_detect_onnx(model, output, imgsz, *, layout, quantized=False):
    import torch

    class DetectionOutputs(torch.nn.Module):
        def __init__(self, detector):
            super().__init__()
            self.detector = detector

        def forward(self, images):
            decoded, branches = self.detector(images)
            return tuple(branches) if layout == "raw" else decoded

    h, w = imgsz if isinstance(imgsz, (tuple, list)) else (imgsz, imgsz)
    strides = [int(stride) for stride in model.stride]
    if strides != [8, 16, 32] or h % 32 or w % 32:
        raise ValueError("export requires P3/P4/P5 and image height/width divisible by 32")

    head = model.model[-1]
    if layout == "raw":
        channels = 4 * head.reg_max + head.nc
        expected = [
            (name, (1, channels, h // stride, w // stride))
            for name, stride in zip(("p3", "p4", "p5"), strides)
        ]
    elif layout == "nms":
        expected = [("output0", (1, 32, 6))]
    else:
        positions = sum((h // stride) * (w // stride) for stride in strides)
        expected = [("output0", (1, 4 + head.nc, positions))]

    model = model.cpu().float().eval()
    if layout == "nms":
        import torchvision  # Register torchvision operators before tracing.
        from ultralytics.engine.exporter import NMSModel

        options = Namespace(
            format="onnx", dynamic=False, batch=1, max_det=32, conf=0.25,
            iou=0.7, agnostic_nms=False, opset=17, int8=quantized,
        )
        wrapper = NMSModel(model, options).eval()
    else:
        wrapper = DetectionOutputs(model).eval()

    metadata = None if layout == "raw" else {
        "task": "detect",
        "stride": str(max(strides)),
        "batch": "1",
        "imgsz": str([h, w]),
        "names": str(model.names),
        "args": str({"nms": layout == "nms", "dynamic": False}),
        "channels": "3",
    }
    export_verified_onnx(
        wrapper, output, imgsz,
        expected_outputs=expected,
        quantized=quantized,
        require_op="NonMaxSuppression" if layout == "nms" else None,
        metadata=metadata,
    )


def export_detect_qad_onnx(weights, fp32, qdq, imgsz, *, layout, payload=None):
    ensure_env()
    import modelopt.torch.quantization as mtq
    import torch
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import YAML

    checkpoint = weights.resolve()
    if payload is None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not {"modelopt_state", "model_state_dict"} <= payload.keys():
        raise ValueError("--weights must contain a valid QAD checkpoint")

    model_yaml = payload.get("model_yaml")
    if model_yaml is not None:
        detector = DetectionModel(model_yaml, ch=payload.get("model_channels", 3), verbose=False)
        if "model_names" in payload:
            detector.names = payload["model_names"]
    else:
        # Earlier checkpoints stored only tensors and quantizer state.
        run_dir = checkpoint.parent.parent if checkpoint.parent.name == "weights" else checkpoint.parent
        run_args = run_dir / "args.yaml"
        if not run_args.is_file():
            raise ValueError(f"older QAD checkpoint needs its original run configuration: {run_args}")
        original = Path(YAML.load(run_args).get("model") or "")
        if not original.is_absolute():
            candidates = (run_dir / original, WORKSPACE.parent / original)
            original = next((path for path in candidates if path.is_file()), candidates[0])
        if not original.is_file():
            raise ValueError(f"original FP32 checkpoint recorded in {run_args} was not found: {original}")
        detector = load_detector(original)

    def disable_head_dfl(model):
        head = model.model[-1]
        mtq.disable_quantizer(head.dfl, "*")
        mtq.disable_quantizer(head, "*output_quantizer")

    restore_and_export_qad(
        detector, payload, fp32, qdq,
        export_fn=lambda m, out, quantized: export_detect_onnx(m, out, imgsz, layout=layout, quantized=quantized),
        before_export=disable_head_dfl,
    )
