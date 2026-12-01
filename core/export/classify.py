"""ONNX export implementations for Ultralytics classification models (FP32 and ModelOpt INT8 QDQ)."""

from copy import deepcopy

from core.utils import ensure_env

from .onnx import export_verified_onnx, restore_and_export_qad


def load_classifier(weights):
    ensure_env()
    from ultralytics.nn.tasks import ClassificationModel, load_checkpoint

    model, _ = load_checkpoint(weights, device="cpu", fuse=False)
    if not isinstance(model, ClassificationModel):
        raise ValueError("--weights must contain an Ultralytics classification model")
    return model


def export_classify_onnx(model, output, imgsz, *, quantized=False):
    import torch

    class ClassificationOutput(torch.nn.Module):
        def __init__(self, classifier):
            super().__init__()
            self.classifier = classifier
            self.num_classes = len(classifier.names)

        def forward(self, images):
            probabilities, _ = self.classifier(images)
            # Make the fixed batch explicit for backbones that export symbolic shapes.
            return probabilities.reshape(1, self.num_classes)

    h, w = imgsz if isinstance(imgsz, (tuple, list)) else (imgsz, imgsz)
    wrapper = ClassificationOutput(model.cpu().float().eval()).eval()
    export_verified_onnx(
        wrapper, output, (h, w),
        expected_outputs=[("output0", (1, len(model.names)))],
        quantized=quantized,
        check_input_signature=True,
        metadata={
            "task": "classify",
            "batch": "1",
            "imgsz": str([h, w]),
            "names": str(model.names),
            "args": str({"dynamic": False}),
            "channels": "3",
        },
    )


def export_classify_qad_onnx(weights, fp32, qdq, imgsz, *, payload=None):
    ensure_env()
    import torch
    from ultralytics.nn.tasks import ClassificationModel

    if payload is None:
        payload = torch.load(weights, map_location="cpu", weights_only=True)
    required = {"modelopt_state", "model_state_dict", "model_yaml", "model_names"}
    if not isinstance(payload, dict) or payload.get("model_task") != "classify" or not required <= payload.keys():
        raise ValueError("--weights must contain a valid classification QAD checkpoint")

    model_yaml = deepcopy(payload["model_yaml"])
    # The checkpoint supplies all model tensors, including TorchVision weights.
    for _, _, module, arguments in model_yaml["backbone"] + model_yaml["head"]:
        if module == "TorchVision":
            arguments[2] = None

    names = payload["model_names"]
    model = ClassificationModel(model_yaml, ch=payload.get("model_channels", 3), nc=len(names), verbose=False)
    model.names = names
    restore_and_export_qad(
        model, payload, fp32, qdq,
        export_fn=lambda m, out, quantized: export_classify_onnx(m, out, imgsz, quantized=quantized),
        strict=True,
    )
