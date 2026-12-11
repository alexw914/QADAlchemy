"""ONNX export implementations for Ultralytics classification models (FP32 and ModelOpt INT8 QDQ)."""

from copy import deepcopy

from qadalchemy.utils.checkpoint import QAD_STATE_KEYS, read_checkpoint

from ..onnx import (
    ONNXOptions,
    export_verified_onnx,
    prepare_fp32_model,
    restore_and_export_qad,
)


def load_classifier(weights, *, payload=None, trust_checkpoint=False):
    from ultralytics.nn.tasks import ClassificationModel

    if payload is None:
        payload = read_checkpoint(
            weights, task="classify", trust_checkpoint=trust_checkpoint
        ).payload
    model = payload.get("ema") or payload.get("model")
    if not isinstance(model, ClassificationModel):
        raise ValueError("--weights must contain an Ultralytics classification model")
    return prepare_fp32_model(weights, payload)


def export_classify_onnx(
    model, output, imgsz, *, quantized=False, quant_format="int8", options=ONNXOptions()
):
    import torch

    class ClassificationOutput(torch.nn.Module):
        def __init__(self, classifier):
            super().__init__()
            self.classifier = classifier
            self.num_classes = len(classifier.names)

        def forward(self, images):
            probabilities, _ = self.classifier(images)
            batch = images.shape[0] if options.dynamic else options.batch
            return probabilities.reshape(batch, self.num_classes)

    h, w = imgsz if isinstance(imgsz, (tuple, list)) else (imgsz, imgsz)
    wrapper = ClassificationOutput(model.cpu().float().eval()).eval()
    export_verified_onnx(
        wrapper,
        output,
        (h, w),
        expected_outputs=[("output0", (options.batch, len(model.names)))],
        quantized=quantized,
        quant_format=quant_format,
        check_input_signature=True,
        metadata={
            "task": "classify",
            "batch": str(options.batch),
            "imgsz": str([h, w]),
            "names": str(model.names),
            "args": str({"dynamic": options.dynamic}),
            "channels": "3",
        },
        options=options,
        dynamic_axes={"images": {0: "batch"}, "output0": {0: "batch"}}
        if options.dynamic
        else None,
    )


def export_classify_qad_onnx(
    weights,
    fp32,
    qdq,
    imgsz,
    *,
    payload=None,
    trust_checkpoint=False,
    options=ONNXOptions(),
):
    from ultralytics.nn.tasks import ClassificationModel

    if payload is None:
        payload = read_checkpoint(
            weights, task="classify", trust_checkpoint=trust_checkpoint
        ).payload
    if not (QAD_STATE_KEYS | {"model_yaml", "model_names"}) <= payload.keys():
        raise ValueError("--weights must contain a valid classification QAD checkpoint")

    model_yaml = deepcopy(payload["model_yaml"])
    # The checkpoint supplies all model tensors, including TorchVision weights.
    for _, _, module, arguments in model_yaml["backbone"] + model_yaml["head"]:
        if module == "TorchVision":
            arguments[2] = None

    names = payload["model_names"]
    model = ClassificationModel(
        model_yaml, ch=payload.get("model_channels", 3), nc=len(names), verbose=False
    )
    model.names = names
    restore_and_export_qad(
        model,
        payload,
        fp32,
        qdq,
        export_fn=lambda m, out, quantized, quant_format="int8": export_classify_onnx(
            m,
            out,
            imgsz,
            quantized=quantized,
            quant_format=quant_format,
            options=options,
        ),
        strict=True,
    )
