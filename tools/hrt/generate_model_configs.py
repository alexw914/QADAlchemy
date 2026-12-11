#!/usr/bin/env python3
"""Generate generic HybridRT TensorRT model configs from a validation manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_POSTPROCESS = {
    "detect": "GeneralDetect",
    "obb": "GeneralRotated",
    "segment": "GeneralYoloSegment",
    "pose": "GeneralYoloPose",
    "classify": "GeneralClassify",
}


def build_postprocess(entry: dict) -> dict:
    task = entry.get("task", "detect")
    postprocess_type = entry.get("postprocess_type") or DEFAULT_POSTPROCESS.get(task)
    if not postprocess_type:
        raise ValueError(f"Unsupported task or missing postprocess_type: {task!r}")

    iou_threshold = float(entry.get("nms_iou", 0.45))
    postprocess: dict = {"type": postprocess_type}
    if task == "classify":
        postprocess["classify_postprocess_type"] = entry.get(
            "classify_postprocess_type", "softmax"
        )
        return postprocess

    postprocess["class_num"] = int(entry["class_num"])
    conf = float(entry.get("postprocess_conf", 0.01 if task == "obb" else 0.001))
    postprocess.update(
        {"confidence_threshold": [conf], "iou_threshold": [iou_threshold]}
    )
    if task == "segment":
        postprocess["mask_threshold"] = float(entry.get("mask_threshold", 0.5))
    elif task == "pose":
        if "keypoint_num" in entry:
            postprocess["keypoint_num"] = int(entry["keypoint_num"])
        postprocess["keypoint_threshold"] = float(entry.get("keypoint_threshold", 0.5))
    return postprocess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Validation manifest JSON describing models and tasks",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=Path(__file__).with_name("model_config.template.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    template = json.loads(args.template.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for model_id, entry in manifest.get("models", {}).items():
        model_dir = args.output_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        configs = {}
        for variant in ("fp32", "qdq"):
            algo_name = f"{model_id}_{variant}"
            config = json.loads(json.dumps(template))
            config["name"] = algo_name
            algo = config["algos"][0]
            algo["name"] = algo_name
            algo_config = algo["config"]
            engine = algo_config["engine"]
            if engine.get("data") == "__TRT_ENGINE_PATH__":
                engine["data"] = entry.get(
                    f"{variant}_engine", f"trt_build/{model_id}/{variant}/model.engine"
                )
            if isinstance(entry.get("engine_config"), dict):
                engine.setdefault("config", {}).update(entry["engine_config"])
            if entry.get("task") == "classify":
                algo_config["preprocess"]["resize_type"] = "center_crop"
            if isinstance(entry.get("preprocess"), dict):
                algo_config["preprocess"].update(entry["preprocess"])
            algo_config["postprocess"] = build_postprocess(entry)
            output = model_dir / f"{algo_name}.json"
            output.write_text(
                json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            configs[variant] = str(output)
        entry["hrt_model_configs"] = configs

    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
