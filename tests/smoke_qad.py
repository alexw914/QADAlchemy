"""Run classification and detection on generated images, then validate ONNX outputs."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_fixture(directory):
    from PIL import Image, ImageDraw

    detect = directory / "detect"
    classify = directory / "classify"
    for split, count in (("train", 8), ("val", 4), ("test", 4)):
        images = detect / "images" / split
        labels = detect / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for index in range(count):
            cls = index % 2
            cls_dir = classify / split / str(cls)
            cls_dir.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (64, 64), (20, 25, 30))
            x = 15 + index % 4
            ImageDraw.Draw(image).rectangle((x, 16, x + 24, 43), fill=("orange", "cyan")[cls])
            image.save(images / f"{index}.png")
            image.save(cls_dir / f"{index}.png")
            (labels / f"{index}.txt").write_text(f"{cls} {(x + 12) / 64} 0.4609375 0.375 0.421875\n")
    data_yaml = detect / "data.yaml"
    data_yaml.write_text(
        f"path: {json.dumps(str(detect))}\ntrain: images/train\nval: images/val\n"
        "test: images/test\nnames: ['0', '1']\n"
    )
    return {"detect": data_yaml, "classify": classify}


def verify_outputs(prefix):
    import onnx

    if prefix.with_suffix(".fp32.onnx").exists():
        raise RuntimeError(f"unexpected FP32 artifact for {prefix.name}")
    model = onnx.load(prefix.with_suffix(".int8.onnx"))
    onnx.checker.check_model(model, full_check=True)
    if not {"QuantizeLinear", "DequantizeLinear"} <= {node.op_type for node in model.graph.node}:
        raise RuntimeError(f"missing Q/DQ operators for {prefix.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0")
    parser.add_argument("--work-dir", required=True, type=Path, help="A new directory for images and outputs")
    parser.add_argument("--task", choices=("detect", "classify"), action="append")
    args = parser.parse_args()
    directory = args.work_dir.resolve()
    directory.mkdir(parents=True)
    datasets = make_fixture(directory)

    def run(script, *options):
        subprocess.run([sys.executable, str(ROOT / script), *map(str, options)], cwd=ROOT, check=True)

    common = ["--device", args.device, "--imgsz", 64, "--epochs", 1, "--workers", 0, "--batch", 4]
    for task in args.task or ("detect", "classify"):
        model = ROOT / "config" / "models" / {"detect": "yolov8n.yaml", "classify": "resnet18.yaml"}[task]
        project = directory / "runs"
        run("train.py", *common, "--data", datasets[task], "--task", task, "--model", model,
            "--project", project, "--name", "fp32", "--no-amp")
        metrics = project / task / "fp32" / "test" / "metrics.json"
        if json.loads(metrics.read_text())["split"] != "test":
            raise RuntimeError(f"missing test-split metrics for {task}")
        fp32 = directory / f"{task}-fp32-renamed.pt"
        shutil.copyfile(project / task / "fp32" / "weights" / "best.pt", fp32)
        options = ["--align-batches", 1] if task == "detect" else []
        run("qad.py", *common, "--data", datasets[task], "--weights", fp32, "--trust-checkpoint",
            "--project", project, "--name", "qad", "--strategy", "full", "--calib-batches", 1, "--distill", *options)
        weights = project / task / "qad" / "weights" / "best.pt"
        moved = directory / f"{task}-relocated.pt"
        weights.rename(moved)
        run("export.py", "--weights", moved)
        verify_outputs(moved)


if __name__ == "__main__":
    main()
