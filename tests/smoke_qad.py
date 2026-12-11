"""Run supported tasks on generated images, validating QAT/QAD checkpoints and ONNX outputs."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qadalchemy.utils.checkpoint import read_checkpoint

TASKS = ("detect", "classify", "obb", "segment", "pose")
MODELS = {
    "detect": "yolov8s.yaml",
    "classify": "resnet18.yaml",
    "obb": "yolov8s-obb.yaml",
    "segment": "yolov8s-seg.yaml",
    "pose": "yolov8s-pose.yaml",
}


def make_fixture(directory):
    from PIL import Image, ImageDraw

    classify = directory / "classify"
    yolo_tasks = {
        task: directory / task for task in ("detect", "obb", "segment", "pose")
    }
    for split, count in (("train", 8), ("val", 4), ("test", 4)):
        for root in yolo_tasks.values():
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)
        for index in range(count):
            cls = index % 2
            cls_dir = classify / split / str(cls)
            cls_dir.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (64, 64), (20, 25, 30))
            x = 15 + index % 4
            x1, y1, x2, y2 = x, 16, x + 24, 43
            ImageDraw.Draw(image).rectangle(
                (x1, y1, x2, y2), fill=("orange", "cyan")[cls]
            )
            image.save(cls_dir / f"{index}.png")
            for root in yolo_tasks.values():
                image.save(root / "images" / split / f"{index}.png")

            cx, cy = (x1 + x2) / 128, (y1 + y2) / 128
            bw, bh = (x2 - x1) / 64, (y2 - y1) / 64
            (yolo_tasks["detect"] / "labels" / split / f"{index}.txt").write_text(
                f"{cls} {cx} {cy} {bw} {bh}\n"
            )
            corners = f"{x1 / 64} {y1 / 64} {x2 / 64} {y1 / 64} {x2 / 64} {y2 / 64} {x1 / 64} {y2 / 64}"
            (yolo_tasks["obb"] / "labels" / split / f"{index}.txt").write_text(
                f"{cls} {corners}\n"
            )
            (yolo_tasks["segment"] / "labels" / split / f"{index}.txt").write_text(
                f"{cls} {corners}\n"
            )
            kpts = " ".join(
                f"{(x1 + (k % 7) * 3) / 64} {(y1 + (k // 7) * 8) / 64} 2"
                for k in range(21)
            )
            (yolo_tasks["pose"] / "labels" / split / f"{index}.txt").write_text(
                f"0 {cx} {cy} {bw} {bh} {kpts}\n"
            )

    datasets = {"classify": classify}
    for task, root in yolo_tasks.items():
        extra = (
            "kpt_shape: [21, 3]\nnames: ['hand']\n"
            if task == "pose"
            else "names: ['0', '1']\n"
        )
        data_yaml = root / "data.yaml"
        data_yaml.write_text(
            f"path: {json.dumps(str(root))}\ntrain: images/train\nval: images/val\n"
            f"test: images/test\n{extra}"
        )
        datasets[task] = data_yaml
    return datasets


def verify_outputs(prefix, layout="normal", quant_format="int8"):
    import onnx

    suffix = "" if layout == "normal" else f".{layout}"
    if prefix.with_suffix(f".fp32{suffix}.onnx").exists():
        raise RuntimeError(f"unexpected FP32 artifact for {prefix.name}")
    model = onnx.load(prefix.with_suffix(f".{quant_format}{suffix}.onnx"))
    onnx.checker.check_model(model, full_check=True)
    expected_ops = {
        "int8": {"QuantizeLinear", "DequantizeLinear"},
        "fp8": {"TRT_FP8QuantizeLinear", "TRT_FP8DequantizeLinear"},
    }[quant_format]
    if not expected_ops <= {node.op_type for node in model.graph.node}:
        raise RuntimeError(
            f"missing {quant_format} Q/DQ operators for {prefix.name} ({layout})"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--work-dir",
        required=True,
        type=Path,
        help="A new directory for images and outputs",
    )
    parser.add_argument("--task", choices=TASKS, action="append")
    parser.add_argument("--disabled-layers", nargs="+", default=[])
    parser.add_argument("--quant-format", choices=("int8", "fp8"), default="int8")
    args = parser.parse_args()
    directory = args.work_dir.resolve()
    directory.mkdir(parents=True)
    datasets = make_fixture(directory)

    def run(script, *options):
        subprocess.run(
            [sys.executable, str(ROOT / script), *map(str, options)],
            cwd=ROOT,
            check=True,
        )

    common = [
        "--device",
        args.device,
        "--imgsz",
        64,
        "--epochs",
        1,
        "--workers",
        0,
        "--batch",
        4,
    ]
    for task in args.task or TASKS:
        model = ROOT / "config" / "models" / MODELS[task]
        project = directory / "runs"
        run(
            "examples/train.py",
            *common,
            "--data",
            datasets[task],
            "--task",
            task,
            "--model",
            model,
            "--project",
            project,
            "--name",
            "fp32",
            "--no-amp",
        )
        metrics = project / task / "fp32" / "test" / "metrics.json"
        if json.loads(metrics.read_text())["split"] != "test":
            raise RuntimeError(f"missing test-split metrics for {task}")
        fp32 = directory / f"{task}-fp32-renamed.pt"
        shutil.copyfile(project / task / "fp32" / "weights" / "best.pt", fp32)
        qad_opts = [
            "--quant-format",
            args.quant_format,
            "--calib-batches",
            1,
            "--distill",
        ]
        if args.disabled_layers:
            qad_opts.extend(["--disabled-layers", *args.disabled_layers])
        if task != "classify":
            qad_opts.extend(["--align-batches", 1])
        run(
            "examples/qad.py",
            *common,
            "--data",
            datasets[task],
            "--weights",
            fp32,
            "--trust-checkpoint",
            "--project",
            project,
            "--name",
            "qad",
            *qad_opts,
        )
        weights = project / task / "qad" / "weights" / "best.pt"
        moved = directory / f"{task}-relocated.pt"
        weights.rename(moved)
        ckpt = read_checkpoint(moved)
        if (
            not ckpt.is_quantized
            or ckpt.task != task
            or ckpt.quant_format != args.quant_format
        ):
            raise RuntimeError(
                f"invalid QAD checkpoint metadata for {task}: task={ckpt.task!r}, format={ckpt.quant_format!r}"
            )
        run("examples/export.py", "--weights", moved)
        verify_outputs(moved, layout="normal", quant_format=args.quant_format)
        if task != "classify":
            run("examples/export.py", "--weights", moved, "--format", "raw")
            verify_outputs(moved, layout="raw", quant_format=args.quant_format)
            run(
                "examples/export.py",
                "--weights",
                fp32,
                "--trust-checkpoint",
                "--imgsz",
                64,
            )


if __name__ == "__main__":
    main()
