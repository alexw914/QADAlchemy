# QADAlchemy

English | [简体中文](README.zh-CN.md)

`QADAlchemy` (`qadalchemy`) is a training, Quantization-Aware Distillation (QAD), and ONNX export toolkit built on Ultralytics and NVIDIA ModelOpt for TensorRT deployment. It unifies FP32 training, QAD fine-tuning, QDQ ONNX export, and validation/analysis tools in one workflow.

## Supported Tasks and Formats

| Task | Model configs | Quant formats (`--quant-format`) | Layer exclusion (`--disabled-layers`) | ONNX layouts (`--format`) |
| --- | --- | --- | --- | --- |
| Object detection (`detect`) | `yolov8s.yaml` | `int8` (default), `fp8` | Optional wildcard patterns | `normal`, `raw`, `nms` |
| Oriented detection (`obb`) | `yolov8s-obb.yaml` | `int8` (default), `fp8` | Optional wildcard patterns | `normal`, `raw` |
| Instance segmentation (`segment`) | `yolov8s-seg.yaml` | `int8` (default), `fp8` | Optional wildcard patterns | `normal`, `raw` |
| Pose and keypoints (`pose`) | `yolov8s-pose.yaml` | `int8` (default), `fp8` | Optional wildcard patterns (e.g. `model.22.cv4.*`) | `normal`, `raw` |
| Image classification (`classify`) | `resnet18.yaml`, `mobilenetv3.yaml` | `int8` (default), `fp8` | Optional wildcard patterns | Classification output (dynamic batch supported) |

Strategy details and 5-task benchmark results are available in [qad-strategy.md](doc/qad-strategy.md) and [qad-tasks-report.md](doc/qad-tasks-report.md) *(in Chinese)*.

## Install and Run

Use Python 3.12. The [requirements.txt](requirements.txt) file pins CUDA 12.8 wheels for the Linux validation environment.

```bash
pip install -e .
```

If you have an older installation, uninstall the previous distribution before reinstalling. Update Python imports and `python -m` invocations to use `qadalchemy`. The `qad-train`, `qad-finetune`, and `qad-export` command names stay the same.

Typical workflow (via installed CLI entrypoints or `examples/` scripts):

```bash
# 1. FP32 training
qad-train --task detect --model config/models/yolov8s.yaml --data /path/to/data.yaml
# or: python3 examples/train.py --task detect --model config/models/yolov8s.yaml --data /path/to/data.yaml

# 2. Quantization-Aware Distillation (QAD) (--quant-format defaults to int8; supports fp8 and --disabled-layers)
qad-finetune --weights runs/detect/<exp>/weights/best.pt --data /path/to/data.yaml --trust-checkpoint --distill
# or: python3 examples/qad.py --weights runs/detect/<exp>/weights/best.pt --data /path/to/data.yaml --trust-checkpoint --distill

# 3. Export ONNX (auto-detects task, quant format, and layer config from checkpoint)
qad-export --weights runs/detect/<exp>-qad/weights/best.pt
# or: python3 examples/export.py --weights runs/detect/<exp>-qad/weights/best.pt
```

Unit tests and end-to-end smoke check:

```bash
python3 -m unittest discover -s tests -v
python3 tests/smoke_qad.py --device cpu --work-dir /tmp/qad-smoke
```

## Python Formatting

Run Ruff from the repository root. The formatter settings in `pyproject.toml` specify an 88-character line width, double quotes, spaces for indentation, and automatic line-ending detection. CI verifies formatting with `format --check`.

```bash
uvx ruff@0.15.0 format qadalchemy examples tools tests
```

## Modules and Tools

| Component / Path | Purpose |
| --- | --- |
| `qadalchemy/` | Core package (`import qadalchemy`): `qadalchemy/cli/` (CLI entrypoints), `qadalchemy/qad/` (tasks, alignment, trainers), `qadalchemy/export/` (ONNX export & checks), `qadalchemy/utils/` (checkpoints, config & helpers) |
| `examples/` | Runnable example scripts (`train.py`, `qad.py`, `export.py`) demonstrating package usage |
| `qad-train` / `qad-finetune` / `qad-export` | Console scripts installed by `pip install .` (mapping to `qadalchemy.cli.{train,qad,export}:main`) |
| `config/models/` | Model architecture YAML configs across all five tasks |
| `tools/dataset_analysis/` | Dataset statistics, subset selection, and label visualization |
| `tools/hrt/` | TensorRT engine validation config template, generator, and runner |
| `tools/verify_results/` | 5-task result comparison, score distribution, miss-case analysis, and ONNX layer sensitivity tools |
| `doc/`, `assets/`, `record/` | Strategy & evaluation docs, report figures, and git-ignored local validation records |

## Quantization and Deployment Support

| Component | Version | Notes |
| --- | --- | --- |
| PyTorch / Ultralytics | `torch==2.11.0`, `ultralytics==8.4.223` | Training, DDP, and validation runtime |
| NVIDIA ModelOpt | `nvidia-modelopt==0.48.0` | Symmetric INT8 (`--quant-format int8`) and FP8 (`--quant-format fp8`) calibration, Quantization-Aware Distillation (QAD), and selective layer exclusion (`--disabled-layers`) |
| ONNX | Not pinned | Standard Q/DQ graph export and structural verification |
| TensorRT / [HybridRT](https://github.com/alexw914/HybridRT.git) | TensorRT recommended by ModelOpt | End-to-end TensorRT validation uses `trtexec` and HybridRT `hrt-validate` |
