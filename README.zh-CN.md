# QADAlchemy

[English](README.md) | 简体中文

`QADAlchemy`（`qadalchemy`）是基于 Ultralytics 与 NVIDIA ModelOpt 的视觉模型训练、Quantization-Aware Distillation（量化感知蒸馏，QAD）与 ONNX 导出工具集，面向 TensorRT 部署。它将 FP32 训练、QAD 蒸馏微调、QDQ ONNX 导出以及精度/分布验证组织在统一工作流下。

## 支持任务与格式

| 任务 | 预置模型配置 | 量化精度（`--quant-format`） | 敏感层豁免（`--disabled-layers`） | ONNX 导出布局（`--format`） |
| --- | --- | --- | --- | --- |
| 目标检测（`detect`） | `yolov8s.yaml` | `int8`（默认）、`fp8` | 可选通配符模式 | `normal`、`raw`、`nms` |
| 旋转框检测（`obb`） | `yolov8s-obb.yaml` | `int8`（默认）、`fp8` | 可选通配符模式 | `normal`、`raw` |
| 实例分割（`segment`） | `yolov8s-seg.yaml` | `int8`（默认）、`fp8` | 可选通配符模式 | `normal`、`raw` |
| 姿态与关键点（`pose`） | `yolov8s-pose.yaml` | `int8`（默认）、`fp8` | 可选通配符模式（如 `model.22.cv4.*`） | `normal`、`raw` |
| 图像分类（`classify`） | `resnet18.yaml`、`mobilenetv3.yaml` | `int8`（默认）、`fp8` | 可选通配符模式 | 分类输出（支持动态 batch） |

策略说明与多任务实测对比见[量化与蒸馏策略说明](doc/qad-strategy.md)和[多任务量化测试报告](doc/qad-tasks-report.md)。

## 安装与运行

使用 Python 3.12。[requirements.txt](requirements.txt) 为 Linux 验证环境锁定 CUDA 12.8 wheel。

```bash
pip install -e .
```

如果已安装旧发行包，请先卸载再重新安装。Python 导入和 `python -m` 调用改用 `qadalchemy`。已安装的命令仍为 `qad-train`、`qad-finetune` 和 `qad-export`。

典型使用流程（通过安装后的 CLI 命令或 `examples/` 示例脚本调用）：

```bash
# 1. FP32 训练
qad-train --task detect --model config/models/yolov8s.yaml --data /path/to/data.yaml
# 或：python3 examples/train.py --task detect --model config/models/yolov8s.yaml --data /path/to/data.yaml

# 2. Quantization-Aware Distillation（QAD）微调（--quant-format 默认 int8，可选 fp8；支持 --disabled-layers 跳过指定敏感层）
qad-finetune --weights runs/detect/<exp>/weights/best.pt --data /path/to/data.yaml --trust-checkpoint --distill
# 或：python3 examples/qad.py --weights runs/detect/<exp>/weights/best.pt --data /path/to/data.yaml --trust-checkpoint --distill

# 3. 导出 ONNX（自动从权重识别任务、量化格式与逐层配置，默认输出 normal 格式）
qad-export --weights runs/detect/<exp>-qad/weights/best.pt
# 或：python3 examples/export.py --weights runs/detect/<exp>-qad/weights/best.pt
```

单元测试与端到端冒烟测试：

```bash
python3 -m unittest discover -s tests -v
python3 tests/smoke_qad.py --device cpu --work-dir /tmp/qad-smoke
```

## Python 格式化

在仓库根目录运行 Ruff。`pyproject.toml` 中的格式规则使用 88 字符行宽、双引号、空格缩进，并自动检测换行符。CI 通过 `format --check` 校验格式。

```bash
uvx ruff@0.15.0 format qadalchemy examples tools tests
```

## 模块与目录

| 组件 / 目录 | 用途 |
| --- | --- |
| `qadalchemy/` | 核心包（`import qadalchemy`）：`qadalchemy/cli/`（CLI 入口）、`qadalchemy/qad/`（任务、对齐、Trainer）、`qadalchemy/export/`（导出与检查）、`qadalchemy/utils/`（checkpoint、配置与通用工具） |
| `examples/` | 示例脚本（`train.py`、`qad.py`、`export.py`），演示按包调用方式 |
| `qad-train` / `qad-finetune` / `qad-export` | 安装包后提供的命令行入口（对应 `qadalchemy.cli.{train,qad,export}:main`） |
| `config/models/` | 五类任务的模型结构 YAML 配置 |
| `tools/dataset_analysis/` | 数据集分析、子集抽样与标注可视化脚本 |
| `tools/hrt/` | TensorRT 验证配置模板、生成脚本与执行流水线 |
| `tools/verify_results/` | 5 类任务对比、Score 分布、Miss 样例与 ONNX 层敏感度分析脚本 |
| `doc/`、`assets/`、`record/` | 策略与测试报告文档、报告图示资源与本地忽略的验证记录 |

## 量化与部署支持

| 组件 | 版本 | 说明 |
| --- | --- | --- |
| PyTorch / Ultralytics | `torch==2.11.0`、`ultralytics==8.4.223` | 训练、多卡 DDP 与验证基础框架 |
| NVIDIA ModelOpt | `nvidia-modelopt==0.48.0` | 对称 INT8（`--quant-format int8`）与 FP8（`--quant-format fp8`）校准、Quantization-Aware Distillation（QAD）与按层精准豁免（`--disabled-layers`） |
| ONNX | 无强制限制 | 标准 Q/DQ 算子导出与结构校验 |
| TensorRT / [HybridRT](https://github.com/alexw914/HybridRT.git) | ModelOpt 推荐的 TensorRT 版本 | 端到端推理验证通过 `trtexec` 构建 engine 并接入 HybridRT `hrt-validate` |
