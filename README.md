# qad-toolkit

基于 Ultralytics 的视觉模型训练、ModelOpt INT8 量化蒸馏（QAD）与模型导出工具集，支持图像分类（`classify`）与目标检测（`detect`）。

## 目录结构

| 路径 | 用途 |
| --- | --- |
| `train.py` | 统一训练入口（训练结束后若存在 `test` 分割，自动执行测试集评估并写入 `test/metrics.json`） |
| `qad.py` | ModelOpt INT8 量化与 FP32 教师对齐蒸馏入口 |
| `export.py` | 统一导出入口（自动识别任务与 FP32 / INT8 QAD 权重，导出 ONNX） |
| `core/` | 内部核心包（`core/utils`、`core/qad`、`core/export`） |
| `scripts/` | 基于 JSON 配置的一键启动脚本（`train.sh`、`qad.sh`、`export.sh`，支持 `DRY_RUN=1` 预览命令） |
| `config/models/` | 模型结构 YAML |
| `dataset/` | 数据集入口，支持指向外部数据目录的软链接 |
| `runs/classify/`、`runs/detect/` | 默认训练与量化输出目录 |
| `tools/`、`record/` | 数据集分析/可视化工具与实验记录 |

## 安装

使用 Python 3.12。在 macOS 上，uv 从 PyPI 安装本机 PyTorch wheel。在 Linux x86-64 上，uv 为 PyTorch 和 TorchVision 选择官方 CUDA 12.8 索引。

```bash
uv sync --python 3.12
uv run qad-train --help
uv run qad-finetune --help
uv run qad-export --help
```

`requirements.txt` 是 gpu4090 的 CUDA 12.8 安装清单。调整 Linux 依赖版本时同步更新两个文件。

## 使用示例

从仓库根目录运行以下命令。

```bash
# 图像分类训练
.venv/bin/python train.py --task classify \
  --data dataset/food-101 --model config/models/resnet18.yaml

# 目标检测训练
.venv/bin/python train.py --task detect \
  --data dataset/voc0712/data.yaml --model config/models/yolov8s.yaml

# 使用配置脚本预览或启动（train / qad / export）
DRY_RUN=1 bash scripts/train.sh detect
DRY_RUN=1 bash scripts/qad.sh detect --trust-checkpoint
DRY_RUN=1 bash scripts/export.sh detect --trust-checkpoint
```

- **数据约定**：分类要求 `train/` 和 `val/` 使用相同的类别子目录（可选 `test/`）；检测使用 Ultralytics 数据集 YAML（若配置且存在 `test` 路径，训练结束后自动做测试集验证）。
- **实验目录**：默认实验名为 `<数据集>-<模型>`，可用 `--project` 和 `--name` 覆盖。多卡通过 `--device 0,1` 调度，总 batch 需能被卡数整除。
- 三个入口支持 `--config scripts/config/<task>.json`。显式 CLI 参数优先，其次为阶段配置、公共配置、QAD 模式默认值和基础默认值。QAD 在运行目录写入 `qad_config.json`，可用 `qad.py --config <文件> --trust-checkpoint` 回放可信的 FP32 训练权重。多卡 auto 搜索使用第一张卡和每卡 batch，生成的量化配置由各 rank 复用。
- 原生 Ultralytics FP32 权重包含序列化模型。对来源可信的文件，在 QAD 或导出命令传入 `--trust-checkpoint`。新 QAD checkpoint 默认使用安全加载，并记录任务、输入尺寸、量化策略、依赖版本和 logit affine 折叠状态。极早期缺少模型结构的检测权重仍需原运行的 `args.yaml` 和 FP32 权重。
- QAD 和导出都从 `--weights` 自动识别任务，也可通过 `--task` 显式覆盖。旧权重缺少任务信息时，可使用原训练目录或其 `args.yaml`。启动脚本的 `detect` 和 `classify` 只用于选择配置文件。
- 导出支持 ONNX。FP32 checkpoint 默认生成 FP32 ONNX，QAD checkpoint 默认只生成 INT8 QDQ ONNX。传入 `--fp32-output <路径>` 可额外导出关闭量化器的 QAT 模型，用于调试。以 QAT 前的模型为基线时，直接导出原 FP32 checkpoint。
- 检测可选 `raw`、`normal` 或 `nms`。可通过 `--opset`、`--batch` 和 `--dynamic` 配置导出。检测的 `raw` 和 `normal` 支持动态 batch 和空间尺寸，空间尺寸须能被模型 stride 整除。分类支持动态 batch。NMS 使用静态尺寸与 batch 1，可设置 `--max-det`、`--conf` 和 `--iou`。

## 验证

```bash
python3 -m unittest discover -s tests -v
.venv/bin/python tests/smoke_qad.py --device 0 --work-dir /tmp/qad-smoke
```

冒烟脚本用小型生成数据分别运行分类和检测的 FP32 训练、QAD 蒸馏及 ONNX 导出，并校验导出的 Q/DQ 结构。macOS 本机使用 `--device cpu`。每次指定新的输出目录。
