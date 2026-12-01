# cv-qad-toolkit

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

## 使用示例

从仓库根目录使用 `.venv` 运行（或在 `cv-qad-toolkit/` 目录下通过 `scripts/` 启动）：

```bash
# 图像分类训练
.venv/bin/python cv-qad-toolkit/train.py --task classify \
  --data cv-qad-toolkit/dataset/food-101 --model cv-qad-toolkit/config/models/resnet18.yaml

# 目标检测训练
.venv/bin/python cv-qad-toolkit/train.py --task detect \
  --data cv-qad-toolkit/dataset/voc0712/data.yaml --model cv-qad-toolkit/config/models/yolov8s.yaml

# 使用配置脚本预览或启动（train / qad / export）
DRY_RUN=1 bash cv-qad-toolkit/scripts/train.sh detect
DRY_RUN=1 bash cv-qad-toolkit/scripts/qad.sh detect
DRY_RUN=1 bash cv-qad-toolkit/scripts/export.sh detect
```

- **数据约定**：分类要求 `train/` 和 `val/` 使用相同的类别子目录（可选 `test/`）；检测使用 Ultralytics 数据集 YAML（若配置且存在 `test` 路径，训练结束后自动做测试集验证）。
- **实验目录**：默认实验名为 `<数据集>-<模型>`，可用 `--project` 和 `--name` 覆盖。多卡通过 `--device 0,1` 调度，总 batch 需能被卡数整除。
- **扩展性**：后续接入 OBB 等新任务或 TFLite 等新导出后端时，只需在 `core/utils/default.py`、`core/qad/` 与 `core/export/` 中注册对应实现即可复用公共校验与入口。
