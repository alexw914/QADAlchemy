# Packageblock YOLOv8s QAT 全实验对比报告

- **任务与模型**：目标检测，YOLOv8s，输入 `1280×1280`（batch=1）
- **数据集**：`packageblock_all/test`（1,000 张业务测试图，4,234 个 GT 框）
- **部署与测速环境**：RTX 4090，TensorRT 8.6.1.6 + HybridRT；`trtexec` 3 次独立测速均值（`--warmUp=700 --duration=3`）

---

## 1. 实验演进概览

本模型共完成五组关键形态的对比验证：
1. **Original FP32（基线）**：100 轮浮点训练权重 `packageblock_all-yolov8s/weights/best.pt`。
2. **普通 QAT INT8（`20261119` 批次）**：常规 GT QAT 微调，TRT 8.6 导出时 7 个 depthwise Conv 回退 FP32；评测口径为 `score>=0.001 / IoU=0.70`。
3. **旧版 QAT+Distill INT8（`O95C8v`）**：早期仅分类 logits 蒸馏（T=2、全 anchor 平均、全权重 GT、含 `warmup_bias_lr=0.1`）。
4. **新版 QAT+Distill `full`（`percentile 99.99 + fuse=True`）**：三路对齐蒸馏（`kd_cls + kd_dfl + kd_feat`, `task_weight=0`），采用 `percentile 99.99` 激活校准与提前融合 Conv-BN，同时验证关闭量化器的 `QAT-FP32` 与 `INT8 QDQ`。
5. **新版 QAT+Distill `full2`（`max + unfused + bn=frozen`）**：最终推荐配置，采用 `max` 校准、不提前融合（保留 BN 并冻结 running stats）+ 三路对齐蒸馏 + 验证后真实折叠 logit 校准，同时验证 `QAT-FP32` 与 `INT8 QDQ`。

---

## 2. 精度、分布对齐与框一致性对比（1,000 张 test 图）

> 除“普通 QAT（20261119）”采用 `score>=0.001 / IoU=0.70` 口径外，其余全部为同口径 `score>=0.25 / IoU=0.50`。

| 模型 / QAT 形式 | 检出数（≥0.25） | `[0.25,0.5)` / `≥0.5` | `mean` / `median` | Wasserstein（vs 原 FP32） | `mAP50` | `mAP50-95` | 匹配框 `score_mae` | 框坐标误差 | IoU≥0.75 / ≥0.90 匹配率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original FP32（基线）** | **4,410** | **490 / 3,920** | **0.7625 / 0.8206** | `0.00000` | **0.9470** | **0.7058** | – | – | – |
| 普通 QAT INT8（`20261119` 批次）* | – | – | – | – | `0.9420` | `0.6926` | – | `1.17 px` | – |
| 旧版 QAT+Distill INT8（`O95C8v`） | 4,369（−41） | 414 / 3,955 | 0.7730 / 0.8296 | `0.01071` | `0.9467` | `0.7026` | – | – | – |
| 新版 `full`（`percentile + fuse`）QAT-FP32 | 4,521（+111） | 501 / 4,020 | 0.7981 / 0.8709 | `0.03574` | `0.9438` | `0.6805` | `0.0512` | `1.57 px` | `99.50%` / `95.49%` |
| 新版 `full`（`percentile + fuse`）INT8 | 4,414（+4） | 517 / 3,897 | 0.7587 / 0.8256 | `0.00657` | `0.9467` | `0.6940` | `0.0226` | `1.23 px` | `98.44%` / `95.06%` |
| 新版 `full2`（`max + unfused + bn=frozen`）QAT-FP32 | 4,391（−19） | 489 / 3,902 | 0.7584 / 0.8145 | `0.00470` | `0.9471` | `0.7070` | – | – | – |
| **新版 `full2`（`max + unfused + bn=frozen`）INT8** | **4,416（+6）** | **502 / 3,914** | **0.7603 / 0.8177** | **`0.00262`** | **`0.9464`** | **`0.7039`** | **`0.0150`** | **`0.78 px`** | **`98.82%` / `97.12%`** |

\* 普通 QAT（`20261119`）同批次内训练 FP32 基线为 `mAP50=0.9465 / mAP50-95=0.6940`（`score>=0.001, IoU=0.70`），INT8 相对 QAT-FP32 的 `mAP50-95` 为 `0.6926 vs 0.6935`，低阈值下 FP 增加 831 个。

---

## 3. `trtexec` 推理速度对比（1280×1280，batch=1，RTX 4090）

| 模型 / QAT 形式 | GPU Compute (ms) | Mean Latency (ms) | Throughput (QPS) | 相对 Original FP32 加速比（GPU / QPS） |
|---|---:|---:|---:|---:|
| **Original FP32（基线）** | `1.884` | `2.656` | `529.8` | `1.00×` / `1.00×` |
| QAT-FP32（关闭 QDQ，对照） | `1.848` | `2.620` | `539.9` | `1.02×` / `1.02×` |
| 普通 QAT INT8（7 个 depthwise FP32 fallback） | `0.927` | `1.703` | `1071.3` | `2.03×` / `2.02×` |
| 新版 `full`（`percentile + fuse`）INT8 | `0.944` | `1.716` | `1055.0` | `1.99×` / `1.99×` |
| 旧版 `O95C8v`（`max + unfused`）INT8 | `0.868` | `1.640` | `1148.2` | `2.16×` / `2.16×` |
| **新版 `full2`（`max + unfused + bn=frozen`）INT8** | **`0.867`** | **`1.639`** | **`1148.8`** | **`2.17×` / `2.17×`** |

---

## 4. 核心分析与结论

1. **`full2`（`max + unfused + bn=frozen`）在精度、对齐、速度三维度全面胜出**：
   - **精度**：`mAP50-95 = 0.7039`（仅比原 FP32 `0.7058` 低 `0.0019`），`mAP50 = 0.9464`（仅差 `0.0006`）。
   - **分布与框对齐**：Wasserstein 距离 **`0.00262`**（比旧版 `O95C8v` 缩小 **4.1×**，比 `full` 缩小 **2.5×**）；`[0.25, 0.5)` 与 `≥0.5` 框数（`502 / 3,914`）与原 FP32（`490 / 3,920`）高度吻合；IoU≥0.90 匹配率 **`97.12%`**，框坐标误差仅 **`0.78 px`**，匹配框 `score_mae` 仅 **`0.0150`**。
   - **速度**：GPU Compute **`0.867 ms`**、吞吐 **`1148.8 QPS`**（**2.17×** 加速），比 `fuse=True` 的 `full`（`0.944 ms / 1055.0 QPS`）还快 **8.9%**，说明 TensorRT 8.6 对未融合 QAT 导出的 QDQ 图能匹配到更优 INT8 kernel。
2. **旧版 `O95C8v` 偏自信原因**：`warmup_bias_lr=0.1` 首轮打散预训练权重，叠加全权重 GT loss 在噪声业务标注上二次拟合，把 `[0.25, 0.5)` 灰区框压少 76 个（`490 → 414`），`W = 0.01071`。
3. **`full`（`percentile 99.99 + fuse=True`）掉点、发散及 `QAT-FP32` 畸变原因**：
   - PTQ 2×2 基线实测证实 `percentile 99.99` 在 0 步训练时即让 YOLOv8s 的 `score_mae` 恶化近 2×（`0.0216 → 0.0388`）、`W` 恶化 4×（`0.0074 → 0.0312`）；
   - `fuse=True` 移除 BN 后，第 3–10 轮出现深层误差指数放大（`layer 0: 0.0001 → layer 18: 2.76`）；
   - 权重为补偿 `percentile` 强截断而整体抬升，关闭量化器导出 `QAT-FP32` 后截断消失，导致中位数飙升到 `0.8709`、`mAP50-95` 掉到 `0.6805`。

---

## 5. Score 分布图与分析

蓝色为原始 FP32，绿色为蒸馏 FP32，橙色为蒸馏 INT8。每个区间按统一分箱统计纳入的检测框，Wasserstein 距离以该区间的原始 FP32 为基准。

### Score ≥ 0.25

![Packageblock YOLOv8s full2 score 0.25–1.00](../runs/dataset_analysis/packageblock-yolov8s-fp32-vs-qat-distill-test-full2/score_analysis/score_curves.svg)

| 模型 | 纳入检测框数 | Score 均值 | Score 中位数 | Wasserstein 距离 |
|---|---:|---:|---:|---:|
| 原始 FP32 | 4,410 | 0.762534 | 0.820600 | 0.000000 |
| 蒸馏 FP32 | 4,391 | 0.758372 | 0.814500 | 0.004698 |
| 蒸馏 INT8 | 4,416 | 0.760296 | 0.817700 | 0.002619 |

这个区间内，蒸馏 INT8 的分布距离为 0.002619，蒸馏 FP32为 0.004698。蒸馏 INT8 纳入的检测框数相对原始 FP32 变化 +0.14%。

[分箱数据](../runs/dataset_analysis/packageblock-yolov8s-fp32-vs-qat-distill-test-full2/score_analysis/score_bins.csv) · [统计汇总](../runs/dataset_analysis/packageblock-yolov8s-fp32-vs-qat-distill-test-full2/score_analysis/score_summary.csv)

### Score ≥ 0.01

![Packageblock YOLOv8s full2 score 0.01–1.00](../runs/dataset_analysis/packageblock-yolov8s-fp32-vs-qat-distill-test-full2/score_analysis_ge_0.01/score_curves.svg)

| 模型 | 纳入检测框数 | Score 均值 | Score 中位数 | Wasserstein 距离 |
|---|---:|---:|---:|---:|
| 原始 FP32 | 6,294 | 0.551910 | 0.713500 | 0.000000 |
| 蒸馏 FP32 | 6,415 | 0.537817 | 0.694300 | 0.014096 |
| 蒸馏 INT8 | 6,529 | 0.533251 | 0.691900 | 0.018716 |

这个区间内，蒸馏 INT8 的分布距离为 0.018716，蒸馏 FP32为 0.014096。蒸馏 INT8 纳入的检测框数相对原始 FP32 变化 +3.73%。

[分箱数据](../runs/dataset_analysis/packageblock-yolov8s-fp32-vs-qat-distill-test-full2/score_analysis_ge_0.01/score_bins.csv) · [统计汇总](../runs/dataset_analysis/packageblock-yolov8s-fp32-vs-qat-distill-test-full2/score_analysis_ge_0.01/score_summary.csv)

## 6. 推荐复现命令与产物索引

```bash
cd /root/WorkSpace/WorkProjects/ultralytics/workspace
../.venv/bin/python qat_detect.py --distill \
  --weights /root/WorkSpace/WorkProjects/ultralytics/workspace/runs/packageblock_all-yolov8s/weights/best.pt \
  --data /root/WorkSpace/DataSet/qat_datasets/packageblock/packageblock_all/data.yaml \
  --device 0,1 --batch 64 --workers 4
```

- 推荐方案 `full2` 产物：[分布汇总](../runs/dataset_analysis/packageblock-yolov8s-fp32-vs-qat-distill-test-full2/score_analysis/score_summary.csv)、[Original FP32 指标](../runs/dataset_analysis/packageblock-yolov8s-fp32-vs-qat-distill-test-full2/fp32_iou_0.50.json)、[INT8 指标](../runs/dataset_analysis/packageblock-yolov8s-fp32-vs-qat-distill-test-full2/int8_iou_0.50.json)、[日志](../runs/dataset_analysis/packageblock-yolov8s-fp32-vs-qat-distill-test-full2/logs/)、[best.int8.onnx](../runs/packageblock_all-yolov8s-qat-distill-full2/weights/best.int8.onnx)
- 对照实验产物：[`full`（percentile+fuse）](../runs/dataset_analysis/packageblock-yolov8s-fp32-vs-qat-distill-test/)、[`O95C8v`（旧版 distill）](../runs/dataset_analysis/packageblock_qat_distill_O95C8v/)、[`20261119`（普通 QAT）](../runs/dataset_analysis/packageblock_qat_test_20261119/)
