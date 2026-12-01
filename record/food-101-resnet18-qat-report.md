# Food-101 ResNet18 QAT 全实验对比报告

- **任务与模型**：图像分类，ResNet18（TorchVision 骨干 + Ultralytics `Classify` head），101 类，输入 `448×448`（batch=1）
- **数据集**：Food-101 官方 test 集（25,250 张测试图）
- **部署与测速环境**：RTX 4090，TensorRT 8.6.1.6 + HybridRT；`trtexec` 3 次独立测速均值（`--warmUp=700 --duration=3`），同时记录 HRT 全量推理耗时

---

## 1. 实验演进概览

本模型在官方 25,250 张测试图上共完成四组形态的同口径对比：
1. **Original FP32（基线）**：原始浮点训练权重 `food-101-resnet18-cls/weights/best.pt`。
2. **普通 QAT INT8（`qat_cls.py`）**：基于 GT cross-entropy 的常规 INT8 QAT 微调（`warmup_bias_lr=0.0`，无蒸馏）。
3. **QAT+Distill FP32（关闭量化对照）**：与蒸馏 INT8 同源的 `best.pt`，关闭全部量化器导出 FP32，用于分离权重变化与量化误差。
4. **QAT+Distill INT8（`qat_cls.py --distill`）**：推荐配置，采用 `kd_cls`（T=1 Softmax KL）+ `kd_feat`（`Classify.linear` 前池化特征相对 MSE）、`task_weight=0.0`、`bn=frozen`、关闭强增强。

---

## 2. 精度、逐图一致率与 Score 分布对比（25,250 张 test 图）

| 模型 / QAT 形式 | GT Top-1 准确率 | 答对张数 / 25,250 | 逐图 Top-1 一致率（翻转数） | 逐图 `score_mae` | `score_p95` | 灰区 `[0.3,0.9)` `mae` / `bias` | 全局 `mean` / `median` | Wasserstein（vs 原 FP32） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original FP32（基线）** | **83.30%** | 21,032 | `100%`（0） | `0` | `0` | – | **0.8552 / 0.9856** | `0.00000` |
| QAT+Distill FP32（关闭量化） | 83.47%（+0.17%） | 21,076 | 97.62%（602） | `0.0171` | – | – | 0.8575 / 0.9865 | `0.00234` |
| 普通 QAT INT8（无蒸馏） | 81.54%（**−1.76%**） | 20,589 | 89.50%（翻转 **2,652**） | `0.0683` | `0.3174` | `0.1613` / `+0.0286` | 0.8602 / 0.9876 | `0.00501` |
| **QAT+Distill INT8** | **83.28%（仅−0.02%）** | **21,029** | **97.68%（仅翻转 587）** | **`0.0157`** | **`0.0753`** | **`0.0422` / `+0.0014`** | **0.8556 / 0.9854** | **`0.00076`** |

补充细节（`QAT+Distill INT8` vs `Original FP32`）：
- 逐图 score 误差分位：`P50 = 0.0020` / `P95 = 0.0753` / `P99 = 0.1281`；
- 587 张类别翻转中，195 张对→错、192 张错→对、200 张两次均错；其中 **485 张发生在原始 FP32 `score < 0.5`** 的低置信度难例，**原始 `score ≥ 0.8` 的 18,573 张图中 0 翻转**；
- `score ≥ 0.90` 放行总量完全一致（`16,729` vs `16,729`），跨阈值翻转 510 张（两个方向各 255 张）。

---

## 3. 推理速度对比（448×448，batch=1，RTX 4090）

| 模型 / QAT 形式 | `trtexec` GPU Compute (ms) | `trtexec` Mean Latency (ms) | `trtexec` Throughput (QPS) | `trtexec` 加速比（GPU / QPS） | HRT 全量 25,250 图耗时（加速比） |
|---|---:|---:|---:|---:|---:|
| **Original FP32（基线）** | `0.602` | `0.702` | `1,653.2` | `1.00×` / `1.00×` | `11.135 s`（`1.00×`） |
| 普通 QAT INT8（无蒸馏） | **`0.207`** | **`0.308`** | **`4,644.1`** | **`2.91×`** / **`2.81×`** | `5.316 s`（`2.09×`） |
| **QAT+Distill INT8** | **`0.220`** | **`0.321`** | **`4,393.8`** | **`2.74×`** / **`2.66×`** | `5.390 s`（`2.07×`） |

---

## 4. 核心分析与结论

1. **速度**：普通 QAT INT8 与 QAT+Distill INT8 均实现 **2.7×~2.9× `trtexec` 加速**（HRT 端到端 **~2.08×** 加速），两者仅差 `0.013 ms`（HRT 全量差 74 ms），属同一网络结构下 TensorRT 8.6 builder 的 tactic 波动，速度基本一致。
2. **精度与逐图对齐**：在几乎同速的前提下，QAT+Distill INT8 全面碾压普通 QAT：
   - 准确率高 **`+1.74%`**（多答对 440 张，仅比原 FP32 少 3 张）；
   - 逐图 Top-1 翻转减少 **4.5×**（`587` vs `2,652`），一致率高达 **`97.68%`**；
   - 逐图 `score_mae` 缩小 **4.3×**（`0.0157` vs `0.0683`），Wasserstein 距离缩小 **6.6×**（`0.00076` vs `0.00501`）。
3. **为什么普通 QAT“直方图看着像”但实际差距大**：
   - Food-101 超过一半样本位于 `0.98–1.0` 饱和区（中位数 `0.9856`），掩盖了灰区样本的剧烈抖动；
   - 普通 QAT 用 one-hot 硬 GT 交叉熵微调，在无强增强下把 `[0.3, 0.9)` 灰区推向更自信（`bias = +0.0286, mae = 0.1613`）并改变决策边界；而 `--distill` 对齐 FP32 teacher 的 101 维软概率与池化特征（`task_weight=0, bn=frozen`），稳住了逐图排序与不确定度。

---

## 5. Score 分布图与分析

蓝色为原始 FP32，绿色为普通 QAT INT8，橙色为蒸馏 INT8。每个区间按统一分箱统计纳入的图片，Wasserstein 距离以该区间的原始 FP32 为基准。

### Score ≥ 0.25

![Food-101 ResNet18 Top-1 score 0.25–1.00](../runs/dataset_analysis/food-101-resnet18-fp32-vs-qat-distill-test-vs-qat/score_ge_0.25/score_curves.svg)

| 模型 | 纳入图片数 | Score 均值 | Score 中位数 | Wasserstein 距离 |
|---|---:|---:|---:|---:|
| 原始 FP32 | 24,724 | 0.869274 | 0.987400 | 0.000000 |
| 普通 QAT INT8 | 24,815 | 0.871763 | 0.988700 | 0.002489 |
| 蒸馏 INT8 | 24,732 | 0.869498 | 0.987100 | 0.000629 |

这个区间内，蒸馏 INT8 的分布距离为 0.000629，普通 QAT INT8为 0.002489。蒸馏 INT8 纳入的图片数相对原始 FP32 变化 +0.03%。

[分箱数据](../runs/dataset_analysis/food-101-resnet18-fp32-vs-qat-distill-test-vs-qat/score_ge_0.25/score_bins.csv) · [统计汇总](../runs/dataset_analysis/food-101-resnet18-fp32-vs-qat-distill-test-vs-qat/score_ge_0.25/score_summary.csv)

### Score ≥ 0.01

![Food-101 ResNet18 Top-1 score 0.01–1.00](../runs/dataset_analysis/food-101-resnet18-fp32-vs-qat-distill-test-vs-qat/score_ge_0.01/score_curves.svg)

| 模型 | 纳入图片数 | Score 均值 | Score 中位数 | Wasserstein 距离 |
|---|---:|---:|---:|---:|
| 原始 FP32 | 25,250 | 0.855167 | 0.985600 | 0.000000 |
| 普通 QAT INT8 | 25,250 | 0.860178 | 0.987600 | 0.005011 |
| 蒸馏 INT8 | 25,250 | 0.855627 | 0.985400 | 0.000759 |

这个区间内，蒸馏 INT8 的分布距离为 0.000759，普通 QAT INT8为 0.005011。蒸馏 INT8 纳入的图片数相对原始 FP32 变化 +0.00%。

[分箱数据](../runs/dataset_analysis/food-101-resnet18-fp32-vs-qat-distill-test-vs-qat/score_ge_0.01/score_bins.csv) · [统计汇总](../runs/dataset_analysis/food-101-resnet18-fp32-vs-qat-distill-test-vs-qat/score_ge_0.01/score_summary.csv)

## 6. 推荐复现命令与产物索引

```bash
cd /root/WorkSpace/WorkProjects/ultralytics/workspace
../.venv/bin/python qat_cls.py --distill \
  --weights runs/food-101-resnet18-cls/weights/best.pt \
  --data dataset/food-101/ \
  --device 0,1 --batch 64 --workers 4
```

- 三模型对比产物（Original FP32 / 普通 QAT / 蒸馏 QAT）：[指标目录](../runs/dataset_analysis/food-101-resnet18-fp32-vs-qat-distill-test-vs-qat/)、[分布汇总](../runs/dataset_analysis/food-101-resnet18-fp32-vs-qat-distill-test-vs-qat/score_summary.csv)、[测速日志](../runs/dataset_analysis/food-101-resnet18-fp32-vs-qat-distill-test-vs-qat/logs/)
- 蒸馏 FP32 vs INT8 对照产物：[指标目录](../runs/dataset_analysis/food-101-resnet18-fp32-vs-qat-distill-test/)、[Wasserstein 汇总](../runs/dataset_analysis/food-101-resnet18-fp32-vs-qat-distill-test/wasserstein.json)
