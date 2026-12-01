# VOC0712 YOLOv8s 原始 FP32、普通 QAT 与蒸馏 QAT 对比

RTX 4090、TensorRT 8.6，输入 1280×1280，batch 1。三组共用 VOC0712 测试集的 4,952 张图片和 20 类映射，使用相同 HRT letterbox、置信度下限 0.001 和 NMS IoU 0.45。

| 指标 | 原始 FP32 | 普通 QAT INT8 | QAT+Distill INT8 |
|---|---:|---:|---:|
| Precision（score ≥ 0.25，IoU ≥ 0.50） | 69.332% | 69.879% | 69.292% |
| Recall（同上） | 77.036% | 77.086% | 76.853% |
| F1（同上） | 72.981% | 73.306% | 72.877% |
| mAP50 | 73.548% | 73.173% | 73.382% |
| mAP50–95 | 45.886% | 45.708% | 45.817% |
| 检测数（score ≥ 0.25） | 13,369 | 13,273 | 13,345 |
| Score 均值 / 中位数（≥ 0.25） | 0.63431 / 0.67240 | 0.64447 / 0.68680 | 0.63319 / 0.67010 |
| Score Wasserstein 距离（≥ 0.25） | 0.000000 | 0.010167 | 0.001417 |
| 检测数（score ≥ 0.01） | 56,511 | 51,280 | 57,231 |
| Score 均值 / 中位数（≥ 0.01） | 0.18738 / 0.04190 | 0.20394 / 0.04610 | 0.18504 / 0.04130 |
| Score Wasserstein 距离（≥ 0.01） | 0.000000 | 0.016558 | 0.002362 |
| IoU ≥ 0.50 匹配框数 | 基线 | 12357 | 12965 |
| IoU ≥ 0.75 匹配框数 | 基线 | 12038 | 12843 |
| IoU ≥ 0.75 匹配框坐标 MAE / score MAE | 基线 | 1.96 px / 0.04939 | 0.93 px / 0.02129 |
| IoU ≥ 0.90 匹配框数 | 基线 | 11115 | 12507 |
| HRT 全量推理计时 | 8.510 s | 3.766 s | 3.751 s |
| HRT 平均每图耗时 | 1.719 ms | 0.760 ms | 0.757 ms |
| trtexec 吞吐 | 530.9 图/s | 1114.0 图/s | 1111.9 图/s |
| trtexec 延迟 P50 / P95 | 2.756 / 2.766 ms | 1.740 / 1.746 ms | 1.746 / 1.752 ms |

trtexec 每组重复三轮，表中取中位数。

蒸馏 INT8 的 mAP50–95 相对原始 FP32 变化 -0.069 个百分点，相对普通 QAT INT8 变化 +0.109 个百分点。蒸馏 INT8 的 HRT 推理速度约为原始 FP32 的 2.27 倍。这里比较三个现有 checkpoint，训练配置差异也可能影响结果。

## Score 分布图与分析

蓝色为原始 FP32，绿色为普通 QAT INT8，橙色为蒸馏 INT8。每个区间按统一分箱统计纳入的检测框，Wasserstein 距离以该区间的原始 FP32 为基准。

### Score ≥ 0.25

![VOC0712 YOLOv8s score 0.25–1.00](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/score_ge_0.25/score_curves.svg)

| 模型 | 纳入检测框数 | Score 均值 | Score 中位数 | Wasserstein 距离 |
|---|---:|---:|---:|---:|
| 原始 FP32 | 13,369 | 0.634309 | 0.672400 | 0.000000 |
| 普通 QAT INT8 | 13,273 | 0.644473 | 0.686800 | 0.010167 |
| 蒸馏 INT8 | 13,345 | 0.633189 | 0.670100 | 0.001417 |

这个区间内，蒸馏 INT8 的分布距离为 0.001417，普通 QAT INT8为 0.010167。蒸馏 INT8 纳入的检测框数相对原始 FP32 变化 -0.18%。

[分箱数据](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/score_ge_0.25/score_bins.csv) · [统计汇总](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/score_ge_0.25/score_summary.csv)

### Score ≥ 0.01

![VOC0712 YOLOv8s score 0.01–1.00](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/score_ge_0.01/score_curves.svg)

| 模型 | 纳入检测框数 | Score 均值 | Score 中位数 | Wasserstein 距离 |
|---|---:|---:|---:|---:|
| 原始 FP32 | 56,511 | 0.187381 | 0.041900 | 0.000000 |
| 普通 QAT INT8 | 51,280 | 0.203939 | 0.046100 | 0.016558 |
| 蒸馏 INT8 | 57,231 | 0.185042 | 0.041300 | 0.002362 |

这个区间内，蒸馏 INT8 的分布距离为 0.002362，普通 QAT INT8为 0.016558。蒸馏 INT8 纳入的检测框数相对原始 FP32 变化 +1.27%。

[分箱数据](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/score_ge_0.01/score_bins.csv) · [统计汇总](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/score_ge_0.01/score_summary.csv)

## 验证产物

- [预测](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/predictions/) · [构建及测速日志](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/logs/) · [类名映射](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/names.json)
- Original FP32 [IoU 0.50](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/original_0.50.json) · [IoU 0.75](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/original_0.75.json) · [IoU 0.90](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/original_0.90.json)
- QAT INT8 [IoU 0.50](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/qat_0.50.json) · [IoU 0.75](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/qat_0.75.json) · [IoU 0.90](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/qat_0.90.json)
- QAT+Distill INT8 [IoU 0.50](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/distill_0.50.json) · [IoU 0.75](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/distill_0.75.json) · [IoU 0.90](../runs/dataset_analysis/voc0712-yolov8s-fp32-vs-qat-vs-distill/distill_0.90.json)
