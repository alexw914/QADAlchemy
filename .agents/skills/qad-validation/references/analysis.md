# 结果分析与目录约定

所有分析脚本均为通用 CLI，不绑定特定数据集；请确保 FP32 与 QDQ 来自同一模型、同一输入尺寸和同一图片集。

## 1. 分析工具入口

| 分析目标 | 脚本与命令 | 关键产物与判读要点 |
|---|---|---|
| Score 分布 | `python3 tools/verify_results/plot_score_distribution.py --series "FP32=<fp32.json>" --series "QDQ=<qdq.json>" --title "<name>" --output <dir>`（支持 `--min-score`、`--bins`、`--class-id`） | `score_curves.svg`、`score_bins.csv`、`score_summary.csv`。核对候选阈值与绘图下界（默认 `>=0.25`），关注均值偏移与高分尾塌缩 |
| 错误案例与可视化 | `python3 tools/verify_results/analyze_quant_results.py --fp32 <fp32.json> --int8 <qdq.json> --images <img_dir> --output <dir> [--gt <gt.json>] [--max-images 10]` | `score_miss/`、`box_miss/`、`class_miss/` 叠加图、`selected.csv`、`summary.json`。结合 GT 区分真回归与边界抖动，无 GT 时标注为 FP32 对照差异 |
| 层敏感度 | `python3 tools/verify_results/analyze_layer_sensitivity.py --fp32 <fp32.onnx> --qdq <qdq.onnx> --images <img_dir> --output <dir> --num-samples 8 --max-tensors 96` | `aggregate_layer_errors.csv`、`report.md`。检查预处理是否与导出一致，结合 SQNR、RMSE、余弦相似度定位敏感层（如 `pose` 的 `cv4` 关键点头） |
| 数据集检查与抽样 | `tools/dataset_analysis/` 下 `dataset_analysis.py`、`dataset_selection.py`、`visualize_dataset_labels.py`（所有路径参数必填） | 检查标签分布、尺寸分布与标注可视化，排查脏标注对验证指标的影响 |

## 2. 输出目录约定

本地与 `gpu4090` 均将验证与分析产物保存在 `record/`（已在 `.gitignore` 中忽略）：

| 路径 | 用途 |
|---|---|
| `record/<batch>/manifest.json` | 本次验证清单 |
| `record/<batch>/hrt_configs/<model_id>/` | 生成的 FP32 / QDQ HybridRT JSON 配置 |
| `record/<batch>/<model_id>/engines/` | `trtexec` 构建的 `.engine` 文件 |
| `record/<batch>/<model_id>/predictions/` | `hrt-validate` 输出的 FP32 / QDQ 预测 JSON |
| `record/<batch>/<model_id>/comparisons/` | `compare_*_results.py` 输出的对比报告 JSON |
| `record/<batch>/<model_id>/score_distribution/` | Score 分布曲线与统计表 |
| `record/<batch>/quant_result_analysis/<model_id>/` | 错误案例可视化叠加图与明细 CSV |
| `record/<batch>/sensitive_layer_analysis/<model_id>/` | ONNX 层敏感度报告 |

避免覆盖历史批次；长期沉淀的跨任务总结报告写入 `doc/`（如 `doc/qad-tasks-report.md`）。
