# HybridRT 验证流程

## 1. 一键运行（构建 TensorRT Engine + HybridRT 推理 + 对比 + Score 分布）

先用 `DRY_RUN=1` 检查命令与参数，再正式执行：

```bash
# 预检
DRY_RUN=1 bash tools/hrt/run_hrt_validation.sh \
  --task <detect|obb|segment|pose|classify> \
  --fp32-onnx <model_fp32.onnx> \
  --qdq-onnx <model_qdq.onnx> \
  --fp32-config <hrt_configs>/<id>/<id>_fp32.json \
  --qdq-config <hrt_configs>/<id>/<id>_qdq.json \
  --images <val_images_dir> \
  --output-dir record/<batch>/<id> \
  --name <id> \
  [--gt <ground_truth.json>]

# 正式运行
HRT_VALIDATE=/path/to/hrt-validate \
TRTEXEC=trtexec \
PYTHON=.venv/bin/python \
bash tools/hrt/run_hrt_validation.sh \
  --task <detect|obb|segment|pose|classify> \
  --fp32-onnx <model_fp32.onnx> \
  --qdq-onnx <model_qdq.onnx> \
  --fp32-config <hrt_configs>/<id>/<id>_fp32.json \
  --qdq-config <hrt_configs>/<id>/<id>_qdq.json \
  --images <val_images_dir> \
  --output-dir record/<batch>/<id> \
  --name <id> \
  [--quant-format <int8|fp8>] \
  [--gt <ground_truth.json>]
```

脚本按顺序执行 3 步：
1. `trtexec` 构建 FP32 engine 与量化（默认 `--int8`，`--quant-format fp8` 时传 `--fp8`）QDQ engine（输出至 `<output-dir>/engines/`，注意与配置文件内 `engine.data` 路径对应）。
2. `hrt-validate --model <cfg> --name <id>_{fp32|qdq} --engine trt --input <images> --output <pred.json> --preprocess-num 1 --engine-num 1 --postprocess-num 1`。
3. 调用对应任务的 `tools/verify_results/compare_*_results.py` 输出对比 JSON；非分类任务同时调用 `plot_score_distribution.py` 绘制分数分布。

## 2. HybridRT `hrt-validate` 输出 Schema（对齐 `HybridRT/assets/template/results.json`）

- 顶层：`{"model", "task", "type", "engine", "images": [{"file", "width", "height", "error", "results": [...]}]}`。
- `results[*]` 统一包含字段：`class_id`、`score`、`x`、`y`、`width`、`height`、`angle`、`keypoints`、`mask`、`cls`、`embedding`：
  - `obb`：`x, y` 为未旋转框左上角（`center - size/2`），`angle` 为旋转角。
  - `segment`：`mask` 为 `{"rect": [x, y, w, h], "rle": [...]}`（行优先 0/1 交替游程，起始值为 0）。
  - `pose`：`keypoints` 为 `[[x, y, score, visible], ...]`。
  - `classify`：`cls` 为 `[{"output": 0, "topk": [[idx, score], ...], "scores": [...]}]`，`class_id` / `score` 为 top-1。

## 3. 5 类任务统一对比脚本口径

全部对比脚本统一支持 `--prediction`、`[--reference]`、`[--ground-truth]`、`--output`（无 GT 时仅传 `--reference` 即可计算 FP32↔QDQ 一致性；有 GT 时同时计算 GT 精度）：

| 任务 | 脚本（`tools/verify_results/`） | 核心关注指标 |
|---|---|---|
| `detect` | `compare_detect_results.py` | mAP50 / mAP50-95、P/R/F1、FP32↔QDQ 框匹配率、坐标 MAE、score MAE |
| `obb` | `compare_rotated_results.py` | 旋转 IoU mAP50 / mAP50-95、FP32↔QDQ `rotated_iou_mean`、`angle_mae_deg`、`score_mae` |
| `segment` | `compare_segment_results.py` | Mask mAP50 / mAP50-95、Mask IoU / Dice、FP32↔QDQ `mask_iou_mean` / `mask_dice_mean` / 面积相对误差 |
| `pose` | `compare_keypoint_results.py` | Box 检出、PCK@0.05/0.10、像素 L2 误差、OKS mAP、FP32↔QDQ `mean_oks` / `kpt_l2_px_mean` / `kpt_vis_mae` |
| `classify` | `compare_classification_results.py` | Top-1 准确率、FP32↔QDQ `top1_class_agreement`、`mean_top1_score_absolute_error` |

## 4. 无 `hrt-validate` 环境下的契约自检

若本机仅有源码无 `trtexec` / `hrt-validate`，至少执行：
1. `python3 -m compileall -q train.py qad.py export.py qad_alchemy tools` 与 `bash -n tools/hrt/run_hrt_validation.sh`；
2. `DRY_RUN=1 bash tools/hrt/run_hrt_validation.sh ...` 核对 5 类任务调用命令；
3. 用符合 `results.json` 的构造数据跑通 `generate_model_configs.py` 与 5 个 `compare_*_results.py`，并在报告中注明未执行真实 TensorRT 推理。
