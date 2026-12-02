# QAD 量化与蒸馏策略说明

本文档说明 `QADAlchemy`（`qad-alchemy`）中 `qad.py` 的量化粒度、校准方式、蒸馏损失设计与推荐调优路径，覆盖 `detect`、`obb`、`segment`、`pose` 和 `classify` 五类任务。五任务实测数据与消融结果见 [qad-tasks-report.md](qad-tasks-report.md)。

---

## 一、整体流程

`qad.py` 以已收敛的 FP32 权重（`best.pt`）为起点，按三阶段完成 INT8 / FP8 量化微调：

1. **PTQ 静态校准**：使用无强增强训练集（`mode="val"`）前向 `--calib-batches` 个 batch（默认 `32`，多卡同步统计量），初始化所有启用量化器的静态 `amax`。
2. **假量化微调（QAT / QAD）**：以 `AdamW` + 余弦退火（`cos_lr=True`、`amp=False`）微调，同步更新 EMA 与量化器 `amax` / DFL buffer。
3. **验证与选优**：
   - 标准 QAT：按 Ultralytics 原生验证指标（mAP / Top-1）选出 `best.pt`。
   - 蒸馏 QAD（`--distill`）：YOLO 任务额外执行 FP32 教师 vs 量化学生对齐评估（`qad_alchemy/qad/alignment/`），结合可选的逐类 logit 仿射校准（`--logit-calibration`）选出最优对齐权重并写入 `best_alignment.json`。

---

## 二、量化粒度与精度格式（`--strategy` / `--quant-format`）

通过 `--quant-format` 选择量化精度格式，YOLO 任务默认保护检测头 `dfl.*` 与头部 `*output_quantizer`：
- **`int8`（默认）**：基于 NVIDIA ModelOpt `mtq.INT8_DEFAULT_CFG`（对称 INT8、权重 per-channel `axis=0`、激活 per-tensor），导出标准 `QuantizeLinear` / `DequantizeLinear`。
- **`fp8`**：基于 `mtq.FP8_DEFAULT_CFG`（E4M3 浮点量化 `num_bits=(4, 3)`、权重与激活 per-tensor），支持 `full`/`backbone`/`auto` 微调与 `TRT_FP8QuantizeLinear` / `TRT_FP8DequantizeLinear` ONNX 导出。

| 策略 | 量化范围 | 实现机制 | 适用场景 |
| --- | --- | --- | --- |
| **`full`**（默认） | 全网量化（仅保护 `dfl.*` 与输出量化器） | 对 backbone / neck / head 全部可量化算子插入 Q/DQ | **首选基线**；`detect`/`obb`/`segment`/`classify` 均近无损，加速比最高 |
| **`backbone`** | 仅量化 backbone，neck 与 head 保持 FP32/FP16 | 按 `model.yaml["backbone"]` 边界禁用后续层量化器 | 头部对量化敏感的任务（如 `pose` 关键点），主干高 FLOPs 全量化，速度与精度均衡 |
| **`auto`** | 自动混合精度 | `mtq.auto_quantize(method="gradient")` 按 `--effective-bits`（8–16，默认 `12`）参数比特预算自动筛选敏感层 | 追求极致 FP32 对齐度；多卡下先单卡搜索并写出 `auto_quantize_config.pt` 供各 rank 复用 |

### 2.1 量化与导出关键参数

| 参数 | 可选值 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--quant-format` | `int8`、`fp8` | **`int8`** | 未传时自动选择 `int8`；会随策略写入 checkpoint 的 `quantization.quant_format` |
| `--strategy` | `full`、`backbone`、`auto` | **`full`** | 决定网络量化粒度；逐层启用/禁用状态保存在 `modelopt_state` 中 |
| `--effective-bits` | `8`–`16` | `12` | 仅 `--strategy auto` 生效；越低量化层越多、越接近 16 则更多敏感层保留高精度 |
| `--score-batches` | 正整数 | `16` | 仅 `--strategy auto` 生效；用于计算梯度敏感度分数的训练批次数 |
| `--calib-method` | `max`、`mse` | `max` | 静态 PTQ 初始校准算法（见第三节） |
| `--calib-batches` | 正整数 | `32` | 静态校准使用的训练批次数 |
| `--fuse-before-quantization` | 开关（`--no-*`） | `False` | 默认保留 Conv+BN 在 QAT 中联合微调；如需量化前折叠 BN 可显式开启 |

### 2.2 `export.py` 自动识别机制

导出阶段只需传入 `export.py --weights <qad_best.pt>`，无需重复指定 `--quant-format` 或 `--strategy`：
1. **自动识别格式**：从 checkpoint 自动读取 `quantization.quant_format`（缺省旧权重自动回退为 `int8`），`int8` 默认导出 `.int8.onnx` 并校验 `QuantizeLinear`/`DequantizeLinear`，`fp8` 默认导出 `.fp8.onnx` 并校验 `TRT_FP8QuantizeLinear`/`TRT_FP8DequantizeLinear`；
2. **自动恢复粒度**：通过 `mto.restore_from_modelopt_state()` 精确还原训练时的逐层量化配置（`full` / `backbone` / `auto` 混合精度）。

---

## 三、PTQ 初始化与校准方法（`--calib-method`）

在进入 QAT/QAD 反向传播前，均先执行一次 PTQ 静态校准以获得稳定的初始 `amax`，避免冷启动震荡。

| 校准方法 | 仓库支持 | 核心原理 | 适用建议 |
| --- | --- | --- | --- |
| **`max`**（默认） | `--calib-method max` | 对称 AbsMax（`amax = max(\|x\|)`） | 速度最快，适合 ReLU 激活分布规整的模型 |
| **`mse`** | `--calib-method mse` | 最小化 $\mathbb{E}[(x - Q(x))^2]$，允许截断尾部离群值 | 适合 SiLU/长尾激活，或 `max` 下分类头/中段 score 抖动偏大的场景 |
| `percentile` / `entropy` | 未接入 | 固定分位点截断 / 直方图 KL 散度 | 纯 PTQ 常用；QAT/QAD 场景下由 `mse` 替代更稳健且免手调分位点 |

> 多卡 `--strategy auto` 在单卡敏感度搜索结束后，各 rank 加载 `auto_quantize_config.pt` 时仍按 `--calib-method` 执行一次跨卡同步校准。

---

## 四、训练与蒸馏损失设计

### 4.1 标准 QAT（无 `--distill`）

直接使用对应任务的 Ultralytics 原生 GT 损失（`box/cls/dfl` + 任务专属 `angle` / `seg+sem` / `pose+kobj`，分类为 `CrossEntropyLoss`）。

### 4.2 教师对齐蒸馏（`--distill`）

加载冻结的 FP32 教师（YOLO `fuse=True`，分类 `fuse=False`）指导量化学生：

- **分类任务（`classify`）**：
  $$\mathcal{L} = w_{\text{task}} \mathcal{L}_{\text{GT}} + w_{\text{cls}} \mathcal{L}_{\text{KD-cls}}(T) + w_{\text{feat}} \mathcal{L}_{\text{KD-feat}}$$
  包含温度 $T$（`--kd-temperature`）的 logits KL 散度与线性头输入特征相对 MSE。
- **YOLO 空间任务（`detect` / `obb` / `segment` / `pose`）**：
  - **前景加权**：按 $w = (\max(\sigma(z_T), \sigma(\text{detach}(z_S))))^{\gamma}$（`--kd-gamma`，默认 `1.0`）聚焦前景区域，避免背景 anchor 稀释梯度。
  - **公共项**：前景加权 `kd_cls`（BCE KL）、`kd_dfl`（分布 KL）及多尺度 neck 特征图 `kd_feat`（相对 MSE）。
  - **任务专属项（`--kd-task`，默认 `1.0`）**：`obb` 为旋转角 MSE；`segment` 为 `mask_coefficient` MSE + `proto` 相对 MSE；`pose` 为关键点 $(x,y)$ MSE + 可见性 logits BCE KL。
  - **验证期对齐与 Logit 仿射折叠**：按任务做 NMS + IoU/ProbIoU 贪心匹配；默认 `--logit-calibration` 在匹配对上逐类拟合 $z'_c = a_c z_c + b_c$，若对齐 fitness 提升则无损折叠进 `model[-1].cv3[-1]` 权重/偏置及 `weight_quantizer.amax`。

### 4.3 `--task-weight` 取舍

- **`0.0`（默认，纯教师对齐）**：原生 GT 损失仅在 `torch.no_grad()` 下打印监控，不参与反传，避免与教师软目标冲突导致置信度偏移。
- **`0.1`–`0.5`（混入少量 GT 监督）**：仅在 FP32 教师欠拟合、或密集/小目标 recall 恢复不足时启用，并配合 `--min-map50-95` / `--min-match-iou75` 监控对齐度。

---

## 五、推荐调优路径与命令示例

### 5.1 内置默认超参对比（`qad_alchemy/utils/default.py`）

| 参数 | 标准 QAT（无 `--distill`） | 蒸馏 QAD（有 `--distill`） | 说明 |
| --- | --- | --- | --- |
| `--lr0` / `--lrf` | `5e-5` / `0.05` | `2e-5` / `0.1` | 蒸馏目标贴近 FP32，宜用更小学习率 |
| `--weight-decay` | `1e-4` | `0.0` | 关闭权重衰减，防止拉偏教师权重分布 |
| `--bn` | `train` | `frozen` | 冻结 BN 统计量，保持特征分布与教师一致 |
| `--epochs` / `--calib-batches` | `10` / `32` | `10` / `32` | 多数任务 10–15 epoch 收敛 |
| 强数据增强 | 关闭 `mosaic/mixup/copy_paste/erasing` | 同左 | 避免强增强破坏校准分布与师生对齐 |

### 5.2 三步调优路径

1. **基线起步**：先跑 `--distill --strategy full`。`detect` / `obb` / `segment` / `classify` 通常可直接达到近无损精度。
2. **分布与收敛微调（零延迟代价）**：若出现中段 score 抖动或轻度掉点，切换 `--calib-method mse`、提高 `--kd-cls`（如 `2.0`）、降低 `--kd-gamma`（如 `0.5`）并适当延长 `--epochs`（如 `15`）。
3. **混合精度兜底**：若任务头部对 INT8 极敏感（如 `pose` 关键点 `mAP50-95(P)`），对比 `--strategy backbone` 与 `--strategy auto`（实测见 [qad-tasks-report.md](qad-tasks-report.md) 第三节）：
   - `backbone` 量化全部主干高 FLOPs 卷积、完整保护 neck/head，在精度恢复与 TensorRT 加速之间最均衡；
   - `auto`（默认 `12` bit）对齐度最高，但按参数比特预算倾向优先量化深层大参数层；若关注 TensorRT 延迟，可将 `--effective-bits` 压低至 `9–10`。

### 5.3 常用命令示例

```bash
# 1. 目标检测 QAD 基线（全网 INT8）
.venv/bin/python examples/qad.py \
  --data dataset/VOC0712/data.yaml \
  --weights runs/detect/VOC0712-yolov8s2/weights/best.pt \
  --trust-checkpoint --distill \
  --strategy full --epochs 10 --batch 16 --imgsz 1280 --device 0,1

# 2. 目标检测 score 分布优化（MSE 校准 + 强化中段分类蒸馏）
.venv/bin/python examples/qad.py \
  --data dataset/VOC0712/data.yaml \
  --weights runs/detect/VOC0712-yolov8s2/weights/best.pt \
  --trust-checkpoint --distill \
  --strategy full --calib-method mse --kd-cls 2.0 --kd-gamma 0.5 \
  --epochs 15 --batch 16 --imgsz 1280 --device 0,1

# 3. Pose 关键点 QAD（推荐 backbone，或 auto 混合精度）
.venv/bin/python examples/qad.py \
  --data dataset/hand-keypoints/data.yaml \
  --weights runs/pose/hand-keypoints-yolov8s-pose/weights/best.pt \
  --trust-checkpoint --distill \
  --strategy backbone --epochs 10 --batch 32 --device 0,1

# 4. 图像分类 QAD（默认 INT8，可省略 --quant-format）
python3 examples/qad.py \
  --data dataset/food-101 \
  --weights runs/classify/food-101-resnet18/weights/best.pt \
  --trust-checkpoint --distill \
  --strategy full --epochs 10 --batch 64 --device 0,1

# 5. FP8 QAD 蒸馏与自动导出（export.py 自动识别 fp8 与对应粒度）
python3 examples/qad.py \
  --data dataset/VOC0712/data.yaml \
  --weights runs/detect/VOC0712-yolov8s2/weights/best.pt \
  --trust-checkpoint --distill \
  --quant-format fp8 --strategy full --epochs 10 --batch 16 --imgsz 1280 --device 0,1
python3 examples/export.py --weights runs/detect/VOC0712-yolov8s2-qad-fp8-full/weights/best.pt
```
