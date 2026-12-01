# `qat_detect.py` 多轮重构与演进改动报告

- **目标脚本**：`/root/WorkSpace/WorkProjects/ultralytics/workspace/qat_detect.py`（联动：`train_detect.py`）
- **核心目标**：解决早期无蒸馏 QAT 及旧版分类蒸馏脚本在 INT8 部署后 **score 分布偏转过大、灰区框数收缩、定位精度回退** 以及多卡工程稳定性问题，并最终整合为统一的 `qat_detect.py`（通过 `--distill` 切换常规 QAT 与蒸馏对齐 QAT）。

---

## 1. 改动前的问题根因

早期 `qat_detect.py`（无蒸馏）与旧版 `qat_distill_detect.py` 出现显著 score 分布偏转（整体偏自信、中低分段框数明显减少），根因来自四处叠加：

1. **Bias warmup 破坏预训练模型（最主要）**：显式指定 `optimizer="AdamW"` 时，Ultralytics 保留默认 `warmup_bias_lr=0.1`、`warmup_epochs=3.0`。首轮 bias 学习率高达 `0.067`，直接把原 FP32 权重与分类头 bias 打散（`mAP50-95` 首轮暴跌 5+ 个点），后续靠 GT 重新训回后，分数校准已偏离原模型。
2. **纯 GT 损失在噪声业务数据上二次拟合**：硬 0/1 GT 标注配合 TAL 分配器持续将灰区样本（`0.25–0.5`）往极端推，导致中低分段框收缩、整体偏自信；旧版蒸馏仅对 3.4 万个 anchor 平均计算 T=2 分类 KL，被海量背景 anchor 稀释，完全压不住全权重 GT 损失。
3. **BN 统计量漂移与校准采样有偏**：默认未冻结 BN running stats；校准 loader 沿用 `mode="val"` 的 `rect=True` + `shuffle=False`，只取按纵横比排序的前缀样本。
4. **选模与校准链路缺口**：`best.pt` 只按 mAP 选择，不感知 score 分布和框位置偏移。

---

## 2. 多轮改动明细

### 第一轮：修复常规 QAT 底层缺陷与工程稳定性

| 改动项 | 改动前 | 改动后 | 收益 |
|---|---|---|---|
| **Bias Warmup** | `warmup_bias_lr=0.1`, `warmup_epochs=3.0` | 固定 `warmup_bias_lr=0.0`，开放 `--warmup-epochs`（默认 `0.0`） | 消除首轮权重与分数校准破坏 |
| **校准集采样** | `rect=True` + `shuffle=False`（128 批） | 强制 `calib_args.rect=False` + 固定种子 `shuffle=True`，默认 `--calib-batches 32` | 消除按纵横比排序的采样偏差，启动提速 4× |
| **EMA 静态 buffer 同步** | 仅在 `save_model()` 还原 `dfl` | 新增 `sync_ema_fixed_buffers()`，在 `validate()` 前与 `save_model()` 中同步 `dfl` 与静态 `TensorQuantizer._amax` | 验证、选 best 与导出使用完全一致的量化状态 |
| **NaN 异常安全中止** | 父类尝试按标准格式加载 `last.pt` 导致 `KeyError` | 重写 `_handle_nan_recovery()`，保留检测与 DDP 广播，命中后所有 rank 抛 `RuntimeError` 中止 | 保住上一次有效 checkpoint，不被坏权重覆盖 |
| **入口校验与清理** | 先 `fuse` 后校验、未拦 `end2end`、暴露无效 `--model`、`close_mosaic=10` | 先 `fuse=False` 加载并校验 `DetectionModel` 及非 `end2end`；移除 `--model`；设 `close_mosaic=0` | 提前拦截不兼容权重，消除无效重建 |
| **DataLoader 退出清理** | 漏装清理补丁，退出期报 `ConnectionRefusedError` / `ConnectionResetError` | 在 `train_detect.py:install_dataloader_cleanup_fix()` 增加 LIFO `atexit` 钩子并在 `run_training()` 中启用 | 在 `python_exit_status=True` 前优雅回收 `pin_memory_thread` 与 worker |

### 第二轮：引入对齐蒸馏、高 IoU 选模与逐类 Logit 校准，并合并脚本

将原 `qat_distill_detect.py` 通过 `--distill` 开关整合进 `qat_detect.py`（删除旧独立脚本）：

1. **三路前景加权对齐蒸馏（`--distill`）**：
   - `kd_cls`（默认 `1.0`）：Detect `cv3` 分类 logits 在 **T=1** 下做逐 anchor Bernoulli KL，按 $w = \max(p_{\text{teacher}}, p_{\text{student}})^\gamma$ 加权并以 $\sum w$ 归一化；
   - `kd_dfl`（默认 `1.0`）：Detect `cv2` 4 条边 DFL 分布 KL，同样按前景权重 $w$ 归一化（锁住框回归，防止 NMS 选框变化拖偏 score）；
   - `kd_feat`（默认 `1.0`）：Neck 输入 Head 的 3 层特征做相对 MSE；
   - `--task-weight` 默认 `0.0`（纯 teacher 软输出对齐，隔离脏 GT 干扰，可按需开启轻度 GT 正则）。
2. **高 IoU 框一致性 + 分布对齐选模**：
   - 每轮验证后缓存冻结 FP32 teacher 检测结果，计算 `score_mae`、`score_p95`、`score_bias`、`wasserstein`、**按 teacher 框数加权的 `count_err`**（消除高阈值小样本抖动）、双向高 IoU 匹配率 `match_iou75` / `match_iou90`、`matched_iou_mean` 及两边独有框数 `only_teacher` / `only_student`，综合排序选 `best.pt`（支持 `--min-map50-95` / `--min-match-iou75` 硬约束）。
   - 去掉训练前 PTQ 全量评估，消除 DDP 启动时 rank 1 干等 rank 0 的假卡死；校准阶段增加 25% 间隔进度日志。
   - `align_loader` 采用 `multiprocessing_context="spawn"` + `persistent_workers=True` + `pin_memory=False`，彻底消除父进程分配 CUDA pinned memory 后 `fork` 子进程退出触发 `CachingHostAllocatorImpl<CUDAStream>::free` `SIGABRT` 的 `core` 崩溃。
3. **逐类 Logit 仿射校准与安全折叠**：
   - 升级为按类别独立拟合 $z'_c = a_c z_c + b_c$（样本 `< 30` 的稀少类保持 `(1, 0)`），逐通道折叠进 `cv3[-1]` 的 `weight[c]`、`bias[c]` 和 per-channel `weight_quantizer.amax[c]`；
   - 决定是否采纳前用**实际折叠后的模型重跑 val 推理与 NMS** 验证真实收益；保存时先对原始 EMA 同步固定 buffer，再保存折叠副本（不再二次覆盖缩放后的 `amax`）。

### 第三轮：基于对照实验固化工程默认配置

通过 2×2 PTQ 基线与 10 轮训练逐层排查证实：
- `percentile 99.99` 强截断会在 0 步训练时将 YOLOv8s `score_mae` 拉坏近 2×、`Wasserstein` 拉坏 4×，并导致关闭量化器的 `QAT-FP32` 严重畸变；
- `fuse=True` 移除 BN 后在第 3–10 轮出现深层误差指数放大，且 TensorRT 8.6 实测反而比未融合慢 8.9%。

最终固化默认配置如下（显式传参均可覆盖）：

| 参数 | 常规 QAT（默认） | 蒸馏对齐 QAT（`--distill`） |
|---|---|---|
| `epochs` / `patience` | `10` / `0`（跑完完整 cosine 周期） | `10` / `0` |
| `lr0` / `lrf` / `cos_lr` | `5e-5` / `0.05` / `True` | `2e-5` / `0.1` / `True` |
| `weight_decay` | `1e-4` | `0.0` |
| `warmup_epochs` / `warmup_bias_lr` | `0.0` / `0.0` | `0.0` / `0.0` |
| `bn`（running stats） | `train` | `frozen`（affine 参数仍可训练） |
| `fuse_before_quantization` | `False`（保留 `--fuse-before-quantization` 开关） | `False` |
| `calib_method` / `calib_batches` | `max` / `32` | `max` / `32` |
| 数据增强 | 关闭 `mosaic/mixup/copy_paste/erasing`，保留轻度 `flip/scale/translate/hsv` | 同左 |

---

## 3. 改动前后效果对比（TensorRT 8.6 独立测试集实测）

### 3.1 Packageblock（1 类业务数据，1,000 张 test 图，1280×1280）

| 版本 | 检出数（≥0.25） | `[0.25,0.5)` / `≥0.5` | Wasserstein（≥0.25） | `mAP50-95` | 匹配框 `score_mae` | 框坐标 MAE | IoU≥0.90 匹配率 | `trtexec` GPU / QPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original FP32** | `4,410` | `490 / 3,920` | `0.00000` | `0.7058` | – | – | – | `1.884 ms` / `529.8` |
| 改动前旧版 `O95C8v` | `4,369`（−41） | `414 / 3,955` | `0.01071` | `0.7026` | – | – | – | `0.868 ms` / `1148.2` |
| 中间版 `percentile + fuse` | `4,414`（+4） | `517 / 3,897` | `0.00657` | `0.6940` | `0.0226` | `1.23 px` | `95.06%` | `0.944 ms` / `1055.0` |
| **最终版 `--distill`（`max + unfused + bn=frozen`）** | **`4,416`（+6）** | **`502 / 3,914`** | **`0.00262`**（**缩小 4.1×**） | **`0.7039`**（仅−0.0019） | **`0.0150`** | **`0.78 px`** | **`97.12%`** | **`0.867 ms` / `1148.8`（2.17×）** |

### 3.2 VOC0712（20 类公开数据，4,952 张 test 图，1280×1280）

| 版本 | 检出数（≥0.25 / ≥0.01） | Wasserstein（≥0.25 / ≥0.01） | `mAP50` / `mAP50-95` | IoU≥0.75 `score_mae` / 坐标 MAE | IoU≥0.90 匹配框数 | `trtexec` QPS / HRT 加速 |
|---|---:|---:|---:|---:|---:|---:|
| **Original FP32** | `13,369` / `56,511` | `0` / `0` | `73.548%` / `45.886%` | – | `13,369`（基线） | `530.9` / `1.00×` |
| 常规 QAT INT8（无蒸馏） | `13,273` / `51,280`（−9.3%） | `0.01017` / `0.01656` | `73.173%` / `45.708%` | `0.0494` / `1.96 px` | `11,115`（83.1%） | `1114.0` / `2.26×` |
| **最终版 `--distill` INT8** | **`13,345` / `57,231`** | **`0.00142` / `0.00236`**（**缩小 7.0×~7.2×**） | **`73.382%` / `45.817%`**（仅−0.069 pp） | **`0.0213` / `0.93 px`**（**缩小 2.1×~2.3×**） | **`12,507`（93.6%，+1,392 框）** | **`1111.9` / `2.27×`** |

---

## 4. 常用命令速查（`workspace/` 目录下）

### 常规 QAT 微调
```bash
../.venv/bin/python qat_detect.py \
  --weights runs/<exp>/weights/best.pt \
  --data <data.yaml> \
  --device 0,1 --batch 64 --workers 4
```

### 蒸馏对齐 QAT（推荐，保 score 分布与高 IoU 框一致）
```bash
../.venv/bin/python qat_detect.py --distill \
  --weights runs/<exp>/weights/best.pt \
  --data <data.yaml> \
  --device 0,1 --batch 64 --workers 4
```

- 多类别（`nc >= 10`）如需进一步压低 `score_mae`，可加 `--kd-cls 2.0 --kd-feat 0.5 --lr0 3e-5`（或 `--epochs 15`）。
- 关联实验报告：[Packageblock 对比报告](packageblock-yolov8s-qat-report.md) · [VOC0712 对比报告](voc0712-yolov8s-fp32-vs-qat-vs-distill-report.md)
